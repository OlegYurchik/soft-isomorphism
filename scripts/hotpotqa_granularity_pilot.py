"""Offline paired granularity stress test on frozen HotpotQA document selections."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from functools import cache
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter

from factkg_e4_experiment import OnnxRelationEncoder
from factkg_h7_soft_matching import (
    BEAM_WIDTH,
    EDGE_WEIGHT,
    NODE_WEIGHT,
    NULL_COST,
    directed_arcs,
    indices,
    query_edge_text,
)
from factkg_h9_edge_path import best_alignment, candidate_paths, path_text
from factkg_h10_endpoint_paths import forward_paths, propose_domains, relation_sequence_text
from hotpotqa_compare import bootstrap_interval, direction_counts, sign_flip_pvalue
from hotpotqa_graph_pilot import read_jsonl
from hotpotqa_h14_certificate import evidence_key, selected_triples
from hotpotqa_structured_pilot import candidate_domains, evidence_from_match

from soft_isomorphism.hotpotqa import load_hotpot_split, supporting_metrics
from soft_isomorphism.matching import label_distance

ARMS = ("direct", "path", "contraction", "union3", "groups")
WORLDS = ("split", "merge", "reified", "roles")
SAME = "same entity as"


def rename(rows, replacements):
    return [{**r, **{k: replacements.get(r[k], r[k]) for k in ("source", "target")}} for r in rows]


def surface_pairs(rows):
    by_surface = defaultdict(set)
    for r in rows:
        for label in (r["source"], r["target"]):
            key = re.sub(r"[\W_]+", "", label.casefold())
            if key and "title" in r:
                by_surface[r["title"], key].add(label)
    return sorted(
        {
            (name, min(names))
            for names in by_surface.values()
            for name in names
            if name != min(names)
        }
    )


def contraction(rows):
    pairs = surface_pairs(rows) + [
        (r["target"], r["source"]) for r in rows if r["relation"] == SAME
    ]
    parent = {}

    def root(name):
        while name in parent:
            name = parent[name]
        return name

    for a, b in pairs:
        a, b = sorted((root(a), root(b)))
        if a != b:
            parent[b] = a
    return rename([r for r in rows if r["relation"] != SAME], {n: root(n) for n in parent})


def representations(graph, triples):
    """Choose one deterministic edit per world, without looking at gold or retrieval outputs."""
    worlds = {"original": (triples, {})}
    if not triples:
        return worlds
    mentions = defaultdict(set)
    for r in triples:
        for name in (r["source"], r["target"]):
            mentions[name].add((r["title"], r["sent_id"]))

    def fresh(name):
        while name in mentions:
            name += " (mention)"
        return name

    entity = min(mentions, key=lambda n: (-len(mentions[n]), n))
    if len(mentions[entity]) > 1:
        other = fresh(entity + " (mention)")
        moved = set(sorted(mentions[entity])[1::2])
        rows = [
            rename([r], {entity: other})[0] if (r["title"], r["sent_id"]) in moved else r
            for r in triples
        ]
        rows.append({"source": entity, "relation": SAME, "target": other})
        worlds["split"] = rows, {"name": entity, "mentions_moved": sorted(moved)}
    pairs = surface_pairs(triples)
    if pairs:
        a, b = pairs[0]
        worlds["merge"] = rename(triples, {a: b}), {"pair": [a, b]}

    labels = [n["label"] for n in graph["nodes"] if n["label"] != "?"]

    def proximity(index):
        row = triples[index]
        return min(
            (label_distance(label, row[k]) for label in labels for k in ("source", "target")),
            default=1.0,
        ), index

    i = min(range(len(triples)), key=proximity)
    original = triples[i]
    s, p, o = (original[k] for k in ("source", "relation", "target"))
    relation_node = fresh(p + " (relation)")
    event = fresh("event (occurrence)")
    role = fresh(p)
    if role == event:
        role = fresh(role + " (role)")
    for name, edges in [
        ("reified", [(s, "has relation", relation_node), (relation_node, "has value", o)]),
        ("roles", [(event, "has subject", s), (event, "has object", o), (event, "has role", role)]),
    ]:
        derived = [{**original, "source": u, "relation": r, "target": v} for u, r, v in edges]
        worlds[name] = triples[:i] + derived + triples[i + 1 :], {"triple": [s, p, o]}
    return worlds


def connected_groups(seeds, outgoing):
    """Enumerate connected sets of size 2–3 and a deterministic spanning tree for each."""
    trees = {}
    for s in seeds:
        for arc in outgoing.get(s, []):
            t = arc["target"]
            if s == t:
                continue
            pair = tuple(sorted((s, t)))
            trees.setdefault(pair, [arc])
            for u in pair:
                for extra in outgoing.get(u, []):
                    if extra["target"] not in pair:
                        triple = tuple(sorted((*pair, extra["target"])))
                        trees.setdefault(triple, [arc, extra])
    return trees


def retrieve(graph, triples, arm, encoder):
    if arm == "contraction":
        triples = contraction(triples)
    stats = {"enumerated_groups": 0, "chosen_groups": 0, "states": 0}
    if not graph["edges"] or not triples:
        return [], stats
    arcs = directed_arcs(triples)
    outgoing, _, by_pair = indices(arcs)
    domains, _, _ = propose_domains(
        graph,
        candidate_domains(graph, triples),
        arcs,
        encoder,
        candidates_per_node=1,
        expanded_node_penalty=0,
        contextual_proposals=True,
        max_path_length=1 if arm == "direct" else 2,
    )
    labels = {n["id"]: n["label"] for n in graph["nodes"]}
    edges = [(e["source"], e["target"], query_edge_text(e, labels)) for e in graph["edges"]]
    order = sorted(labels, key=lambda n: (-sum((s == n) + (t == n) for s, t, _ in edges), n))
    options, node_costs, witnesses = {}, {}, {}
    for node in order:
        label = labels[node]

        def distance(g):
            return 0 if label == "?" else min(label_distance(label, name) for name in g)

        singles = [(x,) for x in domains[node]]
        groups = []
        if arm == "groups":
            trees = connected_groups(domains[node], outgoing)
            stats["enumerated_groups"] += len(trees)
            incident = [e[2] for e in edges if node in e[:2]]

            def relevance(g):
                inner_fit = max(
                    (encoder.similarity(q, path_text([a])) for q in incident for a in trees[g]),
                    default=0.0,
                )
                return distance(g) - inner_fit + 0.1 * (len(g) - 1), g

            groups = sorted(trees, key=relevance)[:3]
            witnesses.update({(node, g): trees[g] for g in groups})
        options[node] = [*singles, *groups, ()]
        for g in options[node]:
            node_costs[node, g] = distance(g) + 0.1 * (len(g) - 1) if g else NULL_COST

    @cache
    def paths(s, t):
        options = candidate_paths(s, t, outgoing, by_pair)
        return [p for p in options if len(p) == 1] if arm == "direct" else options

    @cache
    def alignment(q, left, right):
        # A path touches each branch set at its boundary.
        candidates = [
            p
            for s, t in product(left, right)
            for p in paths(s, t)
            if len(p) == 1 or p[0]["target"] not in (*left, *right)
        ]
        return best_alignment(q, candidates, encoder.similarity)

    required = math.ceil(0.8 * len(order))
    beam = [{}]
    for depth, node in enumerate(order):
        ranked = []
        for state in beam:
            used = {v for group in state.values() for v in group}
            for g in options[node]:
                m = {**state, node: g}
                if (
                    used.intersection(g)
                    or sum(map(bool, m.values())) + len(order) - depth - 1 < required
                ):
                    continue
                stats["states"] += 1
                nodes = sum(node_costs[n, m[n]] for n in labels if n in m)
                links = sum(
                    1 - alignment(q, m[s], m[t])[1] for s, t, q in edges if s in m and t in m
                )
                cost = NODE_WEIGHT * (nodes / len(order)) + EDGE_WEIGHT * (links / len(edges))
                key = tuple(m[n] or ("~",) for n in sorted(m))
                ranked.append((cost, key, m))
        ranked.sort(key=lambda item: item[:2])
        beam = [item[2] for item in ranked[:BEAM_WIDTH]]
    evidence = []
    for m in beam[: 3 if arm == "union3" else 1]:
        stats["chosen_groups"] += sum(len(g) > 1 for g in m.values())
        for s, t, q in edges:
            path, _ = alignment(q, m[s], m[t])
            if path:
                for arc in [*path, *witnesses.get((s, m[s]), []), *witnesses.get((t, m[t]), [])]:
                    fact = arc["evidence"]
                    if "title" in fact and fact not in evidence:
                        evidence.append(fact)
    return evidence[:20], stats


def warm(graph, rows, encoder):
    # Batch all possible local path texts so timings measure search with cached vectors.
    outgoing, _, _ = indices(directed_arcs(rows))
    texts = set()
    for node in outgoing:
        for path in forward_paths(node, outgoing):
            texts.update((path_text(path), relation_sequence_text(path)))
    labels = {n["id"]: n["label"] for n in graph["nodes"]}
    texts.update(query_edge_text(e, labels) for e in graph["edges"])
    texts.update(e["relation"] for e in graph["edges"])
    encoder.encode_many(texts)


def run(out_dir):
    base = Path("data/evaluation")
    graph_dir = base / "hotpotqa-feasibility-20-graph"
    queries = {r["id"]: r for r in read_jsonl(graph_dir / "query-extractions.jsonl")}
    contexts = {r["digest"]: r for r in read_jsonl(graph_dir / "context-extractions.jsonl")}
    frozen = {
        r["id"]: r
        for r in read_jsonl(
            base / "hotpotqa-confirmation-180-graph-aware/structured-retrieval.jsonl"
        )
    }
    inputs, gold = load_hotpot_split(
        Path("data/hotpotqa/validation.parquet"),
        Path("configs/splits/hotpotqa-e1.json"),
        "development",
        60,
        20,
    )
    encoder = OnnxRelationEncoder()
    out_dir.mkdir(exist_ok=True, parents=True)
    rows = []
    for i, example in enumerate(inputs):
        record = frozen[example.id]
        graph = queries[example.id]["graph"]
        titles = {s.title: None for s in example.sentences if s.title in record["selected_titles"]}
        triples = selected_triples(example, list(titles), contexts)
        if len(triples) != record["triples"]:
            raise ValueError(f"Pool differs for {example.id}")
        encoder.cache.clear()
        for world, (pool, edit) in representations(graph, triples).items():
            warm(graph, pool, encoder)
            if pool != contraction(pool):
                warm(graph, contraction(pool), encoder)
            for arm in ARMS[i % len(ARMS) :] + ARMS[: i % len(ARMS)]:
                started = perf_counter()
                facts, counts = retrieve(graph, pool, arm, encoder)
                evidence, _ = evidence_from_match(example, facts, 5)
                elapsed = perf_counter() - started
                key = evidence_key(evidence)
                if (
                    world == "original"
                    and arm == "path"
                    and key != evidence_key(record["evidence"])
                ):
                    raise ValueError(f"Baseline evidence differs for {example.id}")
                rows.append(
                    dict(
                        id=example.id,
                        world=world,
                        arm=arm,
                        edit=edit,
                        evidence=key,
                        seconds=elapsed,
                        **counts,
                        **supporting_metrics(set(key), gold[example.id].supporting_facts),
                    )
                )
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(inputs)}", flush=True)
    (out_dir / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = summarize(rows)
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def summarize(rows):
    clean = {(r["id"], r["arm"]): r for r in rows if r["world"] == "original"}
    report = {}
    for arm in ARMS:
        arm_rows = [r for r in rows if r["arm"] == arm]
        by_world = {}
        for world in ("original", *WORLDS):
            pairs = [(r, clean[r["id"], arm]) for r in arm_rows if r["world"] == world]
            if pairs:
                by_world[world] = dict(
                    n=len(pairs),
                    f1=mean(r["support_f1"] for r, _ in pairs),
                    drop=mean(o["support_f1"] - r["support_f1"] for r, o in pairs),
                    degraded=sum(r["support_f1"] < o["support_f1"] for r, o in pairs),
                    stable=sum(r["evidence"] == o["evidence"] for r, o in pairs),
                )
        report[arm] = dict(
            worlds=by_world,
            seconds=sum(r["seconds"] for r in arm_rows),
            states=sum(r["states"] for r in arm_rows),
            groups=sum(r["enumerated_groups"] for r in arm_rows),
            group_uses=sum(r["chosen_groups"] for r in arm_rows),
            mean_drop=mean(v["drop"] for k, v in by_world.items() if k != "original"),
        )
    # Each question contributes a single observation, even if it has several rewrites.
    indexed = {(r["id"], r["world"], r["arm"]): r["support_f1"] for r in rows}
    worlds = [w for w in WORLDS if w in report["path"]["worlds"]]
    ids = [i for i, a in clean if a == "path" and all((i, w, a) in indexed for w in worlds)]
    paired = {}
    if ids:
        for control in ARMS[:-1]:
            deltas = [
                mean(
                    (indexed[i, w, "groups"] - indexed[i, "original", "groups"])
                    - (indexed[i, w, control] - indexed[i, "original", control])
                    for w in worlds
                )
                for i in ids
            ]
            paired[control] = dict(
                questions=len(ids),
                delta=mean(deltas),
                bootstrap_95=bootstrap_interval(deltas),
                p=sign_flip_pvalue(deltas),
                **direction_counts(deltas),
            )
    report["paired_change_on_common_questions"] = paired
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/evaluation/granularity-dev60"))
    print(json.dumps(run(parser.parse_args().out_dir), indent=2))
