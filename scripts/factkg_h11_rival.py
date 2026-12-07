"""Look for a typed, same-name rival supported by a second entity and a matching relation."""

import argparse
import json
import pickle
import re
from collections import defaultdict

from factkg_e1_pilot import read_jsonl, write_jsonl
from factkg_e4_experiment import OnnxRelationEncoder, relation_text
from factkg_h11_contradiction import (
    FACTKG,
    FRESH,
    HOLDOUT,
    OUT,
    TYPE_PREDICATES,
    aliases,
    by_id,
    digest,
    mentioned,
    predicate_key,
    right_tail,
    tally,
    words,
)

KINDS = set(
    "aircraft airplane airport album astronaut athlete author band baseball basketball book "
    "building car city club college company country director district engine episode film "
    "filmmaker "
    "footballer football ground hospital hotel lake language magazine military mountain movie "
    "musician novel player poet politician president railway river school series ship singer "
    "single song stadium station team television town train university "
    "vessel village writer".split()
)


def nearby_kinds(claim, literal):
    text = words(claim).split()
    name = words(literal).split()
    if not name:
        return set()
    result = set()
    for i in range(len(text) - len(name) + 1):
        if text[i : i + len(name)] == name:
            result.update(text[max(0, i - 6) : i])
            result.update(text[i + len(name) : i + len(name) + 6])
    return result & KINDS


def analyse(pool, match, similarity):
    triples = pool["pool_triples"]
    incident = defaultdict(list)
    kinds = defaultdict(set)
    for t in triples:
        s, o = t["source"], t["target"]
        incident[s].append((True, t, o))
        incident[o].append((False, t, s))
        if predicate_key(t) in TYPE_PREDICATES:
            kinds[s].update(words(o).split())
    indexed = defaultdict(set)
    for entity in incident:
        if entity.startswith('"'):
            continue
        for alias in aliases(entity):
            indexed[alias].add(entity)
        qualifier = re.search(r"\(([^()]*)\)$", entity)
        if qualifier:
            kinds[entity].update(words(qualifier[1]).split())
    graph = pool["graph"]
    labels = {n["id"]: n["label"] for n in graph["nodes"]}
    evidence_vertices = {t[key] for t in match["evidence"] for key in ("source", "target")}
    trace = {
        "name_rival": False,
        "typed_rival": False,
        "named_neighbour": False,
        "linked_rival": False,
        "best_neighbour": None,
        "witnesses": [],
    }
    for node, label in labels.items():
        old = match["mapping"].get(node)
        if (
            not old
            or old not in evidence_vertices
            or old.startswith('"')
            or not mentioned(label, pool["text"])
        ):
            continue
        rivals = indexed[words(label)] - {old}
        trace["name_rival"] |= bool(rivals)
        expected = nearby_kinds(pool["text"], label)
        typed = [x for x in sorted(rivals) if expected & kinds[x]]
        trace["typed_rival"] |= bool(typed)
        if not typed:
            continue
        neighbours = []
        for edge in graph["edges"]:
            for end, other in (("source", "target"), ("target", "source")):
                if (
                    edge[end] == node
                    and edge[other] != node
                    and mentioned(labels[edge[other]], pool["text"])
                ):
                    neighbours.append(
                        (end == "source", words(labels[edge[other]]), edge["relation"])
                    )
        witnesses = {}
        for candidate in [*typed, old]:
            if not expected & kinds[candidate]:
                continue
            for outgoing, t, target in incident[candidate]:
                for forward, name, relation in neighbours:
                    if forward != outgoing or name not in aliases(target):
                        continue
                    cosine = similarity(relation_text(relation), relation_text(t["relation"]))
                    if candidate != old:
                        trace["named_neighbour"] = True
                        best = trace["best_neighbour"]
                        if best is None or cosine > best["cosine"]:
                            trace["best_neighbour"] = dict(
                                candidate=candidate, query_relation=relation, fact=t, cosine=cosine
                            )
                    if cosine >= 0.60 and (
                        candidate not in witnesses or cosine > witnesses[candidate]["cosine"]
                    ):
                        witnesses[candidate] = dict(
                            candidate=candidate,
                            types=sorted(expected & kinds[candidate]),
                            fact=t,
                            query_relation=relation,
                            cosine=cosine,
                        )
        qualifying = [witnesses[x] for x in typed if x in witnesses]
        trace["linked_rival"] |= bool(qualifying)
        if old not in witnesses and len(qualifying) == 1:
            trace["witnesses"].append(dict(query_node=node, old=old, **qualifying[0]))
    return trace


def find(split):
    run = HOLDOUT if split == "holdout" else FRESH
    rows = read_jsonl(OUT / f"{split}-cases.jsonl")
    ids = {r["id"] for r in rows if "facts" in r}
    matches = by_id(run / "match/full.jsonl")
    encoder = None

    def similarity(q, relation):
        nonlocal encoder
        if encoder is None:
            encoder = OnnxRelationEncoder()
        return encoder.similarity(q, relation)

    records = []
    with (run / "pools/candidate-pools.jsonl").open() as stream:
        for line in stream:
            pool = json.loads(line)
            if pool["id"] in ids:
                records.append(
                    dict(id=pool["id"], **analyse(pool, matches[pool["id"]]["match"], similarity))
                )
    if len(records) != len(ids) or {r["id"] for r in records} != ids:
        raise ValueError("Unpaired candidate pools")
    write_jsonl(OUT / f"{split}-rivals.jsonl", records)


def score(split):
    rows = read_jsonl(OUT / f"{split}-cases.jsonl")
    trace = by_id(OUT / f"{split}-rivals.jsonl")
    if set(trace) != {r["id"] for r in rows if "facts" in r}:
        raise ValueError("Incomplete rival traces")
    removed = {i for i, t in trace.items() if t["witnesses"]}
    valid = sum(r["id"] in trace and r["gold"] == "FALSE" for r in rows)
    errors = len(trace) - valid
    lost = sum(r["id"] in removed and r["gold"] == "FALSE" for r in rows)
    avoided = len(removed) - lost
    p = right_tail(len(trace), errors, len(removed), avoided)
    summary = dict(
        **tally(
            ["UNKNOWN" if r["id"] in removed else r["h11"] for r in rows], [r["gold"] for r in rows]
        ),
        n=len(rows),
        eligible=len(trace),
        prevented=avoided,
        lost=lost,
        stages={
            k: sum(r[k] for r in trace.values())
            for k in ("name_rival", "typed_rival", "named_neighbour", "linked_rival")
        },
        veto_count=len(removed),
        extra_generative_tokens=0,
        random_p=p,
        passed=bool(
            errors
            and valid
            and avoided / errors >= 0.3
            and (valid - lost) / valid >= 0.8
            and p < 0.05
        ),
    )
    (OUT / f"{split}-rival-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def entity_coverage(split):
    """Post-hoc evaluation only. Gold entity IDs never enter retrieval or model prompts."""
    run = HOLDOUT if split == "holdout" else FRESH
    with (FACTKG / "factkg_test.pickle").open("rb") as stream:
        annotations = {digest(q): set(v["Entity_set"]) for q, v in pickle.load(stream).items()}
    rows = read_jsonl(OUT / f"{split}-cases.jsonl")
    cases = {r["id"]: r for r in rows if "facts" in r}
    records = []
    with (run / "pools/candidate-pools.jsonl").open() as stream:
        for line in stream:
            pool = json.loads(line)
            i = pool["id"]
            if i not in cases:
                continue
            r = cases[i]
            gold_entities = annotations[i]
            stages = {}
            for name, facts in (
                ("pool", pool["pool_triples"]),
                ("original", r["facts"][: r["original_facts"]]),
                ("panel", r["facts"]),
            ):
                found = {t[key] for t in facts for key in ("source", "target")}
                stages[name] = sorted(gold_entities & found)
            records.append(dict(id=i, gold=r["gold"], entities=sorted(gold_entities), **stages))
    if {r["id"] for r in records} != cases.keys() or len(records) != len(cases):
        raise ValueError("Incomplete coverage audit")
    write_jsonl(OUT / f"{split}-entity-coverage.jsonl", records)
    if split == "holdout":
        # A shared set of annotated entities can indicate a paraphrase or another fact about them.
        with (FACTKG / "factkg_dev.pickle").open("rb") as stream:
            annotations.update(
                {digest(q): set(v["Entity_set"]) for q, v in pickle.load(stream).items()}
            )
        old = read_jsonl(OUT.parent / "h11-cost-gate/cases.jsonl")
        previous = {frozenset(annotations[r["id"]]) for r in old}
        development = {frozenset(annotations[r["id"]]) for r in old if r["split"] == "external"}
        groups = [frozenset(annotations[r["id"]]) for r in rows]
        overlap = dict(
            distinct_entity_sets=len(set(groups)),
            claims_with_prior_entity_set=sum(g in previous for g in groups),
            claims_with_development_100_entity_set=sum(g in development for g in groups),
        )
        (OUT / "holdout-entity-overlap.json").write_text(json.dumps(overlap, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("find", "score", "entity-coverage"))
    cli.add_argument("--split", choices=("holdout", "development"), default="holdout")
    args = cli.parse_args()
    {"find": find, "score": score, "entity-coverage": entity_coverage}[args.step](args.split)
