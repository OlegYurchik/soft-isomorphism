"""Find an unnamed KG vertex by following two explicit query values to the same neighbour."""

import json
import pickle
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from factkg_e1_pilot import direct_id_variants, norm, write_jsonl
from factkg_e4_experiment import SIMILARITY_THRESHOLD, OnnxRelationEncoder, relation_text
from factkg_h11_cost_gate import by_id
from factkg_h11_shared_sample import KINDS, OUT, WORK

PRONOUNS = {"?", "he", "she", "they", "it", "someone", "somebody", "something"}
CLASSES = set(KINDS.split("|")) | {
    "country",
    "college",
    "team",
    "officeholder",
    "airport",
    "organisation",
    "organization",
    "record label",
    "place",
    "location",
    "character",
    "man",
    "woman",
    "musical artist",
    "soccer player",
    "football player",
    "officeholder",
    "work",
    "vessel",
    "car",
    "airline",
}
FIELDS = ("source", "relation", "target")
ARMS = ("independent", "shared")


def surface(s):
    return " ".join(re.findall(r"[^\W_]+", norm(s)))


def generic(s):
    head = re.sub(r"^(?:(?:the|this|that|an?|some|another)\s+)", "", norm(s))
    return head in CLASSES or head in PRONOUNS


def iso_date(s):
    clean = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", s.strip().casefold()).replace(",", "")
    for fmt in ("%Y-%m-%d", "%B %d %Y", "%b %d %Y", "%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(clean, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def exact_anchors(label, claim, ids, kg):
    if not surface(label) or norm(label) in PRONOUNS:
        return []
    date = iso_date(label)
    present = f" {surface(label)} " in f" {surface(claim)} "
    if not present and date:
        # A normalized ISO label may have been extracted from a month-name date in the text.
        spans = re.findall(
            r"\b(?:[a-z]+\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}|"
            r"\d{1,2}(?:st|nd|rd|th)?\s+[a-z]+\s+\d{4}|\d{4}-\d{2}-\d{2})\b",
            claim,
            re.I,
        )
        present = any(iso_date(span) == date for span in spans)
    if not present:
        return []
    ids = {x for x in ids if norm(x.strip('"')) == norm(label)}
    ids.update(direct_id_variants(label, kg))
    ids.add('"' + label + '"')
    if date:
        ids.add('"' + date + '"')
    if re.fullmatch(r"[+-]?\d+", label):
        ids.add('"' + label + '.0"')
    return sorted(i for i in ids if i in kg)


def ranked_supports(
    graph, focus, anchors, kg, encoder, threshold=SIMILARITY_THRESHOLD, accept_weak=None
):
    """Use physical directions in DBpedia. An inverse predicate is indexed at the object."""
    matches = []
    labels = {n["id"]: n["label"] for n in graph["nodes"]} if accept_weak else {}
    for edge in graph["edges"]:
        if edge.get("polarity") == "negative" or edge["source"] == edge["target"]:
            continue
        if focus not in (edge["source"], edge["target"]):
            continue
        outbound = focus == edge["source"]
        other = edge["target"] if outbound else edge["source"]
        for anchor in anchors.get(other, []):
            neighbourhood = kg[anchor]
            predicates = [r for r in neighbourhood if r.startswith("~") == outbound]
            encoder.encode_many({edge["relation"], *[p.removeprefix("~") for p in predicates]})
            for p in predicates:
                relation = p.removeprefix("~")
                similarity = encoder.similarity(
                    relation_text(edge["relation"]), relation_text(relation)
                )
                if similarity < threshold:
                    continue
                if (
                    similarity < SIMILARITY_THRESHOLD
                    and accept_weak is not None
                    and not accept_weak(
                        edge["relation"], labels[other], anchor, relation, outbound, kg
                    )
                ):
                    continue
                for centre in neighbourhood[p]:
                    if not centre or centre.startswith('"') or centre == anchor:
                        continue
                    triple = (centre, relation, anchor) if outbound else (anchor, relation, centre)
                    matches.append(
                        (similarity, other, anchor, centre, triple, edge["relation"], focus)
                    )
    return sorted(matches, key=lambda x: (-x[0], x[1], x[4]))


def select_distinct(ranked, budget):
    selected, nodes, values, facts = [], set(), set(), set()
    for hit in ranked:
        _, node, anchor, _, fact, _, _ = hit
        if node in nodes or norm(anchor.strip('"')) in values or fact in facts:
            continue
        selected.append(hit)
        nodes.add(node)
        values.add(norm(anchor.strip('"')))
        facts.add(fact)
        if len(selected) == budget:
            break
    return selected


def ranking_key(hits):
    return -len(hits), -sum(h[0] for h in hits), tuple(h[4] for h in hits)


def query_stars(graph):
    for node in graph["nodes"]:
        if generic(node["label"]):
            focus = node["id"]
            others = {
                e["target"] if e["source"] == focus else e["source"]
                for e in graph["edges"]
                if focus in (e["source"], e["target"])
                and e["source"] != e["target"]
                and e.get("polarity") != "negative"
            }
            yield focus, others


def rerank(pool, original, kg, encoder, *, threshold=SIMILARITY_THRESHOLD, accept_weak=None):
    budget = len(original)
    graph = pool["graph"]
    labels = {n["id"]: n["label"] for n in graph["nodes"]}
    choices = {arm: [] for arm in ARMS}
    trace = dict(
        budget=budget,
        generic_focus=False,
        two_query_neighbours=False,
        two_anchors=False,
        compatible_pair_without_budget=False,
        shared_pair_without_budget=False,
        two_relations=False,
        shared_candidate=False,
    )
    anchors = {}
    for focus, others in query_stars(graph):
        trace["generic_focus"] = True
        if len(others) < 2:
            continue
        trace["two_query_neighbours"] = True
        for other in others - anchors.keys():
            anchors[other] = exact_anchors(
                labels[other], pool["text"], pool["candidate_ids"].get(other, []), kg
            )
        if sum(bool(anchors[o]) for o in others) < 2:
            continue
        trace["two_anchors"] = True
        ranked = ranked_supports(graph, focus, anchors, kg, encoder, threshold, accept_weak)
        independent = select_distinct(ranked, max(2, budget))
        if len(independent) < 2:
            continue
        trace["compatible_pair_without_budget"] = True
        if budget >= 2:
            trace["two_relations"] = True
            choices["independent"].append(independent)
        by_centre = defaultdict(list)
        for hit in ranked:
            by_centre[hit[3]].append(hit)
        for hits in by_centre.values():
            if len(hits) >= 2:
                joint = select_distinct(hits, max(2, budget))
                if len(joint) >= 2:
                    trace["shared_pair_without_budget"] = True
                    if budget >= 2:
                        trace["shared_candidate"] = True
                        choices["shared"].append(joint)
    old = [tuple(t[k] for k in FIELDS) for t in original]
    results = {}
    for arm in ARMS:
        hits = min(choices[arm], key=ranking_key, default=[])
        if hits:
            keys = list(dict.fromkeys([*[h[4] for h in hits], *old]))[:budget]
            selected = (
                original
                if set(keys) == set(old)
                else [dict(zip(FIELDS, k, strict=True)) for k in keys]
            )
        else:
            selected = original
        if len(selected) != budget:
            raise ValueError("Evidence budget changed")
        results[arm] = {
            "match": {"evidence": selected},
            "supports": [
                {
                    "score": h[0],
                    "anchor": h[2],
                    "centre": h[3],
                    "fact": h[4],
                    "query_relation": h[5],
                    "focus_node": h[6],
                }
                for h in hits
            ],
        }
    return results, trace


def retrieve():
    full = by_id(WORK / "match/full.jsonl")
    started = time.monotonic()
    with Path("data/factkg/data/dbpedia_2015_undirected_light.pickle").open("rb") as stream:
        kg = pickle.load(stream)
    graph_loaded = time.monotonic()
    encoder = OnnxRelationEncoder()
    encoder_ready = time.monotonic()
    outputs = {a: [] for a in ARMS}
    with (WORK / "pools/candidate-pools.jsonl").open() as stream:
        for line in stream:
            pool = json.loads(line)
            i = pool["id"]
            if i not in full:
                continue
            original = full[i]
            if pool["text"] != original["text"]:
                raise ValueError("Claim mismatch")
            arms, trace = rerank(pool, original["match"]["evidence"], kg, encoder)
            for a in ARMS:
                for support in arms[a]["supports"]:
                    support["h11_centre"] = original["match"]["mapping"].get(support["focus_node"])
                outputs[a].append(dict(id=i, text=pool["text"], trace=trace, **arms[a]))
    for a, rows in outputs.items():
        if {r["id"] for r in rows} != full.keys() or len(rows) != len(full):
            raise ValueError("Incomplete retrieval")
        write_jsonl(WORK / f"match/{a}.jsonl", rows)
    finished = time.monotonic()
    pool_stats = json.loads((WORK / "pools/candidate-pools-summary.json").read_text())
    base_stats = json.loads((WORK / "match/structural-summary.json").read_text())
    profile = dict(
        fallbacks=len(full),
        common_pools_wall_s=pool_stats["run_wall_seconds"],
        h11_graph_matching_wall_s=base_stats["variants"]["full"]["seconds"],
        kg_load_wall_s=graph_loaded - started,
        encoder_load_wall_s=encoder_ready - graph_loaded,
        both_rerankers_and_pool_io_wall_s=finished - encoder_ready,
    )
    (OUT / "timing.json").write_text(json.dumps(profile, indent=2) + "\n")
    example = json.loads((OUT / "development-example.json").read_text())
    arms, trace = rerank(example, example["h11_facts"], kg, encoder)
    (OUT / "development-example-retrieval.json").write_text(
        json.dumps(dict(id=example["id"], trace=trace, arms=arms), indent=2) + "\n"
    )
    print(json.dumps(profile), flush=True)


if __name__ == "__main__":
    retrieve()
