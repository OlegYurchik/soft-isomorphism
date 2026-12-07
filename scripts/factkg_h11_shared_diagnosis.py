"""Measure whether a connected pair exists upstream of the frozen relation threshold."""

import json
import pickle
from collections import defaultdict
from pathlib import Path

from factkg_e1_pilot import read_jsonl
from factkg_e4_experiment import SIMILARITY_THRESHOLD, OnnxRelationEncoder
from factkg_h11_shared_sample import OUT, WORK
from factkg_h11_shared_vertex import exact_anchors, query_stars, ranked_supports, select_distinct


def diagnose(pool, kg, encoder):
    graph = pool["graph"]
    labels = {n["id"]: n["label"] for n in graph["nodes"]}
    best = None
    separate = False
    for focus, others in query_stars(graph):
        if len(others) < 2:
            continue
        anchors = {
            i: exact_anchors(labels[i], pool["text"], pool["candidate_ids"].get(i, []), kg)
            for i in others
        }
        if sum(bool(a) for a in anchors.values()) < 2:
            continue
        hits = ranked_supports(graph, focus, anchors, kg, encoder, threshold=0.0)
        separate |= len(select_distinct(hits, 2)) == 2
        by_centre = defaultdict(list)
        for h in hits:
            by_centre[h[3]].append(h)
        for items in by_centre.values():
            if len(items) < 2:
                continue
            pair = select_distinct(items, 2)
            if len(pair) < 2:
                continue
            # The weaker of two edges determines whether this pair passes the frozen threshold.
            rank = (-min(h[0] for h in pair), -sum(h[0] for h in pair), tuple(h[4] for h in pair))
            if best is None or rank < best[0]:
                best = (
                    rank,
                    [{"query_relation": h[5], "fact": h[4], "cosine": h[0]} for h in pair],
                )
    return {"two_directed_facts": separate, "best_joint_pair": best[1] if best else []}


def main():
    cases = {
        r["id"]: r for r in read_jsonl(OUT / "cases.jsonl") if r.get("trace", {}).get("two_anchors")
    }
    with Path("data/factkg/data/dbpedia_2015_undirected_light.pickle").open("rb") as stream:
        kg = pickle.load(stream)
    encoder = OnnxRelationEncoder()
    records = {}
    with (WORK / "pools/candidate-pools.jsonl").open() as stream:
        for line in stream:
            pool = json.loads(line)
            i = pool["id"]
            if i in cases:
                r = diagnose(pool, kg, encoder)
                strong = (
                    bool(r["best_joint_pair"])
                    and min(h["cosine"] for h in r["best_joint_pair"]) >= SIMILARITY_THRESHOLD
                )
                if strong != cases[i]["trace"]["shared_pair_without_budget"]:
                    raise ValueError("Diagnosis does not reproduce the frozen pair criterion")
                records[i] = r
    if records.keys() != cases.keys():
        raise ValueError("Incomplete diagnostic sample")
    example = json.loads((OUT / "development-example.json").read_text())
    output = dict(holdout=records, development_example=diagnose(example, kg, encoder))
    (OUT / "structural-diagnosis.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
