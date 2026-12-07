"""Measure both complete join plans on every literal four-edge query in the census."""

import gzip
import json
import pickle
from collections import Counter

from document_branch_inputs import OUT
from document_branch_score import checks, decision
from document_branch_search import search
from document_edge_choice import anchor_side
from document_join_search import Index
from document_subgraph_inputs import write_archive
from factkg_h11_type_sample import KG


def materialized(query, anchors, edges, indices):
    """Filter each side first, then join the two small tables on the centre predicate."""
    assert indices == [0, 1, 2, 3]
    sides = [[], []]
    for i in indices[1:]:
        side = anchor_side(anchors, edges[i])
        size = sum(n for _, n, _ in query.plan(*side))
        if not size:
            return
        sides[min(edges[i][::2])].append((size, i, side))
    occupied = set(anchors)
    tables = []
    for checks_for_side in sides:
        table = []
        first = min(checks_for_side)[2]
        for x in query.scan(*first, occupied):
            proof = []
            for _, edge_index, cond in checks_for_side:
                witness = query.match(*cond, x)
                if witness is None:
                    break
                proof.append((edge_index, witness[1]))
            else:
                table.append((x, proof))
        if not table:
            return
        tables.append(table)
    h, role, _ = edges[0]
    for x, left in tables[0]:
        for y, right in tables[1]:
            if x != y and (center := query.match(x, h != 0, role, y)) is not None:
                yield (x, y), [center[1], *(fact for _, fact in sorted(left + right))]


def main():
    with gzip.open(OUT / "literal-census.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    with KG.open("rb") as f:
        graph = pickle.load(f)
    index = Index(graph)
    output = []
    groups = {}
    ids = [0, 1, 2, 3]
    for i, r in enumerate(rows):
        opts = dict(
            index=index,
            mode="literal",
            score=None,
            anchors=r["anchors"],
            edges=r["edges"],
            indices=ids,
        )
        plans = dict(walk=search(**opts), materialized=search(**opts, enumerate_pairs=materialized))
        labels = {}
        for name, v in plans.items():
            for hit in v["hits"]:
                hit["pair"] = list(hit["pair"])
                assert all(t in graph[h][p] for h, p, t in hit["facts"])
            checks(v, ids, r, 8192)
            labels[name] = decision(v, r["gold"])
            if v["status"] in ("unique", "empty"):
                assert (labels[name] == "correct") == r["feasible"]
        if "limit" not in labels.values():
            assert labels["walk"] == labels["materialized"]
            if plans["walk"]["status"] == "unique":
                assert plans["walk"]["hits"][0]["pair"] == plans["materialized"]["hits"][0]["pair"]
        groups_for_row = ["all", *sorted({split for split, _ in r["sources"]})]
        if r["confirmed"]:
            groups_for_row.append("seven")
        for group in groups_for_row:
            c = groups.setdefault(group, Counter())
            c["n"] += 1
            for name in plans:
                c[name + "_" + labels[name]] += 1
                c[name + "_reads"] += sum(plans[name]["cost"].values())
            c["gains"] += labels["materialized"] == "correct" and labels["walk"] != "correct"
            c["losses"] += labels["walk"] == "correct" and labels["materialized"] != "correct"
        output.append(dict(census_index=i, **plans))
    for c in groups.values():
        for name in ("walk", "materialized"):
            c[name + "_mean_reads"] = round(c[name + "_reads"] / c["n"], 2)
            for label in ("correct", "wrong", "empty", "ambiguous", "limit"):
                c.setdefault(name + "_" + label, 0)
    write_archive(OUT / "cost-comparison.jsonl.gz", output)
    (OUT / "cost-summary.json").write_text(json.dumps(groups, indent=2) + "\n")
    print(groups)


if __name__ == "__main__":
    main()
