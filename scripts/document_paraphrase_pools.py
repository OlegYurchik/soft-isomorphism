"""Generate candidate facts from the three anchors and topology alone; gold is evaluation-only."""

import argparse
import heapq
import json
import pickle
from collections import Counter
from functools import lru_cache

from document_paraphrase_inputs import OUT, PREVIOUS, archive
from document_subgraph_inputs import write_archive
from factkg_h11_type_sample import KG
from opiec_missing_inputs import digest


def tables(graph, cost):
    @lru_cache(maxsize=None)
    def neighbors(node):
        mapping = {}
        for prop, values in graph.get(node, {}).items():
            cost["headers"] += 1
            cost["entries"] += len(values)
            for value in values:
                mapping.setdefault(value, []).append(prop)
        return mapping

    return neighbors


def topology(anchors, edges, neighbors, cost, cap=64):
    by_slot = [[], []]
    for h, _, t in edges[1:]:
        by_slot[min(h, t)].append(anchors[max(h, t) - 2])
    left_a, left_b = map(neighbors, by_slot[0])
    right = neighbors(by_slot[1][0])
    occupied = set(anchors)

    def pairs():
        for x in sorted((left_a.keys() & left_b.keys()) - occupied):
            if x.startswith('"'):
                continue
            near = neighbors(x)
            for y in near.keys() & right.keys():
                if y == x or y in occupied or y.startswith('"'):
                    continue
                cost["pairs_seen"] += 1
                yield x, y

    if cap is None:
        return sorted(pairs())
    return heapq.nsmallest(cap, pairs(), key=lambda pair: (digest(json.dumps(pair)), pair))


def project(pairs, anchors, edges, neighbors):
    output = set()
    for pair in pairs:
        nodes = [*pair, *anchors]
        for h, _, t in edges:
            a, b = nodes[h], nodes[t]
            # Read at the already indexed anchor, or at X for the centre.
            if t >= 2 or (h == 1 and t == 0):
                a, b = b, a
            for prop in neighbors(a).get(b, ()):
                output.add((b, prop[1:], a) if prop.startswith("~") else (a, prop, b))
    return sorted(output)


def main(uncapped=False):
    rows = archive(OUT / "queries.jsonl.gz")
    seven = json.loads((PREVIOUS / "four-edge-cases.json").read_text())
    with KG.open("rb") as f:
        graph = pickle.load(f)
    output = []
    for row in rows:
        if row.get("exclude"):
            continue
        anchors, edges = row["anchors"], row["edges"]
        cost = Counter()
        neighbors = tables(graph, cost)
        pairs = topology(anchors, edges, neighbors, cost, None if uncapped else 64)
        facts = project(pairs, anchors, edges, neighbors)
        output.append(
            dict(
                id=row["id"],
                pool="blind",
                facts=facts,
                cost=dict(cost),
                retained=len(pairs),
                selected_gold=tuple(row["gold"]) in pairs,
            )
        )
        neighbors.cache_clear()
        if row["group"] == "seven" and not uncapped:
            case = next(
                c
                for c in seven
                if c["edges"] == edges
                and c["anchors"] == anchors
                and c["answer"]["pair"] == row["gold"]
            )
            pairs = [case["answer"]["pair"], *(h["pair"] for h in case["alternatives"])]
            cost = Counter()
            neighbors = tables(graph, cost)
            facts = project(pairs, anchors, edges, neighbors)
            original = {
                tuple(f) for h in [case["answer"], *case["alternatives"]] for f in h["facts"]
            }
            assert original <= set(facts)
            output.append(
                dict(
                    id=row["id"],
                    pool="contrast",
                    facts=facts,
                    cost=dict(cost),
                    retained=len(set(map(tuple, pairs))),
                    selected_gold=True,
                )
            )
            neighbors.cache_clear()
    write_archive(OUT / ("all-pools.jsonl.gz" if uncapped else "pools.jsonl.gz"), output)
    print(len(output), sum(len(d["facts"]) for d in output))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--uncapped", action="store_true")
    main(cli.parse_args().uncapped)
