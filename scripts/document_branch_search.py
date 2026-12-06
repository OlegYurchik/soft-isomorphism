"""Find up to two certified assignments per subgraph with an independent metered query."""

import gzip
import json
import pickle
from functools import lru_cache
from itertools import chain

from document_branch_inputs import OUT
from document_edge_choice import BASE_LIMIT, anchor_side
from document_join_search import Index, LimitReached, Query, verify
from document_subgraph_inputs import write_archive
from factkg_e4_experiment import OnnxRelationEncoder
from factkg_h11_type_sample import KG


def arms(size):
    mid = (size + 2) // 2
    all_edges = list(range(size))
    variants = dict(
        joint=all_edges, left=all_edges[:mid], right=[0, *all_edges[mid:]], no_center=all_edges[1:]
    )
    if size >= 4:
        variants.update({f"drop_{i}": [j for j in all_edges if j != i] for i in all_edges[1:]})
    return variants


def assignments(query, anchors, edges, indices):
    """Use one anchor to enumerate, then check every required constraint. No gold argument."""
    plans = []
    by_slot = [[], []]
    occupied = set(anchors)
    for i in indices:
        if i == 0:
            continue
        slot = min(edges[i][::2])
        side = anchor_side(anchors, edges[i])
        size = sum(n for _, n, _ in query.plan(*side))
        if not size:
            return
        plans.append((size, i, slot, side))
        by_slot[slot].append((i, side))
    _, _, start, side = min(plans)
    other = 1 - start
    h, role, _ = edges[0]
    center = 0 in indices

    def scan_spokes(s, initial):
        for v in query.scan(*initial, occupied):
            if all(query.match(*cond, v) for _, cond in by_slot[s]):
                yield v

    if not center:
        other_start = min(p for p in plans if p[2] == other)[3]
        remaining = iter(scan_spokes(other, other_start))
        cache = []

    for x in scan_spokes(start, side):
        if center:
            partners = query.scan(x, start != h, role, occupied)
        else:
            # Subsequent x values can reuse the opposite candidates already read.
            partners = chain(tuple(cache), remaining)
        for y in partners:
            if not center and y not in cache:
                cache.append(y)
            if x == y:
                continue
            if center and not all(query.match(*cond, y) for _, cond in by_slot[other]):
                continue
            pair = (x, y) if start == 0 else (y, x)
            proof = {}
            if center:
                proof[0] = query.match(x, start != h, role, y)[1]
            for slot, checks in enumerate(by_slot):
                for i, cond in checks:
                    proof[i] = query.match(*cond, pair[slot])[1]
            yield pair, [proof[i] for i in indices]
        if not center and not cache:
            return


def search(
    index, mode, score, anchors, edges, indices, limit=BASE_LIMIT, enumerate_pairs=assignments
):
    query = Query(index, mode, score, limit)
    hits = []
    try:
        for pair, proof in enumerate_pairs(query, anchors, edges, indices):
            hits.append(dict(pair=pair, facts=proof))
            if len(hits) == 2:
                break
        status = ("empty", "unique", "ambiguous")[len(hits)]
    except LimitReached:
        status = "limit"
    return dict(status=status, hits=hits, cost=dict(query.cost))


def main():
    with gzip.open(OUT / "queries.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    with gzip.open(OUT / "followup-queries.jsonl.gz", "rt") as f:
        rows.extend(map(json.loads, f))
    with KG.open("rb") as f:
        graph = pickle.load(f)
    index = Index(graph)
    print("Snapshot loaded", flush=True)
    encoder = OnnxRelationEncoder()
    labels = {p for d in rows for _, p, _ in d["edges"]}
    properties = set()
    for adj in graph.values():
        properties.update(adj)
    encoder.encode_many(labels | {p for p in properties if not p.startswith("~")})

    @lru_cache(maxsize=400000)
    def score(a, b):
        return round(1_000_000 * encoder.similarity(a, b))

    output, follow, diagnostics = [], [], []
    for d in rows:
        modes = ("soft",) if isinstance(d["article"], int) else ("literal", "soft")
        for mode in modes:
            variants = arms(d["size"])
            preds = {
                name: search(index, mode, score, d["anchors"], d["edges"], ids)
                for name, ids in variants.items()
            }
            # Separate offline checks of physical witnesses and gold feasibility.
            audit = Query(index, mode, score, 10**12)
            gold_edges = [
                bool(verify(audit, d["gold"], d["anchors"], [edge])) for edge in d["edges"]
            ]
            extended = {
                name: search(
                    index, mode, score, d["anchors"], d["edges"], variants[name], limit=131072
                )
                for name, r in preds.items()
                if r["status"] == "limit" and all(gold_edges)
            }
            if extended:
                diagnostics.append(
                    dict(article=d["article"], size=d["size"], mode=mode, arms=extended)
                )
            for name, r in (*preds.items(), *extended.items()):
                ids = variants[name]
                for hit in r["hits"]:
                    assert all(t in graph[h][p] for h, p, t in hit["facts"])
                if r["status"] in ("unique", "empty"):
                    assert any(list(hit["pair"]) == d["gold"] for hit in r["hits"]) == all(
                        gold_edges[i] for i in ids
                    )
            target = follow if d["split"] == "train" else output
            target.append(
                dict(
                    article=d["article"],
                    size=d["size"],
                    split=d["split"],
                    mode=mode,
                    new=d["new"],
                    gold_edges=gold_edges,
                    arms=preds,
                )
            )
    write_archive(OUT / "decisions.jsonl.gz", output)
    write_archive(OUT / "followup-decisions.jsonl.gz", follow)
    write_archive(OUT / "extended.jsonl.gz", diagnostics)
    print(len(output), len(follow), len(diagnostics), encoder.model_sha256, flush=True)


if __name__ == "__main__":
    main()
