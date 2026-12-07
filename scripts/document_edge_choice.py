"""Choose one document clue without access to the target identities."""

import gzip
import json
import pickle
import time
from collections import Counter
from functools import lru_cache

from document_edge_inputs import OUT
from document_join_search import Index, LimitReached, Query, candidates, verify
from document_subgraph_inputs import write_archive
from factkg_e4_experiment import OnnxRelationEncoder
from factkg_h11_type_sample import KG

METHODS = ("first", "rare", "bound")
BASE_LIMIT, PAIR_LIMIT, EXTRA_LIMIT = 8192, 256, 2048


def anchor_side(anchors, edge):
    h, role, t = edge
    return anchors[max(h, t) - 2], h < 2, role


def base_pool(query, anchors, edges):
    pool = set()
    try:
        for pair in candidates(query, anchors, edges, "rare"):
            if verify(query, pair, anchors, edges):
                pool.add(pair)
                if len(pool) > PAIR_LIMIT:
                    return [], "pair_limit"
    except LimitReached:
        return [], "read_limit"
    return sorted(pool), "complete"


def select(query, anchors, edges, clues, pool, method):
    if method == "first":
        return clues[0]
    frequencies = [Counter(pair[i] for pair in pool) for i in (0, 1)]
    ranks = []
    for i in clues:
        side = anchor_side(anchors, edges[i])
        size = sum(n for _, n, _ in query.plan(*side))
        if size:
            rank = size
            if method == "bound":
                slot = min(edges[i][::2])
                rank = sum(n for _, n in frequencies[slot].most_common(size))
            ranks.append((rank, i))
    return min(ranks)[1] if ranks else clues[0]


def refine(query, anchors, edges, clues, pool, method):
    chosen = None
    survivors = []
    try:
        chosen = select(query, anchors, edges, clues, pool, method)
        side = anchor_side(anchors, edges[chosen])
        slot = min(edges[chosen][::2])
        survivors = [p for p in pool if query.match(*side, p[slot])]
    except LimitReached:
        return chosen, None
    return chosen, survivors


def run(index, score, row, mode):
    anchors, edges = row["anchors"], row["edges"]
    seed, clues = row["seed"], row["clues"]
    initial = [edges[i] for i in seed]
    query = Query(index, mode, score, BASE_LIMIT)
    pool, status = base_pool(query, anchors, initial)
    records = {}
    for method in ("base", *METHODS):
        extra = Query(index, mode, score, EXTRA_LIMIT)
        chosen, survivors = None, pool if status == "complete" else None
        if method != "base" and len(pool) >= 2:
            chosen, survivors = refine(extra, anchors, edges, clues, pool, method)
        pair = survivors[0] if survivors and len(survivors) == 1 else None
        records[method] = dict(
            chosen=chosen,
            after=None if survivors is None else len(survivors),
            pair=pair,
            cost=dict(extra.cost),
        )
        # Evaluation only. Neither candidate generation nor clue selection receives the gold IDs.
        records[method]["retains_gold"] = survivors is not None and tuple(row["gold"]) in survivors
    audit = Query(index, mode, score, 10**12)
    gold = tuple(row["gold"])
    choices = []
    if len(pool) >= 2:
        for i in clues:
            side = anchor_side(anchors, edges[i])
            slot = min(edges[i][::2])
            survivors = [p for p in pool if audit.match(*side, p[slot])]
            choices.append(
                dict(
                    edge=i,
                    count=len(survivors),
                    keeps_gold=gold in survivors,
                    single=survivors[0] if len(survivors) == 1 else None,
                )
            )
    for rec in records.values():
        pair = rec["pair"]
        rec["decision"] = "abstain" if pair is None else "correct" if pair == gold else "wrong"
        if pair is not None:
            checked = initial + ([] if rec["chosen"] is None else [edges[rec["chosen"]]])
            proof = verify(audit, pair, anchors, checked)
            assert proof and all(t in index.graph[h][p] for h, p, t in proof[1])
            rec["witnesses"] = proof[1]
            rec["whole_document"] = bool(verify(audit, pair, anchors, edges))
    return dict(
        article=row["article"],
        split=row["split"],
        new=row["new"],
        mode=mode,
        status=status,
        before=len(pool) if status == "complete" else None,
        has_gold=gold in pool,
        base_cost=dict(query.cost),
        methods=records,
        oracle=choices,
    )


def experiment(run_query, filename):
    with gzip.open(OUT / "queries.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    start = time.perf_counter()
    with KG.open("rb") as f:
        graph = pickle.load(f)
    index = Index(graph)
    print("snapshot loaded", round(time.perf_counter() - start, 2), flush=True)
    encoder = OnnxRelationEncoder()
    labels = {p for d in rows for _, p, _ in d["edges"]}
    properties = set()
    for values in graph.values():
        properties.update(values)
    encoder.encode_many(labels | {p for p in properties if not p.startswith("~")})

    @lru_cache(maxsize=400000)
    def score(a, b):
        return round(1_000_000 * encoder.similarity(a, b))

    results = []
    for row in rows:
        modes = ("literal", "soft") if row["split"].startswith("web-") else ("soft",)
        results.extend(run_query(index, score, row, mode) for mode in modes)
    write_archive(OUT / filename, results)
    print(len(results), encoder.model_sha256, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    experiment(run, "decisions.jsonl.gz")
