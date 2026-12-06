"""Build the common local graph once, with anchors inferred only from the author's pattern."""

import itertools
import json
import pickle
import sqlite3
import time
from collections import defaultdict
from functools import lru_cache

from factkg_e1_pilot import bm25_incident, direct_id_variants, link_candidates, read_jsonl
from factkg_role_holdout_inputs import FROZEN, OUT
from factkg_simgrag_certificate import KG, RELATIONS

from soft_isomorphism.matching import Triple


def fair_merge(lists):
    return dict.fromkeys(
        t for layer in itertools.zip_longest(*lists) for t in layer if t is not None
    )


def local_pool(claim, graph, kg, db, incident):
    labels = list(dict.fromkeys(x for s, _, t in graph for x in (s, t) if "UNKNOWN" not in x))[:8]
    starts = {}
    for label in labels:
        ids = direct_id_variants(label, kg) + [label, '"' + label.strip('"') + '"']
        if not any(n in kg for n in ids):
            ids += link_candidates(db, label)
        starts[label] = list(dict.fromkeys(n for n in ids if n in kg))[:2]
    seeds = set(itertools.chain.from_iterable(starts.values()))
    supporters = defaultdict(set)
    for label, nodes in starts.items():
        for seed in nodes:
            for t in incident(seed):
                other = t.target if t.source == seed else t.source
                if other not in seeds and not other.startswith('"'):
                    supporters[other].add(label)

    def ranked(node):
        ts = incident(node)
        # Stable priority for connections to two distinct mentions, then lexical relevance.
        top = bm25_incident(ts, claim, limit=len(ts))

        def support(t):
            other = t.target if t.source == node else t.source
            return len(starts) + 1 if other in seeds else len(supporters.get(other, ()))

        return sorted(top, key=lambda t: -support(t))

    first = list(fair_merge([ranked(n)[:48] for n in sorted(seeds)]))
    pivots = list(dict.fromkeys(n for t in first for n in (t.source, t.target) if n in supporters))
    pivots = sorted(pivots, key=lambda n: -len(supporters[n]))[:8]
    second = list(fair_merge([ranked(n)[:32] for n in pivots]))
    ordered = list(dict.fromkeys(first[:160] + second + first[160:]))[:256]
    return (
        starts,
        pivots,
        [(f.source, f.relation, f.target) for f in ordered],
        sum(len(incident(x)) for x in set(pivots) | seeds),
    )


def main():
    with KG.open("rb") as f:
        kg = pickle.load(f)
    allowed = set(pickle.loads(RELATIONS.read_bytes()))

    @lru_cache(maxsize=256)
    def incident(node):
        out = []
        for p, values in kg.get(node, {}).items():
            rel = p.removeprefix("~")
            if rel not in allowed:
                continue
            for other in values:
                out.append(
                    Triple(other, rel, node) if p.startswith("~") else Triple(node, rel, other)
                )
                if len(out) == 8192:
                    return out
        return out

    patterns = {r["id"]: r["graph"] for r in read_jsonl(OUT / "patterns.jsonl")}
    manifest = read_jsonl(FROZEN)
    if set(patterns) != {r["id"] for r in manifest}:
        raise ValueError("Missing query patterns")
    path = OUT / "pools.jsonl"
    seen = {r["id"] for r in read_jsonl(path)} if path.exists() else set()
    with (
        sqlite3.connect("file:data/factkg/index/entities-fts.sqlite?mode=ro", uri=True) as db,
        path.open("a") as out,
    ):
        for i, r in enumerate(manifest):
            if r["id"] in seen:
                continue
            t = time.perf_counter()
            seeds, pivots, facts, n = local_pool(r["claim"], patterns[r["id"]], kg, db, incident)
            data = dict(
                id=r["id"],
                seeds=seeds,
                pivots=pivots,
                facts=facts,
                index_input_edges=n,
                seconds=time.perf_counter() - t,
            )
            out.write(json.dumps(data, ensure_ascii=False) + "\n")
            out.flush()
            if (i + 1) % 12 == 0:
                print("Pools", i + 1, flush=True)


if __name__ == "__main__":
    main()
