"""Paired scoring of the same anonymous graph pattern by official and directed matchers."""

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

from document_paraphrase_inputs import OUT, archive
from document_subgraph_inputs import write_archive
from factkg_simgrag_certificate import AUTHOR, author_module

NAMES = ("sum", "maximum", "regret")


def directed_candidates(anchors, edges, facts, distance):
    props = defaultdict(set)
    outgoing = defaultdict(set)
    incoming = defaultdict(set)
    costs = Counter()
    for a, p, b in facts:
        props[a, b].add(p)
        outgoing[a].add(b)
        incoming[b].add(a)
    domains = [None, None]
    for h, _, t in edges[1:]:
        slot = min(h, t)
        anchor = anchors[max(h, t) - 2]
        values = (incoming[anchor] if h == slot else outgoing[anchor]) - set(anchors)
        domains[slot] = values if domains[slot] is None else domains[slot] & values
    rows = []
    for x in sorted(domains[0]):
        candidates = (outgoing[x] if edges[0][0] == 0 else incoming[x]) & domains[1]
        for y in sorted(candidates - {x}):
            nodes = [x, y, *anchors]
            proof = []
            ds = []
            for h, phrase, t in edges:
                a, b = nodes[h], nodes[t]
                ps = props[a, b]
                score, prop = min((distance(phrase, p), p) for p in ps)
                costs["compared_properties"] += len(ps)
                ds.append(score)
                proof.append([a, prop, b])
            rows.append(dict(pair=[x, y], facts=proof, distances=ds))
    costs["local_facts"] = len(facts)
    costs["directed_pairs"] = len(rows)
    return rows, dict(costs)


def choose(rows, method):
    if not rows:
        return dict(status="empty", hits=[])
    floors = [0.0] * 4
    if method == "regret":
        floors = list(map(min, zip(*(r["distances"] for r in rows), strict=True)))

    def key(r):
        total = math.fsum(r["distances"])
        if method == "sum":
            return (total,)
        return (max(d - f for d, f in zip(r["distances"], floors, strict=True)), total)

    keys = [key(row) for row in rows]
    best = min(keys)
    winners = [r for r, k in zip(rows, keys, strict=True) if k == best]
    if len(winners) > 1:
        return dict(status="tie", ties=len(winners), hits=[])
    return dict(status="unique", hits=winners, score=best)


class GroundedNodes:
    """Replace node linking by the exact given anchors for every arm of this experiment."""

    def __init__(self, nodes, anchors_in_query_order):
        self.nodes = nodes
        self.names = anchors_in_query_order

    def count(self):
        return len(self.nodes)

    def search(self, vectors, k):
        assert len(vectors) == len(self.names) and k == 1
        return [[dict(entity=dict(name=n), distance=0.0)] for n in self.names]


def external(enc, utils, config, anchors, edges, facts):
    import networkx as nx
    from factkg_simgrag_paired import ExactL2

    if not facts:
        return dict(status="empty", hits=[])
    physical = {tuple(f) for f in facts}
    adj = defaultdict(lambda: defaultdict(set))
    for a, p, b in physical:
        adj[a][p].add(b)
        adj[b][p].add(a)
    for a in anchors:
        adj[a]
    neighbors = {
        a: {p: sorted(v) for p, v in sorted(table.items())} for a, table in sorted(adj.items())
    }
    nodes = ["UNKNOWN_X", "UNKNOWN_Y", *anchors]
    pattern = [(nodes[h], s, nodes[t]) for h, s, t in edges]
    query = nx.Graph()
    for a, s, b in pattern:
        query.add_edge(a, b, relation=s)
    ordered_anchors = [a for a in query if a in anchors]
    properties = {p for _, p, _ in physical}
    assert len(properties) <= config["retriever"]["relation_sim_topk"]
    stores = {
        "FactKG_node": GroundedNodes(neighbors, ordered_anchors),
        "FactKG_relation": ExactL2(properties, enc),
    }
    adapters = {
        "src.utils": utils,
        "src.embedding_model": SimpleNamespace(EmbeddingModel=lambda _: enc),
        "src.vecdb": SimpleNamespace(VectorStore=stores.__getitem__),
    }
    with patch.dict(sys.modules, adapters):
        retriever = author_module("paraphrase_author_retriever", "src/retriever.py").Retriever(
            config, neighbors
        )
        matches = retriever.retrieve(pattern, mode="greedy")["results"]
        traversal = retriever._dfs_all_edges(query, ordered_anchors[0], [])
    hits = []
    for score, walk, reused in matches:
        mapping = {}
        roles = {}
        for (u, v), (x, p, y) in zip(traversal, walk, strict=True):
            for slot, name in ((u, x), (v, y)):
                assert mapping.setdefault(slot, name) == name
            roles[frozenset((u, v))] = p
        assert all(mapping[a] == a for a in anchors)
        proof = []
        for a, _, b in pattern:
            p = roles[frozenset((a, b))]
            f = (mapping[a], p, mapping[b])
            if f not in physical:
                f = (f[2], p, f[0])
            assert f in physical
            proof.append(f)
        hits.append(
            dict(pair=[mapping[n] for n in nodes[:2]], facts=proof, score=score, reused=reused)
        )
    return dict(status="returned" if hits else "empty", hits=hits)


def metric(enc):
    import numpy as np

    @lru_cache(maxsize=None)
    def distance(s, p):
        a, b = enc.cache[s], enc.cache[p]
        return math.sqrt(float(np.square(a - b).sum()))

    return distance


def main(uncapped=False):
    from factkg_simgrag_paired import Nomic

    queries = {q["id"]: q for q in archive(OUT / "queries.jsonl.gz")}
    prefix = "all-" if uncapped else ""
    pools = archive(OUT / (prefix + "pools.jsonl.gz"))
    enc = Nomic()
    utils = author_module("simgrag_utils", "src/utils.py")
    cfg = json.loads((AUTHOR / "configs/FactKG.json").read_text())
    cfg["retriever"]["node_sim_topk"] = 1
    if uncapped:
        cfg["retriever"]["timeout"] = 60
    strings = {w for r in queries.values() for w in r["anchors"] + r["phrases"]}
    strings.update(p for pool in pools for _, p, _ in pool["facts"])
    enc.encode(strings)

    distance = metric(enc)

    decisions = []
    timings = []
    for pool in pools:
        r = queries[pool["id"]]
        edges = [[h, s, t] for (h, _, t), s in zip(r["edges"], r["phrases"], strict=True)]
        args = (r["anchors"], edges, pool["facts"])
        start = time.perf_counter_ns()
        candidates, cost = directed_candidates(*args, distance)
        enumerate_ns = time.perf_counter_ns() - start
        methods = {m: choose(candidates, m) for m in NAMES}
        t = {}
        for m in NAMES:
            samples = []
            for _ in range(7):
                start = time.perf_counter_ns()
                choose(candidates, m)
                samples.append(time.perf_counter_ns() - start)
            t[m] = median(samples)
        start = time.perf_counter_ns()
        try:
            methods["simgrag"] = external(enc, utils, cfg, *args)
        except Exception as exc:
            if not uncapped or str(exc) != "retrieval run time out":
                raise
            methods["simgrag"] = dict(status="timeout", hits=[])
        t["simgrag_adapter_and_search"] = time.perf_counter_ns() - start
        timings.append(dict(id=r["id"], pool=pool["pool"], enumerate_ns=enumerate_ns, times_ns=t))
        if candidates:
            floors = list(map(min, zip(*(c["distances"] for c in candidates), strict=True)))
            cost["joint_minimizers"] = sum(c["distances"] == floors for c in candidates)
        decisions.append(
            dict(
                id=r["id"],
                pool=pool["pool"],
                cost=cost,
                methods=methods,
                in_directed_candidates=any(c["pair"] == r["gold"] for c in candidates),
            )
        )
    write_archive(OUT / (prefix + "decisions.jsonl.gz"), decisions)
    (OUT / (prefix + "timing.json")).write_text(
        json.dumps(
            dict(
                preencoded_strings=len(strings),
                unique_phrase_property_distances=distance.cache_info().currsize,
                queries=timings,
            ),
            indent=2,
        )
        + "\n"
    )
    print(len(decisions), dict(strings=len(strings), similarities=distance.cache_info().currsize))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--uncapped", action="store_true")
    main(cli.parse_args().uncapped)
