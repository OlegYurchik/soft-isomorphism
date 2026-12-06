"""Compare five join strategies on a shared graph index with metered reads."""

import json
import pickle
import time
from collections import Counter
from functools import lru_cache

from document_join_inputs import OUT, PREVIOUS
from document_subgraph_inputs import write_archive
from document_subgraph_score import archive
from document_subgraph_search import CAP, MIN_SCORE, POOL, pool_from_spokes, update_winner
from factkg_e4_experiment import OnnxRelationEncoder, relation_text
from factkg_h11_type_sample import KG

ARMS = ("legacy_pool", "pool32", "materialized", "first", "rare")
LIMITS = (128, 512, 2048)


class LimitReached(Exception):
    pass


class Index:
    """Shared read-only postings. Charge construction separately from per-query access."""

    def __init__(self, graph):
        self.graph = graph
        self.postings = {}
        self.headers = {}
        self.stats = Counter()

    def header(self, node, incoming):
        key = (node, incoming)
        if key not in self.headers:
            start = time.perf_counter()
            self.headers[key] = tuple(
                sorted(
                    (p, len(values))
                    for p, values in self.graph.get(node, {}).items()
                    if p.startswith("~") == incoming and values
                )
            )
            self.stats["headers_built"] += 1
            self.stats["header_source_items"] += len(self.graph.get(node, {}))
            self.stats["prepare_seconds"] += time.perf_counter() - start
        return self.headers[key]

    def posting(self, node, prop):
        key = (node, prop)
        if key not in self.postings:
            start = time.perf_counter()
            values = self.graph[node][prop]
            members = values if isinstance(values, (set, frozenset)) else frozenset(values)
            self.postings[key] = (tuple(sorted(members)), members)
            self.stats["postings_built"] += 1
            self.stats["posting_source_entries"] += len(values)
            self.stats["prepare_seconds"] += time.perf_counter() - start
        return self.postings[key]


class Query:
    def __init__(self, index, mode, score, limit):
        self.index = index
        self.mode = mode
        self.score = score
        self.remaining = limit
        self.cost = Counter()
        self.headers = {}
        self.plans = {}
        self.probes = {}
        self.prefix = {}
        self.exhausted = set()
        self.witnesses = {}

    def spend(self, kind):
        if self.remaining == 0:
            raise LimitReached
        self.remaining -= 1
        self.cost[kind] += 1

    def header(self, node, incoming):
        side = (node, incoming)
        if side not in self.headers:
            self.spend("header")
            header = self.index.header(*side)
            for _ in header:
                self.spend("header")
            self.headers[side] = header
        return self.headers[side]

    def plan(self, node, incoming, role):
        key = (node, incoming, role)
        if key not in self.plans:
            header = self.header(node, incoming)
            choices = []
            for prop, n in header:
                bare = prop.lstrip("~")
                if self.mode == "literal":
                    if relation_text(role) != relation_text(bare):
                        continue
                    weight = 1_000_000
                else:
                    weight = self.score(role, bare)
                    if self.mode == "soft" and weight < MIN_SCORE:
                        continue
                choices.append((-weight, n, prop))
            self.plans[key] = tuple(sorted(choices))
        return self.plans[key]

    def values(self, node, prop):
        key = (node, prop)
        ordered, _ = self.index.posting(node, prop)
        for i, value in enumerate(ordered, 1):
            if i > self.prefix.get(key, 0):
                self.spend("entry")
                self.prefix[key] = i
                self.probes[node, prop, value] = True
            yield value
        self.exhausted.add(key)

    def scan(self, node, incoming, role, occupied, short=False):
        seen = set()
        for _, n, p in self.plan(node, incoming, role):
            if short and n > CAP:
                continue
            for value in self.values(node, p):
                if value in seen or value in occupied or value.startswith('"'):
                    continue
                seen.add(value)
                yield value
                if short and len(seen) >= POOL:
                    return

    def match(self, node, incoming, role, target):
        h, t = (target, node) if incoming else (node, target)
        edge = (node, incoming, role, target)
        if edge not in self.witnesses:
            witness = None
            for neg, _, p in self.plan(node, incoming, role):
                key = (node, p, target)
                if key not in self.probes:
                    if (node, p) in self.exhausted:
                        continue
                    self.spend("probe")
                    _, members = self.index.posting(node, p)
                    self.probes[key] = target in members
                if self.probes[key]:
                    witness = (
                        1_000_000 if self.mode == "direction" else -neg,
                        (h, p.lstrip("~"), t),
                    )
                    break
            self.witnesses[edge] = witness
        return self.witnesses[edge]


def select_spokes(query, anchors, edges):
    choices = [[], []]
    for i, (h, r, t) in enumerate(edges):
        if min(h, t) < 2 <= max(h, t):
            slot = min(h, t)
            fixed = anchors[max(h, t) - 2]
            side = (fixed, h == slot, r)
            size = sum(n for _, n, _ in query.plan(*side))
            if size:
                choices[slot].append((size, i, side))
    alternatives = [(a, b) for a in choices[0] for b in choices[1] if a[2][0] != b[2][0]]
    return min(
        alternatives,
        key=lambda pair: (pair[0][0] + pair[1][0], pair[0][1], pair[1][1]),
        default=None,
    )


def candidates(query, anchors, edges, arm):
    spokes = select_spokes(query, anchors, edges)
    if not spokes:
        return
    h, role, _ = next(e for e in edges if max(e[0], e[2]) < 2)
    start = 0 if arm == "first" or spokes[0][0] <= spokes[1][0] else 1
    occupied = set(anchors)

    def pack(x, y):
        return (y, x) if start else (x, y)

    if arm == "legacy_pool":
        pools = [
            pool_from_spokes(
                anchors, edges, slot, query.score, Counter(), query.header, query.values
            )[2]
            for slot in (0, 1)
        ]
        for x in pools[0]:
            if not query.match(*spokes[0][2], x):
                continue
            for y in pools[1]:
                if x != y and query.match(*spokes[1][2], y) and query.match(x, h != 0, role, y):
                    yield x, y
        return
    if arm in ("pool32", "materialized"):
        lists = [list(query.scan(*side, occupied, short=arm == "pool32")) for _, _, side in spokes]
        if not all(lists):
            return
        start = int(len(lists[1]) < len(lists[0]))
        targets = set(lists[1 - start])
        for x in lists[start]:
            if arm == "pool32":
                for y in lists[1 - start]:
                    if x != y and query.match(x, start != h, role, y):
                        yield pack(x, y)
            else:
                for y in query.scan(x, start != h, role, occupied):
                    if x != y and y in targets:
                        yield pack(x, y)
        return
    for x in query.scan(*spokes[start][2], occupied):
        for y in query.scan(x, start != h, role, occupied):
            if x != y and query.match(*spokes[1 - start][2], y):
                yield pack(x, y)


def verify(query, pair, anchors, edges):
    nodes = (*pair, *anchors)
    witnesses = []
    for h, role, t in edges:
        if h < 2 <= t:
            match = query.match(nodes[t], True, role, nodes[h])
        else:
            match = query.match(nodes[h], False, role, nodes[t])
        if match is None:
            return None
        witnesses.append(match)
    return sum(s for s, _ in witnesses), [f for _, f in witnesses]


def search(index, anchors, edges, score, mode, arm, limit):
    query = Query(index, mode, score, limit)
    seen = set()
    full = 0
    best = (None, None)
    evidence = []
    stopped = False
    try:
        for pair in candidates(query, anchors, edges, arm):
            if pair in seen:
                continue
            seen.add(pair)
            proof = verify(query, pair, anchors, edges)
            if proof:
                full += 1
                rank, facts = proof
                best = update_winner(best, rank, pair)
                if best[1] == pair:
                    evidence = facts
    except LimitReached:
        stopped = True
    return dict(
        pair=best[1],
        evidence=evidence if best[1] else [],
        full_candidates=full,
        candidates=len(seen),
        stopped=stopped,
        cost=dict(query.cost),
    ), seen


def documents():
    records = list(archive(PREVIOUS, "documents").values())
    records.extend(archive(PREVIOUS / "webnlg", "documents").values())
    records.extend(archive(OUT, "documents").values())
    return records


def main():
    docs = documents()
    tic = time.perf_counter()
    with KG.open("rb") as f:
        graph = pickle.load(f)
    costs = {"snapshot_seconds": time.perf_counter() - tic}
    index = Index(graph)
    tic = time.perf_counter()
    encoder = OnnxRelationEncoder()
    labels = {r for d in docs for _, r, _ in d["edges"]}
    properties = set()
    for values in graph.values():
        properties.update(values)
    encoder.encode_many(labels | {p for p in properties if not p.startswith("~")})
    costs.update(encoder_seconds=time.perf_counter() - tic, model_sha256=encoder.model_sha256)

    @lru_cache(maxsize=400000)
    def score(a, b):
        return round(1_000_000 * encoder.similarity(a, b))

    output = []
    for doc in docs:
        modes = ("soft", "direction") if isinstance(doc["article"], int) else ("soft", "literal")
        for mode in modes:
            for limit in LIMITS:
                for arm in ARMS:
                    tic = time.perf_counter()
                    prep = index.stats["prepare_seconds"]
                    run, seen = search(index, doc["anchors"], doc["edges"], score, mode, arm, limit)
                    seconds = time.perf_counter() - tic - (index.stats["prepare_seconds"] - prep)
                    for h, p, t in run["evidence"]:
                        if t not in graph.get(h, {}).get(p, ()):
                            raise ValueError(f"Witness absent from graph: {(h, p, t)}")
                    output.append(
                        dict(
                            article=doc["article"],
                            split=doc["split"],
                            mode=mode,
                            arm=arm,
                            limit=limit,
                            found=tuple(doc["gold"]) in seen,
                            seconds=seconds,
                            **run,
                        )
                    )
    write_archive(OUT / "runs.jsonl.gz", output)
    costs.update(index=dict(index.stats), documents=len(docs), decisions=len(output))
    (OUT / "cost.json").write_text(json.dumps(costs, indent=2) + "\n")
    print(costs, flush=True)


if __name__ == "__main__":
    main()
