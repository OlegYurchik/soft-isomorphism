"""Masked-pair retrieval over a single shared pool with traceable directed witnesses."""

import argparse
import gzip
import json
import pickle
import time
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product

from document_subgraph_inputs import OUT, write_archive
from factkg_e4_experiment import OnnxRelationEncoder, relation_text
from factkg_h11_type_sample import KG
from opiec_missing_inputs import digest

ARMS = ("single", "branches", "joint", "topology")
MIN_SCORE = 350_000
POOL = 32
CAP = 256


def better(previous, value):
    if (
        previous is None
        or value[0] > previous[0]
        or (value[0] == previous[0] and value[1] < previous[1])
    ):
        return value
    return previous


def spokes(graph, anchors, edges, slot, score, counts):
    def headers(node, incoming):
        return (
            (p, len(v)) for p, v in graph.get(node, {}).items() if p.startswith("~") == incoming
        )

    return pool_from_spokes(anchors, edges, slot, score, counts, headers, lambda n, p: graph[n][p])


def pool_from_spokes(anchors, edges, slot, score, counts, headers, read):
    tables = {}
    exact_tables = {}
    occupied = set(anchors)
    for i, (h, r, t) in enumerate(edges):
        if not ((h == slot and t >= 2) or (t == slot and h >= 2)):
            continue
        incoming = h == slot
        fixed = anchors[(t if incoming else h) - 2]
        table = {}
        literal = {}
        for prop, size in headers(fixed, incoming):
            if size > CAP:
                counts["skipped_large_lists"] += 1
                continue
            p = prop.lstrip("~")
            weight = score(r, p)
            counts["candidate_entries"] += size
            for x in read(fixed, prop):
                if x.startswith('"') or x in occupied:
                    continue
                fact = (x, p, fixed) if incoming else (fixed, p, x)
                if relation_text(r) == relation_text(p):
                    literal[x] = better(literal.get(x), (1_000_000, fact))
                table[x] = better(table.get(x), (weight, fact))
        tables[i] = table
        exact_tables[i] = literal
    candidates = set().union(*(set(table) for table in tables.values()))
    ranked = []
    for x in candidates:
        values = [
            table[x][0] for table in tables.values() if x in table and table[x][0] >= MIN_SCORE
        ]
        ranked.append((-len(values), -sum(values), digest(x), x))
    return tables, exact_tables, [r[-1] for r in sorted(ranked)[:POOL]]


def pair_facts(graph, wanted, counts):
    out = defaultdict(list)
    for h, targets in wanted.items():
        for p, values in graph.get(h, {}).items():
            if p.startswith("~"):
                continue
            counts["index_lists"] += 1
            if isinstance(values, (set, frozenset)):
                counts["index_entry_bound"] += min(len(targets), len(values))
            else:
                counts["index_entry_bound"] += len(values)
            for t in targets.intersection(values):
                out[h, t].append((h, p, t))
    return out


def accepted(fact, score):
    return fact if fact is not None and fact[0] >= score else None


def best_physical(facts, role, score):
    result = None
    for fact in facts:
        result = better(result, (score(role, fact[1]), fact))
    return result


def update_winner(state, rank, pair):
    if state[0] is None or rank > state[0]:
        return rank, pair
    if rank == state[0]:
        return rank, None
    return state


def search(graph, anchors, edges, score, include_exact=False):
    arms = ARMS + ("literal",) if include_exact else ARMS
    literal_tables = {}
    counts = Counter()
    tables = {}
    pools = []
    single = set()
    for slot in (0, 1):
        lookup, exact_lookup, pool = spokes(graph, anchors, edges, slot, score, counts)
        tables.update(lookup)
        literal_tables.update(exact_lookup)
        pools.append(pool)
        if lookup:

            def selectivity(i):
                n = sum(accepted(lookup[i].get(x), MIN_SCORE) is not None for x in pool)
                return (n == 0, n, i)

            single.add(min(lookup, key=selectivity))
    middle = [i for i, (h, _, t) in enumerate(edges) if max(h, t) < 2]
    fixed = [i for i, (h, _, t) in enumerate(edges) if min(h, t) >= 2]
    wanted = defaultdict(set)
    for i in middle:
        h, _, t = edges[i]
        for x in pools[h]:
            wanted[x].update(pools[t])
    for i in fixed:
        h, _, t = edges[i]
        wanted[anchors[h - 2]].add(anchors[t - 2])
    physical = pair_facts(graph, wanted, counts)
    by_pair = {}
    literal_pairs = {}
    for i in middle:
        h, r, t = edges[i]
        for x in pools[h]:
            for y in pools[t]:
                facts = physical.get((x, y), ())
                if facts:
                    by_pair[i, x, y] = best_physical(facts, r, score)
                    if include_exact:
                        matches = [f for f in facts if relation_text(r) == relation_text(f[1])]
                        if matches:
                            literal_pairs[i, x, y] = (1_000_000, min(matches))
    anchor_facts = {}
    for i in fixed:
        h, r, t = edges[i]
        anchor_facts[i] = best_physical(
            physical.get((anchors[h - 2], anchors[t - 2]), ()), r, score
        )

    def supports(pair, arm, complete=False):
        result = {}
        for i, table in (literal_tables if arm == "literal" and not complete else tables).items():
            if arm == "single" and i not in single and not complete:
                continue
            h, _, t = edges[i]
            value = accepted(table.get(pair[min(h, t)]), MIN_SCORE)
            if value:
                result[i] = value
        if arm in ("joint", "topology", "literal") or complete:
            for i in middle:
                h, _, t = edges[i]
                value = (literal_pairs if arm == "literal" and not complete else by_pair).get(
                    (i, pair[h], pair[t])
                )
                if arm == "topology" and not complete and value:
                    result[i] = (1_000_000, value[1])
                elif accepted(value, MIN_SCORE):
                    result[i] = value
        if complete:
            result.update({i: v for i, v in anchor_facts.items() if accepted(v, MIN_SCORE)})
        return result

    winners = {arm: (None, None) for arm in arms}
    for x, y in product(*pools):
        if x == y:
            continue
        pair = (x, y)
        counts["pair_assignments"] += 1
        for arm in arms:
            values = supports(pair, arm)
            touched = {v for i in values for v in (edges[i][0], edges[i][2]) if v < 2}
            if len(touched) != 2:
                continue
            rank = (len(values), sum(v[0] for v in values.values()))
            winners[arm] = update_winner(winners[arm], rank, pair)
    runs = {}
    for arm, (rank, pair) in winners.items():
        evidence = supports(pair, arm, complete=True) if pair else {}
        runs[arm] = dict(
            pair=pair,
            rank=rank,
            evidence={i: v[1] for i, v in sorted(evidence.items())},
            decision_evidence={i: v[1] for i, v in sorted(supports(pair, arm).items())}
            if pair
            else {},
        )
    return runs, pools, counts


def audit_gold(graph, ids, edges, score):
    direction = meaning = adjacent = literal = 0
    wanted = defaultdict(set)
    for h, _, t in edges:
        wanted[ids[h]].add(ids[t])
        wanted[ids[t]].add(ids[h])
    physical = pair_facts(graph, wanted, Counter())
    reachable = [set(), set()]
    for h, r, t in edges:
        facts = physical.get((ids[h], ids[t]), ())
        literal += any(relation_text(f[1]) == relation_text(r) for f in facts)
        if min(h, t) < 2 and max(h, t) >= 2:
            slot = min(h, t)
            fixed = ids[max(h, t)]
            if facts or physical.get((ids[t], ids[h])):
                reachable[slot].add("any_orientation")
            for _, p, _ in facts:
                key = ("~" + p) if h == slot else p
                values = graph.get(fixed, {}).get(key, ())
                if ids[slot] in values:
                    reachable[slot].add("oriented_anchor")
                    if len(values) <= CAP:
                        reachable[slot].add("after_list_cap")
        direction += bool(facts)
        adjacent += bool(facts or physical.get((ids[t], ids[h]), ()))
        meaning += bool(accepted(best_physical(facts, r, score), MIN_SCORE))
    return dict(
        adjacent=adjacent, directed=direction, above_threshold=meaning, literal=literal
    ), sorted(reachable[0] & reachable[1])


def main(annotated):
    folder = OUT / "webnlg" if annotated else OUT
    with gzip.open(folder / "documents.jsonl.gz", "rt") as source:
        docs = list(map(json.loads, source))
    tic = time.perf_counter()
    with KG.open("rb") as source:
        graph = pickle.load(source)
    cost = {"snapshot_seconds": time.perf_counter() - tic}
    tic = time.perf_counter()
    enc = OnnxRelationEncoder()
    vocab = {r for d in docs for _, r, _ in d["edges"]}
    # Pre-encoding the property vocabulary is independent of test answers.
    properties = set()
    for v in graph.values():
        properties.update(v)
    vocab.update(p for p in properties if not p.startswith("~"))
    enc.encode_many(vocab)
    cost.update(
        encoding_seconds=time.perf_counter() - tic,
        encoding_labels=len(enc.cache),
        model_sha256=enc.model_sha256,
    )

    @lru_cache(maxsize=400000)
    def score(a, b):
        return round(1_000_000 * enc.similarity(a, b))

    results = []
    for doc in docs:
        tic = time.perf_counter()
        runs, pools, counts = search(
            graph, doc["anchors"], doc["edges"], score, include_exact=annotated
        )
        elapsed = time.perf_counter() - tic
        # Diagnostics use the hidden IDs only after every arm has returned its decision.
        gold = doc["gold"]
        oracle, reachable = audit_gold(graph, gold + doc["anchors"], doc["edges"], score)
        for run in runs.values():
            for h, p, t in (*run["evidence"].values(), *run["decision_evidence"].values()):
                if t not in graph.get(h, {}).get(p, ()):
                    raise ValueError(f"Witness absent from source graph: {(h, p, t)}")
        results.append(
            dict(
                article=doc["article"],
                split=doc["split"],
                arms=runs,
                pools=[list(pool) for pool in pools],
                pool_sizes=list(map(len, pools)),
                gold_in_pool=[x in pool for x, pool in zip(gold, pools, strict=True)],
                oracle=oracle,
                reachable=reachable,
                cost=dict(counts),
                seconds=elapsed,
            )
        )
    write_archive(folder / "predictions.jsonl.gz", results)
    cost.update(articles=len(results), search_seconds=sum(r["seconds"] for r in results))
    (folder / "cost.json").write_text(json.dumps(cost, indent=2) + "\n")
    print(cost, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--webnlg", action="store_true")
    main(cli.parse_args().webnlg)
