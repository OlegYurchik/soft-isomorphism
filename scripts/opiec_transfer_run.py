"""Run five frozen proof selectors over identical directed subject/object neighborhoods."""

import gzip
import json
import pickle
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from factkg_e1_pilot import direct_id_variants
from factkg_h11_type_sample import KG
from opiec_missing_inputs import digest
from opiec_missing_mixed import best_pair
from opiec_singleton_names import batch
from opiec_transfer_inputs import OUT, WORK, dictionary
from opiec_transfer_rules import axioms, compile_rules, schema_edges

ARMS = ("direct", "equivalent", "directed", "symmetric", "empirical")


def name_candidates(surfaces):
    labels = sorted(set(surfaces))
    records = {}
    cpu = 0
    with ProcessPoolExecutor(6) as pool:
        for group, seconds in pool.map(
            batch, [labels[i : i + 16] for i in range(0, len(labels), 16)]
        ):
            records.update(group)
            cpu += seconds
    return records, cpu


def between_pairs(graph, pairs):
    wanted = defaultdict(set)
    for x, y in pairs:
        wanted[x].add(y)
        wanted[y].add(x)
    physical = defaultdict(list)
    counters = Counter()
    for x, neighbors in wanted.items():
        for p, values in graph.get(x, {}).items():
            if p.startswith("~"):
                continue
            counters["outgoing_lists"] += 1
            counters["outgoing_entries"] += len(values)
            for y in set(values).intersection(neighbors):
                physical[x, y].append((p, (x, p, y)))
                physical[y, x].append(("~" + p, (x, p, y)))
    return {pair: sorted(edges) for pair, edges in physical.items()}, counters


def induce(training, index, rules):
    support = defaultdict(set)
    denominator = defaultdict(set)
    articles = defaultdict(set)
    for row in training:
        pair = tuple(row["gold"])
        for p, _ in index.get(pair, ()):
            support[row["goal"], p].add(pair)
            denominator[p].add(pair)
            articles[row["goal"], p].add(row["article"])
    counts = []
    for name, arms in rules.items():
        alternatives = dict(arms["direct"])
        for (goal, p), pairs in sorted(support.items()):
            if (
                goal != name
                or len(pairs) < 3
                or len(articles[goal, p]) < 3
                or len(pairs) / len(denominator[p]) < 0.8
            ):
                continue
            alternatives.setdefault(p, ((p, "cooccurs", goal),))
            counts.append(
                dict(
                    goal=goal,
                    property=p,
                    pairs=len(pairs),
                    observed=len(denominator[p]),
                    articles=len(articles[goal, p]),
                )
            )
        arms["empirical"] = alternatives
    return counts


def select(edges, rules, direct):
    choices = [(p not in direct, len(rules[p]), fact, p) for p, fact in edges if p in rules]
    if not choices:
        return None
    _, _, fact, p = min(choices)
    return dict(fact=fact, property=p, path=rules[p])


def key(uid, fact):
    return digest(json.dumps([uid, *fact], ensure_ascii=False))


def bind_and_index(fresh, training, cost):
    start = time.perf_counter()
    names, cpu = name_candidates(s for row in fresh for s in row["surfaces"])
    cost.update(
        fts_seconds=time.perf_counter() - start, fts_worker_cpu_seconds=cpu, surfaces=len(names)
    )
    start = time.perf_counter()
    with KG.open("rb") as f:
        graph = pickle.load(f)
    cost["snapshot_seconds"] = time.perf_counter() - start
    for s, hits in names.items():
        names[s] = list(
            dict.fromkeys(
                x
                for x in direct_id_variants(s, graph) + hits
                if x in graph and not x.startswith('"')
            )
        )[:5]
    start = time.perf_counter()
    bindings = {r["id"]: best_pair(*r["surfaces"], names) for r in fresh}
    cost["binding_seconds"] = time.perf_counter() - start
    pairs = {tuple(r["gold"]) for r in training + fresh}
    pairs.update(pair for pair in bindings.values() if pair)
    start = time.perf_counter()
    index, counts = between_pairs(graph, pairs)
    cost["shared_index"] = {
        **counts,
        "ordered_pairs_requested": len(pairs),
        "seconds": time.perf_counter() - start,
    }
    return bindings, index


def write_predictions(out, groups, splits, arms, bindings, index, rules, cost):
    packet = {}
    all_rows = []
    for split in splits:
        for row in groups[split]:
            uid = row["id"]
            record = {**row, "split": split, "bound": bindings[uid], "runs": {}}
            for setting, pair in (("names", bindings[uid]), ("links", tuple(row["gold"]))):
                edges = index.get(pair, ())
                selections = {}
                for arm in arms:
                    tic = time.perf_counter()
                    opts = rules[row["goal"]]
                    answer = select(edges, opts[arm], opts["direct"])
                    elapsed = time.perf_counter() - tic
                    timing = cost.setdefault(f"{setting}_{arm}", Counter())
                    timing["seconds"] += elapsed
                    timing["property_tests"] += len(edges)
                    selections[arm] = answer
                    if setting == "names" and answer:
                        rid = key(uid, answer["fact"])
                        packet[rid] = dict(
                            review_id=rid,
                            role=row["role"],
                            mentions=row["surfaces"],
                            sentence=row["sentence"],
                            gold=row["gold"],
                            bound=pair,
                            fact=answer["fact"],
                        )
                record["runs"][setting] = selections
            all_rows.append(record)
    with gzip.GzipFile(filename=str(out / "predictions.jsonl.gz"), mode="wb", mtime=0) as f:
        for row in all_rows:
            f.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
    (out / "cost.json").write_text(json.dumps(cost, indent=2) + "\n")
    (out / "review-input.jsonl").write_text(
        "".join(json.dumps(packet[k], ensure_ascii=False) + "\n" for k in sorted(packet))
    )
    print("Items for method-blind assessment:", len(packet), flush=True)


def main():
    goals, _ = dictionary()
    groups = {
        split: [json.loads(line) for line in (WORK / (split + ".jsonl")).read_text().splitlines()]
        for split in ("train", "A", "B")
    }
    fresh = groups["A"] + groups["B"]
    start = time.perf_counter()
    rules = compile_rules(goals, schema_edges(axioms(WORK)))
    cost = {"schema_compile_seconds": time.perf_counter() - start}
    bindings, index = bind_and_index(fresh, groups["train"], cost)
    learned = induce(groups["train"], index, rules)
    (OUT / "empirical.json").write_text(json.dumps(learned, indent=2) + "\n")
    write_predictions(OUT, groups, ("A", "B"), ARMS, bindings, index, rules, cost)


if __name__ == "__main__":
    main()
