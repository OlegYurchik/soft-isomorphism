"""Compare ways to complete a physical location fact with an explicit settlement status."""

import hashlib
import json
import pickle
import sqlite3
import time
from collections import Counter
from itertools import product

from factkg_e1_pilot import direct_id_variants, link_candidates, norm
from factkg_h11_type_sample import KG
from opiec_missing_inputs import KINDS, OUT, WORK
from opiec_singleton_names import INDEX

from soft_isomorphism.matching import label_distance

LOCATION = ("country", "isPartOf", "subdivisionName", "location")
STATUS = ("type", "settlementType")
BUDGET = 4
MODES = ("seed", "filter", "ordinary0", "ordinary1", "ordinary2", "type_first", "residual")


def normalized_value(x):
    return norm(x.strip('"'))


def init_candidates(graph, samples):
    names = {s for row in samples for s in row[5:7]}
    with sqlite3.connect(INDEX, uri=True) as db:
        return {
            s: list(
                dict.fromkeys(
                    x
                    for x in direct_id_variants(s, graph)
                    + link_candidates(db, s, entities_only=True)
                    if x in graph and not x.startswith('"')
                )
            )[:5]
            for s in sorted(names)
        }


def location_seed(surfaces, lists, memberships):
    options = []
    cost = Counter()
    for x, y in product(*lists):
        if x == y:
            continue
        cost["assignments"] += 1
        for p in LOCATION:
            cost["membership_checks"] += 1
            if y in memberships[x][p]:
                distance = round(
                    sum(
                        label_distance(label, name)
                        for label, name in zip(surfaces, (x, y), strict=True)
                    ),
                    12,
                )
                options.append((distance, (x, p, y)))
                break
    if not options:
        return None, cost
    best = min(value for value, _ in options)
    winners = [fact for value, fact in options if value == best]
    return (winners[0] if len(winners) == 1 else None), cost


def build_index(graph, heads):
    indexes = {}
    count = 0
    for h in sorted(heads):
        buckets = {
            p: [(h, p, v) for v in sorted(set(values))]
            for p, values in graph[h].items()
            if not p.startswith("~")
        }
        facts = [fact for group in buckets.values() for fact in group]
        count += len(facts)

        def ordered(salt):
            def key(triple):
                return hashlib.sha256(
                    json.dumps([salt, *triple], ensure_ascii=False).encode()
                ).digest()

            return sorted(facts, key=key)

        indexes[h] = buckets, [ordered(i) for i in range(3)]
    return indexes, count


def condition(fact, h, place, kind):
    s, p, v = fact
    if s == h and p in STATUS and normalized_value(v) == kind:
        return "status"
    if s == h and p in LOCATION and v == place:
        return "location"
    return None


def complete(seed, h, place, kind, index, mode):
    cost = Counter()
    if not seed:
        return [], cost
    if mode == "seed":
        return [seed], cost
    satisfied = condition(seed, h, place, kind)
    if mode == "filter" or not satisfied:
        return [], cost
    missing = "status" if satisfied == "location" else "location"
    buckets, sequences = index
    if mode.startswith("ordinary"):
        cost["adjacency_lists"] += 1
        lists = [sequences[int(mode[-1])]]
    else:
        if mode == "skip_known":
            used = STATUS if seed[1] in STATUS else LOCATION
            paths = tuple(p for p in STATUS + LOCATION if p not in used)
        else:
            paths = {
                "type_first": STATUS,
                "fixed_type_location": STATUS + LOCATION,
                "fixed_location_type": LOCATION + STATUS,
                "residual": STATUS if missing == "status" else LOCATION,
            }[mode]
        lists = (buckets.get(p, ()) for p in paths)
    for group in lists:
        if not mode.startswith("ordinary"):
            cost["property_probes"] += 1
        for fact in group:
            cost["values_read"] += 1
            if condition(fact, h, place, kind) == missing:
                return [seed, fact], cost
            if cost["values_read"] >= BUDGET:
                return [], cost
    return [], cost


def main():
    samples = [json.loads(line) for line in (WORK / "fresh.jsonl").read_text().splitlines()]
    meta = {}
    start = time.perf_counter()
    with KG.open("rb") as f:
        graph = pickle.load(f)
    meta["snapshot_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    names = init_candidates(graph, samples)
    meta["name_lookup_seconds"] = time.perf_counter() - start
    meta["unique_surfaces"] = len(names)
    start = time.perf_counter()
    candidates = {h for row in samples for h in names[row[5]]}
    memberships = {h: {p: set(graph[h].get(p, ())) for p in LOCATION} for h in candidates}
    meta["membership_index_entries"] = sum(
        len(v) for ps in memberships.values() for v in ps.values()
    )
    meta["membership_index_seconds"] = time.perf_counter() - start
    seeds = {}
    costs = Counter()
    for uid, _, _, _, _, sh, st, _, _ in samples:
        seeds[uid], cost = location_seed((sh, st), (names[sh], names[st]), memberships)
        costs.update(cost)
    meta["seed_queries"] = costs
    start = time.perf_counter()
    indexes, count = build_index(graph, {s[0] for s in seeds.values() if s})
    meta["indexed_subjects"] = len(indexes)
    meta["index_outgoing_facts"] = count
    meta["index_seconds_including_three_orderings"] = time.perf_counter() - start
    results = []
    for uid, aid, original, h_gold, t_gold, sh, st, role, sentence in samples:
        seed = seeds[uid]
        entry = dict(
            id=uid,
            article=aid,
            split=aid % 251,
            surfaces=[sh, st],
            role=role,
            sentence=sentence,
            gold=[h_gold, t_gold],
            seed=seed,
            variants={},
        )
        for name, kind in (
            ("original", original),
            ("changed_status", KINDS[(KINDS.index(original) + 1) % len(KINDS)]),
        ):
            trial = dict(kind=kind, arms={})
            for mode in MODES:
                facts, cost = complete(
                    seed,
                    seed[0] if seed else None,
                    seed[2] if seed else None,
                    kind,
                    indexes[seed[0]] if seed else None,
                    mode,
                )
                if any(t not in graph[s].get(p, ()) for s, p, t in facts):
                    raise AssertionError("Nonphysical evidence triple")
                trial["arms"][mode] = dict(evidence=facts, cost=cost)
            entry["variants"][name] = trial
        results.append(entry)
    (OUT / "fresh.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results)
    )
    (OUT / "cost.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Cohort", len(results), "seeded", sum(bool(v) for v in seeds.values()), flush=True)


if __name__ == "__main__":
    main()
