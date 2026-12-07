"""Audit updates under two kinds of common initial evidence on previously unseen articles."""

import json
import pickle
import time
from collections import Counter
from itertools import product

from factkg_h11_type_sample import KG
from opiec_missing_evaluate import summarize
from opiec_missing_inputs import OUT, WORK, digest
from opiec_missing_search import (
    LOCATION,
    STATUS,
    build_index,
    complete,
    init_candidates,
    normalized_value,
)

from soft_isomorphism.matching import label_distance

MODES = (
    "filter",
    "ordinary0",
    "fixed_type_location",
    "fixed_location_type",
    "skip_known",
    "residual",
)


def best_pair(sh, st, names):
    scores = {
        (x, y): round(label_distance(sh, x) + label_distance(st, y), 12)
        for x, y in product(names[sh], names[st])
        if x != y
    }
    if not scores:
        return None
    best = min(scores.values())
    top = [pair for pair, value in scores.items() if value == best]
    return top[0] if len(top) == 1 else None


def given_fact(pair, kind, first, indexes, cost):
    if not pair:
        return None
    h, t = pair
    buckets = indexes[h][0]
    for p in STATUS if first == "status" else LOCATION:
        cost["property_probes"] += 1
        for fact in buckets.get(p, ()):
            cost["values_read"] += 1
            if normalized_value(fact[2]) == kind if first == "status" else fact[2] == t:
                return fact
    return None


def main():
    rows = list(map(json.loads, (WORK / "mixed.jsonl").read_text().splitlines()))
    first_run = list(map(json.loads, (OUT / "fresh.jsonl").read_text().splitlines()))
    if {r[1] for r in rows} & {r["article"] for r in first_run} or (
        {tuple(sorted(r[3:5])) for r in rows} & {tuple(sorted(r["gold"])) for r in first_run}
    ):
        raise ValueError("Mixed cohort overlaps with the first study")
    start = time.perf_counter()
    with KG.open("rb") as f:
        graph = pickle.load(f)
    names = init_candidates(graph, rows)
    pairs = {uid: best_pair(sh, st, names) for uid, _, _, _, _, sh, st, _, _ in rows}
    idx, entries = build_index(graph, {p[0] for p in pairs.values() if p})
    prep = time.perf_counter() - start
    results = []
    seed_cost = Counter()
    for uid, aid, kind, h, t, sh, st, role, sentence in rows:
        first = "status" if int(digest(uid), 16) % 2 else "location"
        pair = pairs[uid]
        seed = given_fact(pair, kind, first, idx, seed_cost)
        trial = dict(kind=kind, arms={})
        for mode in MODES:
            facts, cost = complete(
                seed, *(pair or (None, None)), kind, idx[pair[0]] if pair else None, mode
            )
            if any(o not in graph[s].get(p, ()) for s, p, o in facts):
                raise ValueError("Nonphysical triple")
            trial["arms"][mode] = dict(evidence=facts, cost=cost)
        if trial["arms"]["residual"] != trial["arms"]["skip_known"]:
            raise ValueError("Two-condition residual differs from skipping the used property class")
        results.append(
            dict(
                id=uid,
                article=aid,
                role=role,
                surfaces=[sh, st],
                sentence=sentence,
                gold=[h, t],
                bound_pair=pair,
                first=first,
                seed=seed,
                variants={"original": trial},
            )
        )
    agg = {}
    for segment in ("status", "location", "all"):
        group = [r for r in results if segment == "all" or r["first"] == segment]
        agg[segment] = dict(
            articles=len(group),
            seeded=sum(bool(r["seed"]) for r in group),
            arms=summarize(group, "original"),
        )
    agg["common_cost"] = dict(
        prep_seconds=prep, unique_names=len(names), index_entries=entries, seed=seed_cost
    )
    (OUT / "mixed.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results)
    )
    (OUT / "mixed-summary.json").write_text(json.dumps(agg, indent=2) + "\n")
    print("mixed", len(rows), agg["all"])


if __name__ == "__main__":
    main()
