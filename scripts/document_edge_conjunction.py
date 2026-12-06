"""Measure whether several individually ambiguous constraints can jointly identify a pair."""

import argparse
import gzip
import json
from collections import Counter, defaultdict

from document_edge_choice import BASE_LIMIT, EXTRA_LIMIT, anchor_side, base_pool, experiment
from document_edge_inputs import OUT
from document_join_search import LimitReached, Query, verify


def intersect(query, anchors, edges, clues, pool):
    steps = []
    remaining = list(pool)
    try:
        for i in clues:
            side = anchor_side(anchors, edges[i])
            slot = min(edges[i][::2])
            remaining = [p for p in remaining if query.match(*side, p[slot])]
            steps.append(len(remaining))
            if not remaining:
                break
    except LimitReached:
        return None, steps
    return remaining, steps


def run(index, score, row, mode):
    anchors, edges = row["anchors"], row["edges"]
    seed = [edges[i] for i in row["seed"]]
    base = Query(index, mode, score, BASE_LIMIT)
    pool, status = base_pool(base, anchors, seed)
    extra = Query(index, mode, score, EXTRA_LIMIT)
    result, steps = (pool if status == "complete" else None), []
    if len(pool) >= 2:
        result, steps = intersect(extra, anchors, edges, row["clues"], pool)
    pair = result[0] if result and len(result) == 1 else None
    gold = tuple(row["gold"])
    proof = []
    whole = False
    if pair:
        audit = Query(index, mode, score, 10**12)
        checked = seed + ([edges[i] for i in row["clues"]] if len(pool) >= 2 else [])
        _, proof = verify(audit, pair, anchors, checked)
        assert all(t in index.graph[h][p] for h, p, t in proof)
        whole = bool(verify(audit, pair, anchors, edges))
    return dict(
        article=row["article"],
        split=row["split"],
        mode=mode,
        base_status=status,
        before=len(pool) if status == "complete" else None,
        steps=steps,
        after=None if result is None else len(result),
        pair=pair,
        witnesses=proof,
        retains_gold=result is not None and gold in result,
        whole_document=whole,
        decision="abstain" if pair is None else "correct" if pair == gold else "wrong",
        base_cost=dict(base.cost),
        extra_cost=dict(extra.cost),
    )


def summarize():
    def read(name):
        with gzip.open(OUT / (name + ".jsonl.gz"), "rt") as f:
            return {(r["article"], r["mode"]): r for r in map(json.loads, f)}

    single, multi = read("decisions"), read("conjunction")
    assert set(single) == set(multi)
    counts, examples = defaultdict(Counter), []
    for key, r in multi.items():
        one = single[key]
        assert (r["base_status"], r["base_cost"], r["before"]) == (
            one["status"],
            one["base_cost"],
            one["before"],
        )
        assert sum(r["extra_cost"].values()) <= EXTRA_LIMIT
        if r["pair"]:
            assert r["after"] == 1
        synergy = (
            (r["before"] or 0) >= 2
            and r["decision"] == "correct"
            and not any(o["keeps_gold"] and o["count"] == 1 for o in one["oracle"])
        )
        if synergy:
            assert all(o["keeps_gold"] and o["count"] > 1 for o in one["oracle"])
            examples.append(
                dict(
                    article=r["article"],
                    mode=r["mode"],
                    before=r["before"],
                    steps=r["steps"],
                    individual=[o["count"] for o in one["oracle"]],
                )
            )
        groups = [r["split"]]
        if r["split"].startswith("opiec-"):
            groups.append("opiec-all")
        if one["new"]:
            groups.append(r["split"] + "-new")
        for group in groups:
            c = counts[group + "/" + r["mode"]]
            c["documents"] += 1
            c[r["decision"]] += 1
            c["retained_gold"] += r["retains_gold"]
            c["reads"] += sum(r["extra_cost"].values()) + sum(r["base_cost"].values())
            c["truncated_refinement"] += r["before"] is not None and r["after"] is None
            if one["oracle"] and r["after"] is not None:
                smallest = min(o["count"] for o in one["oracle"])
                c["fewer_than_every_single"] += r["after"] < smallest
                c["fewer_than_every_single_with_gold"] += (
                    r["after"] < smallest and r["retains_gold"]
                )
            c["requires_conjunction"] += synergy
            c["correct_with_whole_document"] += r["whole_document"] and r["decision"] == "correct"
            c["wrong_with_whole_document"] += r["whole_document"] and r["decision"] == "wrong"
            c["first_correct_lost"] += (
                one["methods"]["first"]["decision"] == "correct" and r["decision"] != "correct"
            )
            c["first_correct_gained"] += (
                one["methods"]["first"]["decision"] != "correct" and r["decision"] == "correct"
            )
    for c in counts.values():
        for field in (
            "correct",
            "wrong",
            "abstain",
            "fewer_than_every_single",
            "fewer_than_every_single_with_gold",
        ):
            c.setdefault(field, 0)
        c["mean_reads"] = round(c["reads"] / c["documents"], 2)
    (OUT / "conjunction-summary.json").write_text(
        json.dumps(dict(groups=counts, examples=examples), indent=2) + "\n"
    )
    for group, c in counts.items():
        print(
            group,
            [
                c[k]
                for k in (
                    "correct",
                    "wrong",
                    "retained_gold",
                    "mean_reads",
                    "requires_conjunction",
                    "first_correct_lost",
                    "first_correct_gained",
                )
            ],
        )
    print("combined only:", examples)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("run", "score"))
    if cli.parse_args().step == "run":
        experiment(run, "conjunction.jsonl.gz")
    else:
        summarize()
