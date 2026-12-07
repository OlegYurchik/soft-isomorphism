"""Paired entity recovery, feasibility ceilings and source evidence for each decision."""

import argparse
import gzip
import json
from collections import Counter
from math import comb

from document_subgraph_inputs import OUT
from document_subgraph_search import ARMS


def archive(folder, name):
    with gzip.open(folder / (name + ".jsonl.gz"), "rt") as f:
        return {r["article"]: r for r in map(json.loads, f)}


def tally(records, arms):
    result, ceiling, shapes = {arm: Counter() for arm in arms}, Counter(), Counter()
    changes = {arm: Counter() for arm in arms if arm != "joint"}
    totals = Counter()
    examples = []
    for d, r in records:
        n = len(d["edges"])
        degrees = [set() for _ in d["surfaces"]]
        for h, _, t in d["edges"]:
            degrees[h].add(t)
            degrees[t].add(h)
        shapes["both_three_or_more"] += min(len(degrees[0]), len(degrees[1])) >= 3
        if "source" in d:
            shapes["multiple_source_sentences"] += (
                len({s["id"].split("_")[2] for s in d["source"]}) >= 2
            )
        ceiling["both_hidden_in_pool"] += all(r["gold_in_pool"])
        ceiling["at_least_one_hidden_in_pool"] += any(r["gold_in_pool"])
        ceiling["nonempty_pools"] += all(r["pool_sizes"])
        for k, v in r["oracle"].items():
            ceiling["all_edges_" + k] += v == n
        for stage in r["reachable"]:
            ceiling["reachable_both_" + stage] += 1
        labels = {}
        for arm in arms:
            run = r["arms"][arm]
            pair = run["pair"]
            label = "abstain" if pair is None else "correct" if pair == d["gold"] else "wrong"
            labels[arm] = label
            result[arm][label] += 1
            if pair and len(run["evidence"]) == n:
                result[arm][label + "_and_every_edge_above_threshold"] += 1
        for arm, c in changes.items():
            c["gains"] += labels["joint"] == "correct" and labels[arm] != "correct"
            c["losses"] += labels["joint"] != "correct" and labels[arm] == "correct"
            c["different_decisions"] += r["arms"]["joint"]["pair"] != r["arms"][arm]["pair"]
        if len(set(labels.values())) > 1 and "correct" in labels.values():
            examples.append({"article": d["article"], "labels": labels})
        totals.update(r["cost"])
    for c in changes.values():
        n = c["gains"] + c["losses"]
        c["exact_p"] = min(
            1.0, 2 * sum(comb(n, k) for k in range(min(c["gains"], c["losses"]) + 1)) / 2**n
        )
    for count in result.values():
        for label in (
            "correct",
            "wrong",
            "abstain",
            "correct_and_every_edge_above_threshold",
            "wrong_and_every_edge_above_threshold",
        ):
            count.setdefault(label, 0)
    return dict(
        n=len(records),
        shapes=shapes,
        oracle=ceiling,
        arms=result,
        joint_vs=changes,
        counts=totals,
        examples=examples,
    )


def main(annotated):
    folder = OUT / "webnlg" if annotated else OUT
    arms = ARMS + ("literal",) if annotated else ARMS
    docs, runs = archive(folder, "documents"), archive(folder, "predictions")
    if docs.keys() != runs.keys():
        raise ValueError("Incomplete run")
    if len({tuple(sorted(d["gold"])) for d in docs.values()}) != len(docs):
        raise ValueError("Repeated hidden pair")
    summary = {
        s: tally([(d, runs[a]) for a, d in docs.items() if d["split"] == s], arms)
        for s in sorted({d["split"] for d in docs.values()})
    }
    if annotated:
        for s in list(summary):
            subset = []
            for a, d in docs.items():
                neighbors = [set() for _ in d["surfaces"]]
                for h, _, t in d["edges"]:
                    neighbors[h].add(t)
                    neighbors[t].add(h)
                if d["split"] == s and min(len(neighbors[0]), len(neighbors[1])) >= 3:
                    subset.append((d, runs[a]))
            summary[s + "_two_junctions"] = tally(subset, arms)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for s, record in summary.items():
        print(s, {k: v for k, v in record.items() if k not in ("examples", "counts")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--webnlg", action="store_true")
    main(cli.parse_args().webnlg)
