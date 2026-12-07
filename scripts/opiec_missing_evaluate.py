"""Reconcile exported proofs against the withheld article references and explicit facts."""

import json
from collections import Counter

from opiec_missing_inputs import OUT, SPLITS


def verdict(row, variant, evidence):
    if not evidence:
        return "abstain"
    person, region = row["gold"]
    membership = any(
        a == person and b == region and p in {"country", "isPartOf", "location", "subdivisionName"}
        for a, p, b in evidence
    )
    classifications = {
        v.strip('"').replace("_", " ").casefold().strip()
        for s, p, v in evidence
        if s == person and p in {"type", "settlementType"}
    }
    return "full" if membership and variant["kind"] in classifications else "unsupported"


def summarize(rows, variant_name):
    names = rows[0]["variants"][variant_name]["arms"]
    stats = {}
    for arm in names:
        totals = Counter()
        for row in rows:
            v = row["variants"][variant_name]
            payload = v["arms"][arm]
            totals[verdict(row, v, payload["evidence"])] += 1
            totals.update(payload["cost"])
            ours = v["arms"]["residual"]["evidence"]
            totals["same_evidence_as_residual"] += payload["evidence"] == ours
        stats[arm] = totals
    return stats


def main():
    rows = list(map(json.loads, (OUT / "fresh.jsonl").read_text().splitlines()))
    if len({r["article"] for r in rows}) != len(rows):
        raise ValueError("An article is used more than once")
    groups = {split: [r for r in rows if r["split"] == split] for split in SPLITS}
    if set.intersection(*({tuple(sorted(r["gold"])) for r in group} for group in groups.values())):
        raise ValueError("Pair leakage between the two fresh splits")
    results = {}
    for split, group in [*groups.items(), ("all", rows)]:
        results[split] = dict(
            articles=len(group),
            seed=sum(bool(r["seed"]) for r in group),
            seed_correct_pair=sum(
                r["seed"] is not None and r["seed"][::2] == r["gold"] for r in group
            ),
            original=summarize(group, "original"),
            changed_status=summarize(group, "changed_status"),
        )
    (OUT / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(results["all"], indent=2))


if __name__ == "__main__":
    main()
