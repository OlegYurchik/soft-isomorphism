"""Score frozen judgments, preserve abstentions and isolate the effect of property inclusion."""

import gzip
import json
from collections import Counter
from itertools import combinations
from math import comb

from opiec_transfer_inputs import OUT, dictionary
from opiec_transfer_run import ARMS, key


def judge(row, arm, reviews):
    answer = row["runs"]["names"][arm]
    return reviews[key(row["id"], answer["fact"])] if answer else "abstain"


def statistics(rows, reviews, arms=ARMS):
    result = {}
    for arm in arms:
        counts = Counter(judge(row, arm, reviews) for row in rows)
        result[arm] = {
            label: counts[label] for label in ("sufficient", "insufficient", "uncertain", "abstain")
        }
        result[arm]["given_entity_ids"] = sum(bool(r["runs"]["links"][arm]) for r in rows)
    return result


def meets(candidate, control):
    return (
        candidate["sufficient"] > control["sufficient"]
        and candidate["insufficient"] <= control["insufficient"]
        and candidate["uncertain"] <= control["uncertain"]
    )


def paired(rows, reviews, arm, reference):
    gain = loss = 0
    for row in rows:
        scores = [judge(row, a, reviews) == "sufficient" for a in (arm, reference)]
        gain += scores == [True, False]
        loss += scores == [False, True]
    n = gain + loss
    probability = min(1.0, 2 * sum(comb(n, k) for k in range(min(gain, loss) + 1)) / 2**n)
    return {"gains": gain, "losses": loss, "two_sided_exact_p": probability}


def main():
    goals, _ = dictionary()
    with gzip.open(OUT / "predictions.jsonl.gz", "rt") as source:
        rows = list(map(json.loads, source))
    judgments = [json.loads(line) for line in (OUT / "reviews.jsonl").read_text().splitlines()]
    reviews = {r["review_id"]: r["label"] for r in judgments}
    needed = {key(r["id"], a["fact"]) for r in rows for a in r["runs"]["names"].values() if a}
    if set(reviews) != needed or len(reviews) != len(judgments):
        raise ValueError("Frozen review IDs and actual candidates differ")
    families = sorted({family for family, _, _ in goals.values()})
    splits = {s: [r for r in rows if r["split"] == s] for s in ("A", "B")}
    article_sets = [{r["article"] for r in group} for group in splits.values()]
    pair_sets = [{tuple(sorted(r["gold"])) for r in group} for group in splits.values()]
    if any(a & b for sets in (article_sets, pair_sets) for a, b in combinations(sets, 2)):
        raise ValueError("Test splits overlap")
    if len({r["article"] for r in rows}) != len(rows):
        raise ValueError("Expected one target per article")
    result = {}
    for s, group in splits.items():
        stats = {}
        for f in families:
            items = [r for r in group if goals[r["goal"]][0] == f]
            stats[f] = {"n": len(items), **statistics(items, reviews)}
        result[s] = {
            "n": len(group),
            "resolved_names": sum(bool(r["bound"]) for r in group),
            "exact_link_pairs": sum(r["bound"] == r["gold"] for r in group),
            "all": statistics(group, reviews),
            "families": stats,
            "paired_directed": {
                a: paired(group, reviews, "directed", a) for a in ("direct", "equivalent")
            },
        }
    for reference in ("direct", "equivalent"):
        result["families_meeting_criterion_vs_" + reference] = [
            f
            for f in families
            if all(
                meets(result[s]["families"][f]["directed"], result[s]["families"][f][reference])
                for s in splits
            )
        ]
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
