"""Score directed full matches separately from the discovery of a masked pair."""

import gzip
import json
from collections import Counter, defaultdict
from math import comb

from document_join_search import ARMS, LIMITS, OUT, documents


def paired(rows, baseline, metric):
    up = down = 0
    for new, old in rows:
        up += new[metric] and not old[metric]
        down += old[metric] and not new[metric]
    n = up + down
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(up, down) + 1)) / 2**n)
    return dict(control=baseline, gains=up, losses=down, exact_p=p)


def main():
    docs = {d["article"]: d for d in documents()}
    grouped = defaultdict(dict)
    seen = set()
    with gzip.open(OUT / "runs.jsonl.gz", "rt") as source:
        for r in map(json.loads, source):
            article, limit, mode, arm = (r[k] for k in ("article", "limit", "mode", "arm"))
            d = docs[article]
            uid = (article, limit, mode, arm)
            if uid in seen:
                raise ValueError(f"Duplicate {uid}")
            seen.add(uid)
            if d["split"] != r["split"] or sum(r["cost"].values()) > limit:
                raise ValueError(f"Invalid run {uid}")
            pair = r["pair"]
            if pair:
                nodes = [*pair, *d["anchors"]]
                if (
                    len(r["evidence"]) != len(d["edges"])
                    or len(set(nodes)) != len(nodes)
                    or any(
                        (nodes[a], nodes[b]) != (h, t)
                        for (a, _, b), (h, _, t) in zip(d["edges"], r["evidence"], strict=True)
                    )
                ):
                    raise ValueError(f"Incomplete or inconsistent proof {uid}")
            r["correct"] = pair == d["gold"]
            if r["correct"] and not r["found"]:
                raise ValueError(f"Missing candidate {uid}")
            grouped[r["split"], mode, limit].setdefault(article, {})[arm] = r
    if len(seen) != len(docs) * len(ARMS) * len(LIMITS) * 2:
        raise ValueError("Missing decisions")
    output = []
    for (split, mode, limit), entries in sorted(grouped.items()):
        stats = {arm: Counter() for arm in ARMS}
        for arms in entries.values():
            if set(arms) != set(ARMS):
                raise ValueError("Unpaired query")
            for arm, r in arms.items():
                c = stats[arm]
                c["found"] += r["found"]
                c["correct"] += r["correct"]
                c["wrong"] += r["pair"] is not None and not r["correct"]
                c["abstain"] += r["pair"] is None
                c["stopped"] += r["stopped"]
                c["wrong_in_truncated_search"] += (
                    r["pair"] is not None and not r["correct"] and r["stopped"]
                )
                c["correct_in_truncated_search"] += r["correct"] and r["stopped"]
                c["reads"] += sum(r["cost"].values())
                for k, v in r["cost"].items():
                    c[k] += v
                c["seconds"] += r["seconds"]
        contrasts = {}
        for arm in ARMS:
            if arm != "rare":
                pairs = [(a["rare"], a[arm]) for a in entries.values()]
                contrasts[arm] = {m: paired(pairs, arm, m) for m in ("found", "correct")}
                contrasts[arm]["decision_changes"] = sum(a["pair"] != b["pair"] for a, b in pairs)
        output.append(
            dict(split=split, mode=mode, limit=limit, n=len(entries), arms=stats, rare_vs=contrasts)
        )
    (OUT / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
    for s in output:
        if s["limit"] == 512:
            print(
                s["split"],
                s["n"],
                s["mode"],
                [
                    (key, *(v[k] for k in ("found", "correct", "wrong", "reads")))
                    for key, v in s["arms"].items()
                ],
            )


if __name__ == "__main__":
    main()
