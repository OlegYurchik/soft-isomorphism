"""Recompute paired results, checking the archive against the fixed protocol."""

import gzip
import json
from collections import Counter, defaultdict

from document_edge_choice import BASE_LIMIT, EXTRA_LIMIT, METHODS, PAIR_LIMIT
from document_edge_inputs import OUT


def summarize(rows):
    report = dict(documents=len(rows))
    report["base_status"] = dict(Counter(r["status"] for r in rows))
    ambiguous = [r for r in rows if (r["before"] or 0) >= 2]
    report["ambiguous"] = len(ambiguous)
    report["gold_among_ambiguous"] = sum(r["has_gold"] for r in ambiguous)
    report["any_clue_can_isolate_gold"] = sum(
        any(o["keeps_gold"] and o["count"] == 1 for o in r["oracle"]) for r in ambiguous
    )
    report["base_gold_present"] = sum(r["has_gold"] for r in rows)
    for method in ("base", *METHODS):
        m = [r["methods"][method] for r in rows]
        reads = sum(sum(r["base_cost"].values()) + sum(v["cost"].values()) for r, v in zip(rows, m))
        report[method] = dict(
            correct=sum(v["decision"] == "correct" for v in m),
            wrong=sum(v["decision"] == "wrong" for v in m),
            abstain=sum(v["decision"] == "abstain" for v in m),
            retained_gold=sum(v["retains_gold"] for v in m),
            reads=reads,
            mean_reads=round(reads / len(rows), 2),
            extra_reads=sum(sum(v["cost"].values()) for v in m),
            unique_with_whole_document=sum(v.get("whole_document", False) for v in m),
            correct_with_whole_document=sum(
                v.get("whole_document") and v["decision"] == "correct" for v in m if v["pair"]
            ),
        )
    for ctrl in ("rare", "first"):
        pairs = [(r["methods"]["bound"], r["methods"][ctrl]) for r in rows]
        report["bound_vs_" + ctrl] = dict(
            different_edges=sum(a["chosen"] != b["chosen"] for a, b in pairs),
            gains=sum(a["decision"] == "correct" and b["decision"] != "correct" for a, b in pairs),
            losses=sum(a["decision"] != "correct" and b["decision"] == "correct" for a, b in pairs),
        )
    return report


def main():
    with gzip.open(OUT / "queries.jsonl.gz", "rt") as f:
        queries = {d["article"]: d for d in map(json.loads, f)}
    with gzip.open(OUT / "decisions.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    expected = {
        (a, mode)
        for a, d in queries.items()
        for mode in (("soft", "literal") if d["split"].startswith("web-") else ("soft",))
    }
    assert len(rows) == len(expected) and {(r["article"], r["mode"]) for r in rows} == expected
    groups = defaultdict(list)
    for r in rows:
        d = queries[r["article"]]
        assert r["before"] is None or r["before"] <= PAIR_LIMIT
        assert sum(r["base_cost"].values()) <= BASE_LIMIT
        for method, v in r["methods"].items():
            assert sum(v["cost"].values()) <= EXTRA_LIMIT
            if (r["before"] or 0) >= 2 and method != "base" and v["after"] is not None:
                o = next(o for o in r["oracle"] if o["edge"] == v["chosen"])
                assert (v["after"], v["pair"], v["retains_gold"]) == (
                    o["count"],
                    o["single"],
                    o["keeps_gold"],
                )
            if v["pair"]:
                assert v["after"] == 1 and (v["pair"] == d["gold"]) == (v["decision"] == "correct")
                nodes = v["pair"] + d["anchors"]
                expected_edges = d["seed"] + ([v["chosen"]] if v["chosen"] is not None else [])
                for (h, _, t), i in zip(v["witnesses"], expected_edges, strict=True):
                    x, _, y = d["edges"][i]
                    assert (h, t) == (nodes[x], nodes[y])
        groups[r["split"], r["mode"]].append(r)
        if r["new"]:
            groups[r["split"] + "-new", r["mode"]].append(r)
        if r["split"].startswith("opiec-"):
            groups["opiec-all", r["mode"]].append(r)
    results = {"/".join(k): summarize(v) for k, v in sorted(groups.items())}
    (OUT / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    for group, r in results.items():
        print(
            group,
            r["documents"],
            (r["ambiguous"], r["gold_among_ambiguous"], r["any_clue_can_isolate_gold"]),
            [
                (r[m]["correct"], r[m]["wrong"], r[m]["mean_reads"], r[m]["retained_gold"])
                for m in ("base", *METHODS)
            ],
            r["bound_vs_first"],
        )


if __name__ == "__main__":
    main()
