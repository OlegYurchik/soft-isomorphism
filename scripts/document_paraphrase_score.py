"""Audit physical evidence and compute paired outcomes on disjoint queries."""

import argparse
import json
from collections import Counter, defaultdict
from math import comb

from document_paraphrase_inputs import OUT, archive
from factkg_e4_experiment import relation_text


def assess(hit, row):
    if not hit:
        return "abstain"
    nodes = [*hit["pair"], *row["anchors"]]
    facts = hit["facts"]
    exact = all(
        (nodes[h], relation_text(p), nodes[t]) == (a, relation_text(q), b)
        for (h, p, t), (a, q, b) in zip(row["edges"], facts, strict=True)
    )
    if row["group"].startswith("opiec"):
        return "ungraded_gold_pair" if hit["pair"] == row["gold"] else "other_pair"
    if hit["pair"] == row["gold"]:
        return "full" if exact else "gold_other_evidence"
    if exact and len(set(nodes)) == len(nodes):
        return "other_pair_same_properties"
    return "other_pair"


def pvalue(gains, losses):
    n = gains + losses
    return min(1.0, sum(comb(n, k) for k in range(min(gains, losses) + 1)) * 2 / (2**n))


def main(uncapped=False):
    prefix = "all-" if uncapped else ""
    queries = {q["id"]: q for q in archive(OUT / "queries.jsonl.gz")}
    pools = {(r["id"], r["pool"]): r for r in archive(OUT / (prefix + "pools.jsonl.gz"))}
    rows = archive(OUT / (prefix + "decisions.jsonl.gz"))
    assert set(pools) == {(r["id"], r["pool"]) for r in rows} and len(rows) == len(pools)
    bygroup = defaultdict(list)
    review = {
        (v["id"], tuple(map(tuple, v["facts"]))): v["judgment"]
        for v in json.loads((OUT / "meaning-review.json").read_text())
    }
    for r in rows:
        q = queries[r["id"]]
        group = q["group"]
        pool = pools[r["id"], r["pool"]]
        actual = set(map(tuple, pool["facts"]))
        classes = {}
        for m, v in r["methods"].items():
            for hit in v["hits"]:
                assert len(hit["facts"]) == 4 and set(map(tuple, hit["facts"])) <= actual
                ns = hit["pair"] + q["anchors"]
                for (h, _, t), (a, _, b) in zip(q["edges"], hit["facts"], strict=True):
                    assert {ns[h], ns[t]} == {a, b}
            classes[m] = assess(v["hits"][0] if v["hits"] else None, q)
            if classes[m] == "gold_other_evidence":
                classes[m + "_meaning"] = review[r["id"], tuple(map(tuple, v["hits"][0]["facts"]))]
            elif classes[m] == "full":
                classes[m + "_meaning"] = "supported"
            else:
                classes[m + "_meaning"] = classes[m]
        classes["simgrag_top3"] = any(
            assess(h, q) == "full" for h in r["methods"]["simgrag"]["hits"]
        )
        groups = [group + "/" + r["pool"]]
        if group in ("test", "validation"):
            groups.append("evaluation/blind")
        if group.startswith("opiec"):
            groups.append("opiec/blind")
        for g in groups:
            bygroup[g].append((r, pool, classes))
    report = {}
    for g, items in bygroup.items():
        stats = dict(
            n=len(items),
            selected_gold=sum(p["selected_gold"] for _, p, _ in items),
            directed_gold=sum(r["in_directed_candidates"] for r, _, _ in items),
            topology_pairs=sum(p["cost"].get("pairs_seen", 0) for _, p, _ in items),
            entries=sum(p["cost"].get("entries", 0) for _, p, _ in items),
            headers=sum(p["cost"].get("headers", 0) for _, p, _ in items),
            componentwise_optimum=sum(
                r["cost"].get("joint_minimizers", 0) > 0 for r, _, _ in items
            ),
            empty_directed=sum(not r["cost"]["directed_pairs"] for r, _, _ in items),
            componentwise_tie=sum(r["cost"].get("joint_minimizers", 0) > 1 for r, _, _ in items),
            timeouts=sum(r["methods"]["simgrag"]["status"] == "timeout" for r, _, _ in items),
            full_directed_pairs=sum(r["cost"]["directed_pairs"] for r, _, _ in items),
            property_comparisons=sum(r["cost"].get("compared_properties", 0) for r, _, _ in items),
            simgrag_top3=sum(c["simgrag_top3"] for _, _, c in items),
        )
        for m in ("sum", "maximum", "regret", "simgrag"):
            stats[m] = dict(Counter(c[m] for _, _, c in items))
            stats[m + "_meaning"] = dict(Counter(c[m + "_meaning"] for _, _, c in items))
        for answered in (True, False):
            subset = "answered" if answered else "abstained"
            stats["simgrag_where_regret_" + subset] = dict(
                Counter(
                    c["simgrag_meaning"]
                    for _, _, c in items
                    if (c["regret"] != "abstain") == answered
                )
            )
        for m in ("sum", "maximum", "simgrag"):
            gains = sum(c["regret"] == "full" and c[m] != "full" for _, _, c in items)
            losses = sum(c["regret"] != "full" and c[m] == "full" for _, _, c in items)
            stats["regret_vs_" + m] = dict(
                gains=gains,
                losses=losses,
                exact_p=pvalue(gains, losses),
                different_proofs=sum(
                    [(h["pair"], h["facts"]) for h in r["methods"]["regret"]["hits"][:1]]
                    != [(h["pair"], h["facts"]) for h in r["methods"][m]["hits"][:1]]
                    for r, _, _ in items
                ),
            )
        report[g] = stats
        print(
            g,
            stats["n"],
            [(m, stats[m]) for m in ("simgrag", "sum", "maximum", "regret")],
            stats["simgrag_top3"],
            stats["regret_vs_sum"],
        )
    (OUT / (prefix + "summary.json")).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--uncapped", action="store_true")
    main(cli.parse_args().uncapped)
