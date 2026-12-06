"""Offline paired scoring of the frozen external outputs, including decreases and reader cost."""

import argparse
import json
from collections import Counter

import numpy as np
from four_retrievers import IDS, OUT, archive, load
from four_retrievers_read import ALL, METHODS, calibration_file, items
from four_retrievers_release import RELEASE
from hotpotqa_compare import exact_binary_pvalue
from source_budget_inputs import PARQUET
from text_graph_path_reader import cache_key

from soft_isomorphism.hotpotqa import answer_metrics, load_hotpot_split


def holm(pvalues):
    ordered = sorted(pvalues, key=pvalues.get)
    running = 0.0
    corrected = {}
    for i, k in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - i) * pvalues[k]))
        corrected[k] = running
    return corrected


def paired(rows, arm, ref, k):
    differences = [r["arms"][arm][k] - r["arms"][ref][k] for r in rows]
    n = len(rows)
    wins = differences.count(1)
    losses = differences.count(-1)
    assert differences.count(0) + wins + losses == n
    draws = np.random.default_rng(42).multinomial(
        n, [wins / n, losses / n, 1 - (wins + losses) / n], size=20000
    )
    interval = np.quantile((draws[:, 0] - draws[:, 1]) * 100 / n, [0.025, 0.975])
    return dict(
        wins=wins,
        losses=losses,
        ties=n - wins - losses,
        pp=100 * (wins - losses) / n,
        exact_p=exact_binary_pvalue(wins, losses),
        paired_bootstrap_95_pp=interval.tolist(),
    )


def snapshot_references():
    questions, _ = items("g3-release")
    data = {r["query"]: r for r in map(json.loads, RELEASE.read_text().splitlines())}
    published = {
        qid: (
            data[q]["gold_answers"],
            sorted({doc.partition("\n")[0] for doc in data[q]["gold_docs"]}),
        )
        for qid, q in questions.items()
    }
    examples, gold = load_hotpot_split(
        PARQUET, OUT / "split.json", "comparison", require_available_support=False
    )
    assert [r.id for r in examples] == IDS
    common = {i: ([v.answer], sorted(v.supporting_facts)) for i, v in gold.items()}
    archive("evaluation-references", {"common": common, "g3-release": published})


def score(name):
    questions, keys = items(name)
    article_level = name in {"g3-release", "g3-extension"}
    source_key = [key[0] if article_level else tuple(key[:2]) for key in keys]
    raw = {r["qid"]: r for r in load(name)}
    answer = load(name + "-answers")
    inputs = load(name + "-inputs")
    empty = load(calibration_file(name))
    if name.startswith("confirmation/"):
        gold = load("confirmation/references")
    elif name == "g3-extension":
        gold = load("g3-extension-references")
    else:
        gold = load("evaluation-references")["g3-release" if article_level else "common"]
    assert raw.keys() == inputs.keys() == questions.keys() == gold.keys()
    rows = []

    def billed(k):
        a = answer[k]
        return sum(u["total_tokens"] for u in a.get("attempt_usage", [a["usage"]]))

    for qid, q in questions.items():
        aliases, references = gold[qid]
        truth = {tuple(ref) if isinstance(ref, list) else ref for ref in references}
        arms = {}
        for arm, v in inputs[qid].items():
            ids = v["ids"]
            assert len(ids) == len(set(ids)) and set(ids) <= set(raw[qid][arm])
            if arm in {"full", "full_plus"}:
                assert ids == raw[qid][arm]
            if arm == "full_plus":
                original = raw[qid]["full"]
                assert ids[: len(original)] == original and len(ids) - len(original) in (0, 1)
            k = v["key"]
            context_tokens = 0
            if k:
                bs = [f"{i} | {keys[i][0]} | {keys[i][2]}\n" for i in ids]
                assert cache_key(q, bs) == k
                a = answer[k]
                context_tokens = a["usage"]["prompt_tokens"] - empty[qid]["prompt_tokens"]
            else:
                assert not ids
                a = dict(answer="", citations=[])
            assert context_tokens >= 0 and (arm in {"full", "full_plus"} or context_tokens <= 256)
            cites = a["citations"]
            valid = all(type(i) is int and i in ids for i in cites)
            cite_ok = valid and {source_key[i] for i in cites} == truth
            em = any(answer_metrics(a["answer"], t)["answer_em"] for t in aliases)
            arms[arm] = dict(
                joint=int(cite_ok and em),
                em=int(em),
                evidence=int(truth <= {source_key[i] for i in ids}),
                citation_em=int(cite_ok),
                context_tokens=context_tokens,
                paid=(billed(k) if k else 0) + sum(billed(d) for d in v["discarded"]),
                empty=int(not ids),
                format_error=int("format_error" in a),
                key=k,
                answer=a["answer"],
                citations=cites,
            )
        rows.append(dict(qid=qid, question=q, answers=aliases, arms=arms))
    totals = {}
    for arm in rows[0]["arms"]:
        totals[arm] = {
            k: sum(r["arms"][arm][k] for r in rows)
            for k, v in rows[0]["arms"][arm].items()
            if type(v) is int
        }
        totals[arm]["max_source"] = max(r["arms"][arm]["context_tokens"] for r in rows)
    out = dict(n=len(rows), totals=totals, comparisons={})
    comparisons = (
        [("selected", "control")]
        if name == "path"
        else [("pair", "selected"), ("expanded", "selected"), ("pair", "expanded")]
    )
    if name == "g3-release":
        comparisons.append(("pair", "full"))
    if name == "g3-extension":
        comparisons = [("full_plus", "full"), ("pair", "selected")]
    for arm, ref in comparisons:
        out["comparisons"][arm + "_vs_" + ref] = dict(
            changed=sum(r["arms"][arm]["key"] != r["arms"][ref]["key"] for r in rows),
            **{k: paired(rows, arm, ref, k) for k in ("joint", "em", "evidence")},
        )
    if name != "path":
        out["candidate_counts"] = {
            k: sum(r[k] for r in raw.values()) for k in ("base_count", "expanded_count")
        }
        out["with_links"] = sum(bool(r["edges"]) for r in raw.values())
    if name in {"mgrag", "confirmation/mgrag"}:
        out["stopped"] = sum(r["stopped"] for r in raw.values())
        out["stopped_before_fifth"] = sum(len(r["visited"]) < 5 for r in raw.values())
    if name in {"simgrag-transfer", "confirmation/simgrag"}:
        out["statuses"] = dict(Counter(r["status"] for r in raw.values()))
    archive(name + "-decisions", rows)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot-references", action="store_true", help="Export gold for scoring")
    cli.add_argument("--g3-extension", action="store_true", help="Score the separate holdout")
    args = cli.parse_args()
    if args.snapshot_references:
        snapshot_references()
        raise SystemExit(0)
    if args.g3_extension:
        result = score("g3-extension")
        result["primary_holm_p"] = holm(
            {name: v["joint"]["exact_p"] for name, v in result["comparisons"].items()}
        )
        (OUT / "g3-extension-summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result["primary_holm_p"])
        raise SystemExit(0)
    for method in ALL:
        if not (OUT / (method + "-answers.json.gz")).is_file():
            raise SystemExit(f"Unfinished reader group: {method}")
    result = {name: score(name) for name in ALL}
    main = [name for name in METHODS if name != "g3-release"]
    adjusted = holm(
        {k: result[k]["comparisons"]["pair_vs_selected"]["joint"]["exact_p"] for k in main}
    )
    for k in main:
        result[k]["primary_holm_p"] = adjusted[k]
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for k, v in result.items():
        print(
            k,
            {a: (r["joint"], r["em"], r["paid"]) for a, r in v["totals"].items()},
            v.get("primary_holm_p"),
        )
