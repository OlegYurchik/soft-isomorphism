"""Score frozen contexts and identical reader calls against held-out HotpotQA annotations."""

import argparse
import gzip
import json
from collections import Counter

import numpy as np
from hotpotqa_compare import exact_binary_pvalue
from source_budget_inputs import PARQUET
from source_budget_pilot import TOKENIZER
from text_graph_path import BUDGET
from text_graph_path_reader import cache_key, metered_contexts, read_gzip
from text_graph_path_split import CONFIRM_GROUPS, output_dir, split_path
from tokenizers import Tokenizer

from soft_isomorphism.hotpotqa import answer_metrics, load_hotpot_split

ARMS = ("bm25", "text", "expand", "path")
PAIRS = (
    ("path", "text"),
    ("expand", "text"),
    ("path", "expand"),
    ("path", "bm25"),
    ("text", "bm25"),
)


def paired(rows, arm, base, metric):
    differences = [r["arms"][arm][metric] - r["arms"][base][metric] for r in rows]
    n = len(rows)
    wins = differences.count(1)
    losses = differences.count(-1)
    ties = n - wins - losses
    assert wins + losses == sum(bool(v) for v in differences)
    samples = np.random.default_rng(42).multinomial(n, [wins / n, losses / n, ties / n], size=20000)
    interval = np.quantile((samples[:, 0] - samples[:, 1]) * 100 / n, (0.025, 0.975))
    return dict(
        wins=wins,
        losses=losses,
        ties=ties,
        difference_pp=100 * (wins - losses) / n,
        paired_bootstrap_95_pp=list(interval),
        exact_p=exact_binary_pvalue(wins, losses),
    )


def score(group):
    directory = output_dir(group)
    arms = ("text", "path") if group in CONFIRM_GROUPS else ARMS
    pairs = (("path", "text"),) if group in CONFIRM_GROUPS else PAIRS
    plan = read_gzip(directory / f"{group}-retrieval.json.gz")
    qa = group != "evidence"
    predictions = read_gzip(directory / f"{group}-reader.json.gz") if qa else {}
    empty = read_gzip(directory / f"{group}-empty.json.gz") if qa else {}
    if qa:
        metered_contexts(group, plan, predictions, empty)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    examples, gold = load_hotpot_split(
        PARQUET, split_path(group), group, require_available_support=group not in CONFIRM_GROUPS
    )
    key_ids = {tuple(key): int(i) for i, key in plan["source_keys"].items()}
    assert len(key_ids) == len(plan["source_keys"])
    rows = []
    format_errors = Counter()
    operation = Counter()
    for q, r in zip(examples, plan["rows"], strict=True):
        assert (r["qid"], r["question"]) == (q.id, q.question)
        truth = gold[q.id]
        refs = {
            key_ids[key]
            for s in q.sentences
            if (s.title, s.sent_id) in truth.supporting_facts
            and (key := (s.title, s.sent_id, s.text.strip())) in key_ids
        }
        total = len(truth.supporting_facts)
        present = len(refs) == total and total > 0
        base, expanded = set(r["base"]), set(r["expanded"])
        assert len(base) == len(expanded) == 48
        assert set(r["base"][:32]) <= expanded
        operation["unique_reranker_pairs"] += len(base | expanded)
        operation["rows_with_edges"] += bool(r["edges"])
        operation["new_candidate_count"] += len(expanded - base)
        operation["rows_with_new_candidates"] += bool(expanded - base)
        operation["edge_count"] += len(r["edges"])
        result = dict(
            qid=q.id,
            question=q.question,
            gold_answer=truth.answer,
            reference_count=total,
            reference_ids_in_archive=sorted(refs),
            arms={},
        )
        for name in arms:
            ids = r["arms"][name]["selected"]
            assert ids == sorted(set(ids)) and ids
            blocks = [plan["sources"][str(i)] for i in ids]
            k = cache_key(q.question, blocks)
            local_tokens = len(tokenizer.encode("".join(blocks), add_special_tokens=False).ids)
            assert local_tokens <= BUDGET
            record = dict(
                key=k, support_complete=int(present and refs <= set(ids)), local_tokens=local_tokens
            )
            if qa:
                pred = predictions[k]
                if "format_error" in pred:
                    format_errors[name] += 1
                usage = pred["usage"]
                source_tokens = usage["prompt_tokens"] - empty[q.id]["usage"]["prompt_tokens"]
                if not 0 <= source_tokens <= BUDGET:
                    raise ValueError(f"{q.id} {name} has {source_tokens} source tokens")
                citations = pred["citations"]
                valid = all(type(i) is int and i in ids for i in citations)
                exact_cites = int(present and valid and set(citations) == refs)
                m = answer_metrics(pred["answer"], truth.answer)
                discarded = r["arms"][name]["superseded"]
                guard_tokens = sum(
                    u["total_tokens"]
                    for key in discarded
                    for u in predictions[key].get("attempt_usage", [predictions[key]["usage"]])
                )
                record.update(
                    guarded=int(bool(discarded)),
                    guard_tokens=guard_tokens,
                    answer_em=int(m["answer_em"]),
                    answer_f1=m["answer_f1"],
                    citations_em=exact_cites,
                    joint=int(exact_cites and m["answer_em"]),
                    answer=pred["answer"],
                    citations=citations,
                    source_tokens=source_tokens,
                    paid=guard_tokens
                    + sum(u["total_tokens"] for u in pred.get("attempt_usage", [usage])),
                    answered=int(bool(pred["answer"])),
                    invalid_citations=int(not valid),
                )
            if name != "bm25":
                candidates = base if name == "text" else expanded
                assert candidates.issuperset(ids)
                record["candidate_complete"] = int(present and refs <= candidates)
            result["arms"][name] = record
        rows.append(result)
    totals = {}
    for name in arms:
        first = rows[0]["arms"][name]
        totals[name] = {
            m: sum(r["arms"][name][m] for r in rows)
            for m in first
            if type(first[m]) in (int, float)
        }
        unit = "source_tokens" if qa else "local_tokens"
        totals[name]["max_source_tokens"] = max(r["arms"][name][unit] for r in rows)
    comparisons = {}
    for arm, base in pairs:
        metrics = ["support_complete"]
        if qa:
            metrics.extend(("joint", "answer_em", "citations_em"))
        if base != "bm25":
            metrics.append("candidate_complete")
        comparisons[f"{arm}_vs_{base}"] = {
            "changed_context": sum(r["arms"][arm]["key"] != r["arms"][base]["key"] for r in rows),
            **{metric: paired(rows, arm, base, metric) for metric in metrics},
        }
    usages = [u for v in predictions.values() for u in v.get("attempt_usage", [v["usage"]])]
    costs = dict(
        unique_reader_inputs=len(predictions),
        recorded_reader_calls=len(usages),
        reader_tokens=sum(u["total_tokens"] for u in usages),
        calibration_calls=len(empty),
        calibration_tokens=sum(r["usage"]["total_tokens"] for r in empty.values()),
        format_errors_by_arm=dict(format_errors),
    )
    data = dict(
        n=len(rows),
        corpus=plan["corpus"],
        totals=totals,
        pairs=comparisons,
        operations=operation,
        costs=costs,
        seconds=plan["seconds"],
    )
    data["primary_metric"] = "joint" if qa else "support_complete"
    s = data["pairs"]["path_vs_text"][data["primary_metric"]]
    if group not in CONFIRM_GROUPS:
        data["criterion_passed"] = s["wins"] > s["losses"] and s["exact_p"] < 0.05
    (directory / f"{group}-summary.json").write_text(json.dumps(data, indent=2) + "\n")
    with gzip.open(directory / f"{group}-decisions.json.gz", "wt") as file:
        json.dump(rows, file, separators=(",", ":"))
    print(group, len(rows))
    for arm, row in totals.items():
        print(
            arm,
            row.get("candidate_complete"),
            row["support_complete"],
            row.get("answer_em"),
            row.get("joint"),
            row.get("paid"),
        )

    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=("primary", "replication", "evidence", *CONFIRM_GROUPS))
    score(cli.parse_args().group)
