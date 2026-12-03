"""Replay the frozen five-sentence search after replacing only the fourth article."""

import argparse
import json
from pathlib import Path
from statistics import mean

from factkg_e4_experiment import OnnxRelationEncoder
from hotpotqa_compare import bootstrap_interval, direction_counts, read_rows, sign_flip_pvalue
from hotpotqa_graph_aware_extract import grouped_paragraphs
from hotpotqa_graph_pilot import append_jsonl, auth_key, digest_paragraph, extract_task, read_jsonl
from hotpotqa_missed_support import key, trace
from hotpotqa_structured_pilot import evidence_from_match, read_evidence

from soft_isomorphism.hotpotqa import answer_metrics, load_hotpot_split, supporting_metrics


def score_answers(args, rows, inputs, golds, predictions):
    path = args.out_dir / "title-answers.jsonl"
    cached = {(r["id"], r["arm"]): r for r in read_jsonl(path)}
    before, after = [], []
    repeated = []
    for row, ex in zip(rows, inputs, strict=True):
        baseline = predictions[ex.id]["answer"]
        pair = [baseline, baseline]
        if row["original_evidence"] != row["soft_evidence"]:
            for i, arm in enumerate(("original", "soft")):
                evidence = row[arm + "_evidence"]
                cached_row = cached.get((ex.id, arm))
                if cached_row is None:
                    if not args.extract_missing:
                        raise ValueError(
                            "Missing reader response. Use --extract-missing to query Qwen."
                        )
                    answer, usage, secs = read_evidence(args, auth_key(args), ex.question, evidence)
                    cached_row = dict(
                        id=ex.id,
                        arm=arm,
                        evidence=evidence,
                        question=ex.question,
                        answer=answer,
                        usage=usage,
                        seconds=secs,
                        model=args.model,
                    )
                    append_jsonl(path, cached_row)
                    cached[ex.id, arm] = cached_row
                if (
                    cached_row["evidence"] != evidence
                    or cached_row["model"] != args.model
                    or cached_row["question"] != ex.question
                ):
                    raise ValueError(f"Cached reader input differs for {ex.id} {arm}")
                pair[i] = cached_row["answer"]
            repeated.append(baseline == pair[0])
        before.append(answer_metrics(pair[0], golds[ex.id].answer))
        after.append(answer_metrics(pair[1], golds[ex.id].answer))
    summary = dict(
        calls=len(cached),
        tokens=sum(r["usage"]["total_tokens"] for r in cached.values()),
        identical_original_answers=sum(repeated),
        repeated_originals=len(repeated),
    )
    for metric in ("answer_f1", "answer_em"):
        delta = [b[metric] - a[metric] for a, b in zip(before, after, strict=True)]
        summary[metric] = dict(
            original=mean(a[metric] for a in before),
            soft=mean(b[metric] for b in after),
            delta=mean(delta),
            **direction_counts(delta),
            p=sign_flip_pvalue(delta),
        )
    return summary


def run(args):
    root = Path("data/evaluation")
    saved = root / "hotpotqa-feasibility-20-graph"
    original = read_rows(root / "hotpotqa-confirmation-180-graph-aware/structured-retrieval.jsonl")
    queries = read_rows(saved / "query-extractions.jsonl")
    check = read_rows(args.out_dir / "title-check.jsonl")
    extra = args.out_dir / "title-contexts.jsonl"
    contexts = {
        r["digest"]: r for p in (saved / "context-extractions.jsonl", extra) for r in read_jsonl(p)
    }
    inputs, golds = load_hotpot_split(
        Path("data/hotpotqa/validation.parquet"),
        Path("configs/splits/hotpotqa-e1.json"),
        "development",
        120,
        80,
    )
    encoder = OnnxRelationEncoder()
    rows = []
    for ex in inputs:
        old = original[ex.id]
        plan = check[ex.id]["selected"]
        if plan["original"] != old["selected_titles"]:
            raise ValueError(f"Original document selection differs for {ex.id}")
        old_ev = new_ev = old["evidence"]
        changed = plan["original"] != plan["soft"]
        if changed:
            paragraphs = grouped_paragraphs(ex)
            t = plan["soft"][-1]
            digest = digest_paragraph(t, paragraphs[t])
            if digest not in contexts:
                if not args.extract_missing:
                    raise ValueError(
                        "Missing new article graph. Use --extract-missing to query Qwen."
                    )
                _, ctx = extract_task(args, auth_key(args), ("context", digest, t, paragraphs[t]))
                append_jsonl(extra, ctx)
                contexts[digest] = ctx
                print(f"Extracted {t}, valid={ctx['valid']}", flush=True)
            for mode in ("original", "soft"):
                pool = []
                for title, texts in paragraphs.items():
                    if title in plan[mode]:
                        ctx = contexts[digest_paragraph(title, texts)]
                        if ctx["valid"]:
                            pool.extend(ctx["triples"])
                encoder.cache.clear()
                _, options, _ = trace(queries[ex.id]["graph"], pool, encoder)
                ev, graph_n = evidence_from_match(ex, options[0] if options else [], 5)
                if mode == "original" and (ev != old_ev or graph_n != old["graph_sentences"]):
                    raise ValueError(f"Frozen search differs for {ex.id}")
                if mode == "soft":
                    new_ev = ev
        gold = golds[ex.id].supporting_facts
        before, after = ({key(f) for f in ev} for ev in (old_ev, new_ev))
        rows.append(
            dict(
                id=ex.id,
                changed_titles=changed,
                original_evidence=old_ev,
                soft_evidence=new_ev,
                old_f1=supporting_metrics(before, gold)["support_f1"],
                new_f1=supporting_metrics(after, gold)["support_f1"],
                gained=sorted((after - before) & gold),
                lost=sorted((before - after) & gold),
                hits_in_added_article=sorted(
                    f
                    for f in (after - before) & gold
                    if f[0] not in plan["original"] and f[0] in plan["soft"]
                ),
            )
        )
    deltas = [r["new_f1"] - r["old_f1"] for r in rows]
    extracted = read_jsonl(extra)
    summary = dict(
        questions=len(rows),
        changed_titles=sum(r["changed_titles"] for r in rows),
        changed_outputs=sum(r["original_evidence"] != r["soft_evidence"] for r in rows),
        old_f1=mean(r["old_f1"] for r in rows),
        new_f1=mean(r["new_f1"] for r in rows),
        delta=mean(deltas),
        p=sign_flip_pvalue(deltas),
        bootstrap_95=bootstrap_interval(deltas),
        **direction_counts(deltas),
        gained=sum(len(r["gained"]) for r in rows),
        lost=sum(len(r["lost"]) for r in rows),
        hits_in_added_article=sum(len(r["hits_in_added_article"]) for r in rows),
        extra_extractions=len(extracted),
        valid_extractions=sum(r["valid"] for r in extracted),
        tokens=sum(r["usage"]["total_tokens"] for r in extracted),
        model_seconds=sum(r["seconds"] for r in extracted),
    )
    if args.score_answers:
        predictions = read_rows(
            root / "hotpotqa-confirmation-180-graph-aware/structured-predictions.jsonl"
        )
        summary["reader"] = score_answers(args, rows, inputs, golds, predictions)
    (args.out_dir / "title-retrieval.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    (args.out_dir / "title-retrieval-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("data/evaluation/missed-support-dev60")
    )
    parser.add_argument("--extract-missing", action="store_true")
    parser.add_argument("--score-answers", action="store_true")
    parser.set_defaults(
        server_url="https://api.duckduck.cloud",
        model="iairlab/qwen3.8-27b",
        kilo_auth_provider="itmo_lab",
        context_max_tokens=1536,
        reader_max_tokens=128,
    )
    run(parser.parse_args())
