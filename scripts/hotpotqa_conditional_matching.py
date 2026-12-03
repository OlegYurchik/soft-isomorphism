"""Evaluate the frozen conditional graph matcher on questions with unresolved literal titles."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from itertools import combinations
from pathlib import Path
from statistics import mean

from factkg_e4_experiment import OnnxRelationEncoder
from hotpotqa_compare import exact_binary_pvalue
from hotpotqa_evidence_slots import literal_mentions, literal_pair, opening_and_semantic
from hotpotqa_graph_aware_extract import grouped_paragraphs
from hotpotqa_relation_holdout import PARQUET, extract_batch, read_plans
from hotpotqa_structured_pilot import evidence_from_match
from hotpotqa_two_object_pilot import anchor_pair, digest, rank_article_sentences

from soft_isomorphism.hotpotqa import (
    Sentence,
    answer_metrics,
    bm25_sentences,
    load_hotpot_split,
    supporting_metrics,
)

SPLIT = Path("configs/splits/hotpotqa-conditional-matching.json")
PRIMARY_ARMS = ("bm25", "text", "anchors_only", "graph")
ARMS = (*PRIMARY_ARMS, "longest")
METRICS = ("both", "support_f1", "answer_em", "answer_f1")


def text_pair(example, paragraphs):
    documents = tuple(Sentence(t, 0, " ".join((t, *s))) for t, s in paragraphs.items())
    best = [s.title for s, _ in bm25_sentences(replace(example, sentences=documents), 2)]
    mentions = literal_mentions(example.question, paragraphs)
    # Strip only a selected article's own literal mention if its span identifies it uniquely.
    mask = [
        name
        for start, end, name, title in mentions
        if title in best
        and sum(left < end and start < right for left, right, _, _ in mentions) == 1
    ]
    return best, mask


def longest_pair(mentions):
    """Prefer a unique disjoint pair covering the most characters of the question."""
    best = []
    size = 0
    for left, right in combinations(mentions, 2):
        if left[1] > right[0]:
            continue
        covered = left[1] - left[0] + right[1] - right[0]
        if covered > size:
            best = []
            size = covered
        if covered == size:
            best.append([(left[2], left[3]), (right[2], right[3])])
    return best[0] if len(best) == 1 else []


def plan(example, query, encoder):
    paragraphs = grouped_paragraphs(example)
    if literal_pair(example.question, paragraphs):
        raise ValueError(f"Literal pair resolved for frozen question {example.id}")
    previous, _ = evidence_from_match(example, [], 5)
    available = {(s.title, s.sent_id): asdict(s) for s in example.sentences}

    def hybrid(anchors, relations, mask=None):
        _, ranked = rank_article_sentences(
            example.question, anchors, relations, paragraphs, encoder, mask_labels=mask
        )
        return [available[k] for k in opening_and_semantic(ranked, previous)]

    titles, mask = text_pair(example, paragraphs)
    control = hybrid([(t, t) for t in titles], [], mask)
    match = anchor_pair(example.question, query["graph"], paragraphs, paragraphs)
    arms = dict(bm25=previous, text=control, anchors_only=control, graph=control)
    anchors, relations = match or ([], [])
    if match:
        arms["anchors_only"] = hybrid(anchors, [])
        arms["graph"] = hybrid(anchors, relations)
    mentions = literal_mentions(example.question, paragraphs)
    longest = longest_pair(mentions)
    arms["longest"] = hybrid(longest, []) if longest else control
    for arm, ev in arms.items():
        if len(ev) != 5 or len({(s["title"], s["sent_id"]) for s in ev}) != 5:
            raise ValueError(f"Invalid evidence budget for {example.id} {arm}")
    return dict(
        id=example.id,
        question=example.question,
        valid_query=query["valid"],
        text_titles=titles,
        graph_anchors=anchors,
        longest_anchors=longest,
        mention_count=len(mentions),
        relations=relations,
        arms=arms,
    )


def score(plans, gold, predictions, model):
    rows = []
    for r in plans:
        qid = r["id"]
        label = gold[qid]
        correct = {t for t, _ in label.supporting_facts}
        if len(correct) != 2:
            raise ValueError(f"Unexpected gold articles for {qid}")
        text_pair_ok = set(r["text_titles"]) == correct
        anchors = {t for _, t in r["graph_anchors"]}
        longest = {t for _, t in r["longest_anchors"]}
        arm_scores = {}
        for arm, ev in r["arms"].items():
            answer = predictions[digest(qid, r["question"], ev, model)]["answer"]
            found = {(s["title"], s["sent_id"]) for s in ev}
            arm_scores[arm] = dict(
                both=int({t for t, _ in found & label.supporting_facts} == correct),
                support_f1=supporting_metrics(found, label.supporting_facts)["support_f1"],
                **answer_metrics(answer, label.answer),
            )
        rows.append(
            dict(
                id=qid,
                valid_query=r["valid_query"],
                matched=bool(anchors),
                mention_count=r["mention_count"],
                longest_matched=bool(r["longest_anchors"]),
                longest_pair_ok=(longest == correct if longest else text_pair_ok),
                text_pair_ok=text_pair_ok,
                chosen_pair_ok=(anchors == correct if anchors else text_pair_ok),
                scores=arm_scores,
            )
        )
    return rows


def paired(rows, method, control, metric):
    deltas = [r["scores"][method][metric] - r["scores"][control][metric] for r in rows]
    wins, losses = sum(d > 0 for d in deltas), sum(d < 0 for d in deltas)
    result = dict(wins=wins, losses=losses, ties=len(rows) - wins - losses, delta=mean(deltas))
    if metric in ("both", "answer_em"):
        result["exact_p"] = exact_binary_pvalue(wins, losses)
    return result


def summarize(rows, queries, predictions):
    totals = {
        a: {
            m: (sum if m in ("both", "answer_em") else mean)(r["scores"][a][m] for r in rows)
            for m in METRICS
        }
        for a in ARMS
    }
    primary = paired(rows, "graph", "text", "both")
    coverage = primary["delta"] > 0 and primary["exact_p"] < 0.05
    answer = totals["graph"]["answer_f1"] >= totals["text"]["answer_f1"]
    costs = {
        name: dict(
            completions=len(records),
            tokens=sum(r["usage"]["total_tokens"] for r in records),
            usable=sum(r["valid"] if name == "queries" else bool(r["answer"]) for r in records),
        )
        for name, records in (("queries", queries.values()), ("reader", predictions.values()))
    }
    return dict(
        n=len(rows),
        matched=sum(r["matched"] for r in rows),
        arms=totals,
        costs=costs,
        correct_text_pair=sum(r["text_pair_ok"] for r in rows),
        correct_chosen_pair=sum(r["chosen_pair_ok"] for r in rows),
        correct_longest_pair=sum(r["longest_pair_ok"] for r in rows),
        longest_matched=sum(r["longest_matched"] for r in rows),
        coverage_criterion_met=coverage,
        answer_criterion_met=answer,
        go=coverage and answer,
        comparisons={
            f"{a}_vs_{b}": {m: paired(rows, a, b, m) for m in METRICS}
            for a, b in (
                ("graph", "text"),
                ("anchors_only", "text"),
                ("graph", "anchors_only"),
                ("graph", "longest"),
            )
        },
    )


def run(args):
    examples, gold = load_hotpot_split(PARQUET, SPLIT, "literal_pair_unresolved")
    if len(examples) != 144:
        raise ValueError("Frozen cohort must contain 144 questions")
    args.out_dir.mkdir(exist_ok=True, parents=True)
    tasks = {e.id: ("query", e.id, e.question, None) for e in examples}
    queries = extract_batch(args, args.out_dir / "queries.jsonl", tasks)
    if tasks.keys() != queries.keys() or any(
        queries[e.id]["question"] != e.question for e in examples
    ):
        raise ValueError("Query cache differs from frozen cohort")
    encoder = OnnxRelationEncoder()
    plans = [plan(e, queries[e.id], encoder) for e in examples]
    (args.out_dir / "plans.jsonl").write_text("".join(json.dumps(r) + "\n" for r in plans))
    matched = sum(bool(r["graph_anchors"]) for r in plans)
    print(f"Planned {len(plans)} questions, matched {matched} pairs.", flush=True)
    predictions = read_plans(args, plans)
    expected = {
        digest(r["id"], r["question"], ev, args.model) for r in plans for ev in r["arms"].values()
    }
    predictions = {k: predictions[k] for k in expected}
    rows = score(plans, gold, predictions, args.model)
    summary = summarize(rows, queries, predictions)
    shared = {
        digest(r["id"], r["question"], r["arms"][arm], args.model)
        for r in plans
        for arm in PRIMARY_ARMS
    }
    summary["primary_reader"] = dict(
        completions=len(shared), tokens=sum(predictions[k]["usage"]["total_tokens"] for k in shared)
    )
    summary["reader_tokens_per_arm"] = {
        a: sum(
            predictions[digest(r["id"], r["question"], r["arms"][a], args.model)]["usage"][
                "total_tokens"
            ]
            for r in plans
        )
        for a in ARMS
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.out_dir / "cases.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        flags = (
            "valid_query",
            "matched",
            "text_pair_ok",
            "chosen_pair_ok",
            "mention_count",
            "longest_matched",
            "longest_pair_ok",
        )
        writer.writerow(["id", *flags, *(f"{a}.{m}" for a in ARMS for m in METRICS)])
        for r in rows:
            writer.writerow(
                [
                    r["id"],
                    *(int(r[k]) for k in flags),
                    *(r["scores"][a][m] for a in ARMS for m in METRICS),
                ]
            )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("data/evaluation/conditional-matching")
    )
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.set_defaults(
        server_url="https://api.duckduck.cloud",
        model="iairlab/qwen3.8-27b",
        kilo_auth_provider="itmo_lab",
        query_max_tokens=512,
        reader_max_tokens=128,
        request_timeout=45,
    )
    run(parser.parse_args())
