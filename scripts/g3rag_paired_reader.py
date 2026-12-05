"""Measure paired answer changes only where the two G³RAG evidence prompts differ."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from hotpotqa_compare import exact_binary_pvalue
from hotpotqa_g3rag_comparison import CHECKSUMS, TWO, verify
from hotpotqa_relation_holdout import read_plans
from hotpotqa_two_object_pilot import digest

from soft_isomorphism.hotpotqa import answer_metrics


def run(args):
    with (args.results / "cases.tsv").open() as stream:
        cases = {
            (r["dataset"], r["question_sha256"]): r
            for r in csv.DictReader(stream, delimiter="\t")
            if r["encoder"] == "Qwen3"
        }
    summary = {}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for (dataset, encoder), sha in CHECKSUMS.items():
        if encoder != "Qwen3":
            continue
        path = args.reference / "results" / encoder / f"{dataset}.jsonl"
        verify(path, sha)
        plans, gold = [], {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            q = row["query"]
            qid = hashlib.sha256(q.encode()).hexdigest()
            case = cases[dataset, qid]
            ranks = tuple(int(i) - 1 for i in case["selected_ranks_1based"].split(","))
            if ranks == TWO:
                continue
            docs = []
            for doc in row["retrieved_docs"]:
                title, _, body = doc["content"].partition("\n")
                docs.append(dict(title=title, text=body))
            arms = {arm: [docs[i] for i in rs] for arm, rs in [("author", TWO), ("ours", ranks)]}
            plans.append(dict(id=qid, question=q, arms=arms))
            gold[qid] = row["gold_answers"]
        answers = read_plans(args, plans)
        exact, f1 = [], []
        cost = {arm: dict(prompt_tokens=0, completion_tokens=0) for arm in ["author", "ours"]}
        for plan in plans:
            scores = {}
            for arm, docs in plan["arms"].items():
                key = digest(plan["id"], plan["question"], docs, args.model)
                reply = answers[key]
                vs_gold = [answer_metrics(reply["answer"], a) for a in gold[plan["id"]]]
                scores[arm] = {m: max(v[m] for v in vs_gold) for m in ["answer_em", "answer_f1"]}
                for k in cost[arm]:
                    cost[arm][k] += reply["usage"][k]
            exact.append(scores["ours"]["answer_em"] - scores["author"]["answer_em"])
            f1.append(scores["ours"]["answer_f1"] - scores["author"]["answer_f1"])
        n = sum(key[0] == dataset for key in cases)
        wins, losses = exact.count(1), exact.count(-1)
        summary[dataset] = dict(
            n=n,
            changed=len(plans),
            calls=2 * len(plans),
            em_gain_pp=100 * sum(exact) / n,
            f1_gain_pp=100 * sum(f1) / n,
            wins=wins,
            losses=losses,
            exact_p=exact_binary_pvalue(wins, losses),
            usage_changed_only=cost,
        )
    (args.results / "reader-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference", type=Path, default=Path("data/evaluation/g3rag-author"))
    cli.add_argument("--results", type=Path, default=Path("docs/bridge-matching/g3rag"))
    cli.add_argument("--out-dir", type=Path, default=Path("data/evaluation/g3rag-reader"))
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--workers", type=int, default=4)
    cli.set_defaults(
        model="iairlab/qwen3.8-27b",
        server_url="https://api.duckduck.cloud",
        kilo_auth_provider="itmo_lab",
        reader_max_tokens=128,
        request_timeout=45,
    )
    run(cli.parse_args())
