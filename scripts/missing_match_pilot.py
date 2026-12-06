"""Run independent retrieval and reader evaluations, keeping annotation out of search."""

import argparse
import gzip
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from factkg_e1_pilot import call_model
from hotpotqa_bm25_pilot import api_key
from hotpotqa_graph_pilot import append_jsonl, read_jsonl
from missing_match_inputs import OUT, WORK, restore_new, sentence_indexes
from source_budget_inputs import PARQUET, restore
from source_budget_pilot import (
    BM25,
    SYSTEM,
    TOKENIZER,
    archived_rows,
    dataset,
    key_for,
    read_answers,
    read_one,
)
from source_budget_search import Graph, norm, search
from tokenizers import Tokenizer

from soft_isomorphism.hotpotqa import answer_metrics, load_hotpot_split

MODES = {
    "strict": (False, False),
    "names": (True, False),
    "local": (False, True),
    "both": (True, True),
}
BUDGET = 256


def load(split):
    if split == "audit":
        ps, q, _, gold = dataset()
        with gzip.open(OUT / "audit.jsonl.gz", "rt") as f:
            ids = [json.loads(line)["qid"] for line in f]
    else:
        ps, _ = restore()
        more, q = restore_new()
        ps.update(more)
        inputs, gold_rows = load_hotpot_split(PARQUET, OUT / "split.json", "holdout")
        ids = [v.id for v in inputs]
        gold = {
            v.id: (
                [gold_rows[v.id].answer],
                {
                    (s.title, s.sent_id, s.text.strip())
                    for s in v.sentences
                    if (s.title, s.sent_id) in gold_rows[v.id].supporting_facts
                },
            )
            for v in inputs
        }
    return ps, q, ids, gold


def prepare(split):
    WORK.mkdir(parents=True, exist_ok=True)
    ps, questions, ids, gold = load(split)
    graph = Graph(ps.values(), Tokenizer.from_file(str(TOKENIZER)))
    graph.encoder.encode_many(
        {
            norm(e["relation"])
            for i in ids
            if questions[i]["valid"]
            for e in questions[i]["graph"]["edges"]
        }
    )
    bm25 = BM25(graph.keys)
    if split == "holdout":
        from source_budget_simgrag import make_retriever, retrieve_sources

        author, provenance = make_retriever(ps, graph.texts)
    rows = []
    for qid in ids:
        q = questions[qid]
        arms = {}
        for arm, (soft, local) in MODES.items():
            plan = (
                graph.plan(q["graph"], soft_labels=soft, local_relations=local)
                if q["valid"]
                else None
            )
            arms[arm] = search(graph, plan, BUDGET, "post", 64)
        arms["bm25"] = bm25.retrieve(q["question"], graph, BUDGET)
        if split == "holdout":
            result = retrieve_sources(q, author, provenance, graph.blocks, graph.tokenizer, BUDGET)
            arms["simgrag"] = dict(**result, full=bool(result["sources"]))
        labels, ref = gold[qid]
        gold_ids = [graph.texts[s] for s in sorted(ref) if s in graph.texts]
        rows.append(
            dict(
                qid=qid,
                question=q["question"],
                arms=arms,
                answers=labels,
                ref=gold_ids,
                ref_count=len(ref),
                valid=q["valid"],
            )
        )
    with gzip.open(WORK / f"{split}-plan.json.gz", "wt") as f:
        json.dump(
            {
                "blocks": graph.blocks,
                "nodes": len(graph.nodes),
                "edges": len(graph.edges),
                "rows": rows,
            },
            f,
        )
    print(
        split,
        len(ids),
        [(arm, sum(r["arms"][arm]["full"] for r in rows)) for arm in (*MODES, "bm25")],
        flush=True,
    )


def index_coverage():
    paragraphs, questions, ids, gold = load("holdout")
    raw, indexed = sentence_indexes(paragraphs)
    coverage = dict(
        index_paragraphs=len(paragraphs), raw_sentences=len(raw), indexed_sentences=len(indexed)
    )
    for name, available in (("all_gold_in_articles", raw), ("all_gold_indexed", indexed)):
        coverage[name] = sum(gold[i][1] <= available for i in ids)
    coverage["all_gold_indexed_and_valid_query"] = sum(
        questions[i]["valid"] and gold[i][1] <= indexed for i in ids
    )
    return coverage


def evaluate(split):
    with gzip.open(WORK / f"{split}-plan.json.gz", "rt") as f:
        plan = json.load(f)
    cache = {}
    empty = {}
    previous = OUT / f"{split}-decisions.json.gz"
    if previous.is_file():
        with gzip.open(previous, "rt") as file:
            for r in json.load(file)["rows"]:
                if "empty_usage" in r:
                    empty[r["qid"]] = r["empty_usage"]
                for arm in r["arms"].values():
                    if arm["sources"]:
                        cache[key_for(r["qid"], arm["sources"])] = arm["reader"]
    if split == "audit":
        cache.update(read_answers())
        cache.update(
            {r["key"]: r for r in read_jsonl(WORK.parent / "source-budget" / "wide-answers.jsonl")}
        )
        empty = {r["qid"]: r["usage"] for r in archived_rows("empty-usage")}
    path = WORK / f"{split}-reader.jsonl"
    for r in read_jsonl(path):
        if r.get("empty"):
            empty[r["qid"]] = r["usage"]
        else:
            cache[r["key"]] = r
    tasks = {}
    for row in plan["rows"]:
        qid = row["qid"]
        for arm in row["arms"].values():
            ids = arm["sources"]
            rid = key_for(qid, ids)
            if ids and rid not in cache:
                tasks[rid] = (rid, row["question"], [plan["blocks"][i] for i in ids])
        if qid not in empty:
            tasks[qid] = (qid, row["question"], None)
    key = api_key(argparse.Namespace(kilo_auth_provider="itmo_lab")) if tasks else None

    def ask(task):
        rid, q, blocks = task
        if blocks is not None:
            return read_one(task, key=key, record_invalid=True)
        _, usage, _ = call_model(
            "https://api.duckduck.cloud",
            SYSTEM,
            q + "\nSources:\n",
            1,
            model="iairlab/qwen3.8-27b",
            api_key=key,
            timeout=90,
        )
        return dict(qid=rid, empty=True, usage=usage)

    errors = []
    with ThreadPoolExecutor(5) as pool:
        futures = [pool.submit(ask, t) for t in tasks.values()]
        for future in as_completed(futures):
            try:
                r = future.result()
            except (OSError, ValueError) as exc:
                errors.append(type(exc).__name__)
                continue
            append_jsonl(path, r)
            if r.get("empty"):
                empty[r["qid"]] = r["usage"]
            else:
                cache[r["key"]] = r
    if errors:
        raise RuntimeError(f"Retry missing reader inputs: {Counter(errors)}")
    totals = {}
    decisions = []
    for row in plan["rows"]:
        qid = row["qid"]
        arms = row["arms"]
        for mode, arm in arms.items():
            ids = arm["sources"]
            pred = (
                cache[key_for(qid, ids)]
                if ids
                else dict(answer="", citations=[], usage={"total_tokens": 0})
            )
            actual = pred["usage"]["prompt_tokens"] - empty[qid]["prompt_tokens"] if ids else 0
            if actual > BUDGET:
                raise ValueError(f"{split} {qid} {mode} context exceeds budget: {actual}")
            refs = set(row["ref"])
            cites = pred["citations"]
            valid = all(type(i) is int and i in ids for i in cites)
            present = len(refs) == row["ref_count"]
            em = max(answer_metrics(pred["answer"], a)["answer_em"] for a in row["answers"])
            f1 = max(answer_metrics(pred["answer"], a)["answer_f1"] for a in row["answers"])
            arm.update(
                reader=pred,
                actual=actual,
                em=int(em),
                answer_f1=f1,
                paid=sum(u["total_tokens"] for u in pred.get("attempt_usage", [pred["usage"]])),
                ref_complete=int(present and refs <= set(ids)),
                joint=int(em and present and valid and set(cites) == refs),
            )
        comparison = {
            **arms,
            **{
                name + "_else_bm25": (arms[name] if arms[name]["full"] else arms["bm25"])
                for name in ("strict", "both")
            },
        }
        for name, record in comparison.items():
            c = totals.setdefault(name, Counter())
            for metric in ("full", "ref_complete", "em", "answer_f1", "joint", "paid", "actual"):
                c[metric] += record[metric]
            answered = bool(record["reader"]["answer"].strip())
            c["answered"] += answered
            c["nonempty_without_em"] += answered and not record["em"]
        row["empty_usage"] = empty[qid]
        decisions.append(row)
    work = {
        mode: {
            unit: sum(r["arms"][mode]["work"].get(unit, 0) for r in decisions)
            for unit in ("edges", "sources", "edges_cap", "sources_cap")
        }
        for mode in MODES
    }
    summary = dict(
        n=len(decisions), nodes=plan["nodes"], edges=plan["edges"], totals=totals, graph_reads=work
    )
    for name in ("names", "local", "both"):
        wins = sum(r["arms"][name]["joint"] > r["arms"]["strict"]["joint"] for r in decisions)
        losses = sum(r["arms"][name]["joint"] < r["arms"]["strict"]["joint"] for r in decisions)
        n = wins + losses
        p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
        summary[name + "_vs_strict"] = dict(
            wins=wins,
            losses=losses,
            p=p,
            changed=sum(
                r["arms"][name]["sources"] != r["arms"]["strict"]["sources"] for r in decisions
            ),
        )
    summary["all_reference_indexed"] = sum(len(r["ref"]) == r["ref_count"] for r in decisions)
    summary_path = OUT / f"{split}-results.json"
    if split == "holdout":
        summary["index_coverage"] = index_coverage()
        assert summary["index_coverage"]["all_gold_indexed"] == summary["all_reference_indexed"]
        returned = [r["arms"] for r in decisions if r["arms"]["both"]["sources"]]
        summary["repair_vs_simgrag"] = dict(
            returned=len(returned),
            identical_sources=sum(
                a["both"]["sources"] == a["simgrag"]["sources"] for a in returned
            ),
            identical_reader=sum(a["both"]["reader"] == a["simgrag"]["reader"] for a in returned),
        )
        if all((WORK / f"{kind}.jsonl").is_file() for kind in ("query", "context")):
            costs = {}
            for kind in ("query", "context"):
                captures = read_jsonl(WORK / f"{kind}.jsonl")
                costs[kind] = dict(
                    recorded_calls=len(captures),
                    valid=sum(r["valid"] for r in captures),
                    recorded_tokens=sum(r["usage"]["total_tokens"] for r in captures),
                    invalid_reasons=Counter(
                        (r["error"] or "empty extraction") for r in captures if not r["valid"]
                    ),
                )
            summary["extraction"] = costs
        elif summary_path.exists():
            summary["extraction"] = json.loads(summary_path.read_text())["extraction"]
    if path.exists() or not summary_path.exists():
        expenses = read_jsonl(path)
        usages = [u for r in expenses for u in r.get("attempt_usage", [r["usage"]])]
        summary["calls_new"] = len(usages)
        summary["actual_new_tokens"] = sum(u["total_tokens"] for u in usages)
    else:
        saved = json.loads(summary_path.read_text())
        for field in ("calls_new", "actual_new_tokens"):
            summary[field] = saved[field]
    (OUT / f"{split}-results.json").write_text(json.dumps(summary, indent=2) + "\n")
    used = {i for row in decisions for v in row["arms"].values() for i in v["sources"]}
    with gzip.open(OUT / f"{split}-decisions.json.gz", "wt") as f:
        json.dump(
            dict(rows=decisions, sources={i: plan["blocks"][i] for i in sorted(used)}),
            f,
            separators=(",", ":"),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("prepare", "evaluate"))
    cli.add_argument("split", choices=("audit", "holdout"))
    args = cli.parse_args()
    {"prepare": prepare, "evaluate": evaluate}[args.step](args.split)
