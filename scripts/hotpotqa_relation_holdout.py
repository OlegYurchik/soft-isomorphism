"""Fresh stratified paired test of predicate-to-predicate evidence matching."""

import argparse
import csv
import json
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from factkg_e4_experiment import OnnxRelationEncoder
from hotpotqa_compare import exact_binary_pvalue
from hotpotqa_graph_aware_extract import grouped_paragraphs
from hotpotqa_graph_pilot import append_jsonl, auth_key, digest_paragraph, extract_task, read_jsonl
from hotpotqa_structured_pilot import evidence_from_match, read_evidence
from hotpotqa_two_object_pilot import anchor_pair, digest, norm, plan, reserve

from soft_isomorphism.hotpotqa import answer_metrics, load_hotpot_split, supporting_metrics

PARQUET = Path("data/hotpotqa/validation.parquet")
SPLIT = Path("configs/splits/hotpotqa-relation-holdout.json")
GROUPS = ("opening", "later")
ARMS = ("bm25", "opening", "joint", "wide", "predicate")


def extract_batch(args, path, tasks):
    rows = {r.get("id", r.get("digest")): r for r in read_jsonl(path)}
    missing = {i: task for i, task in tasks.items() if i not in rows}
    if missing:
        if not args.fetch:
            raise ValueError(f"{len(missing)} missing extractions in {path}")
        key = auth_key(args)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            pending = {
                executor.submit(extract_task, args, key, task): i for i, task in missing.items()
            }
            try:
                for n, future in enumerate(as_completed(pending), 1):
                    _, row = future.result()
                    append_jsonl(path, row)
                    rows[pending[future]] = row
                    if n % 20 == 0 or n == len(pending):
                        print(f"{path.stem}: {n}/{len(pending)}", flush=True)
            finally:
                for future in pending:
                    future.cancel()
    return rows


def load_data():
    examples, gold, groups = [], {}, {}
    for group in GROUPS:
        inputs, labels = load_hotpot_split(PARQUET, SPLIT, group)
        examples.extend(inputs)
        gold.update(labels)
        groups.update({e.id: group for e in inputs})
    if len(examples) != 160 or len(groups) != 160:
        raise ValueError("Invalid frozen split")
    return sorted(examples, key=lambda e: e.id), gold, groups


def graphs(args, examples):
    tasks = {e.id: ("query", e.id, e.question, None) for e in examples}
    queries = extract_batch(args, args.out_dir / "queries.jsonl", tasks)
    tasks = {}
    for e in examples:
        paragraphs = grouped_paragraphs(e)
        graph = queries[e.id]["graph"]
        match = anchor_pair(e.question, graph, paragraphs, paragraphs)
        if match:
            for _, title in match[0]:
                texts = paragraphs[title]
                identifier = digest_paragraph(title, texts)
                tasks[identifier] = ("context", identifier, title, texts)
    contexts = extract_batch(args, args.out_dir / "articles.jsonl", tasks)
    return queries, contexts


def directed(relation, end):
    return norm(relation) if end == "source" else "inverse of " + norm(relation)


def shared_relations(graph, anchors):
    labels = {n["id"]: norm(n["label"]) for n in graph["nodes"]}
    incident = {}
    for label, _ in anchors:
        edges = set()
        for edge in graph["edges"]:
            for end, other in (("source", "target"), ("target", "source")):
                if labels[edge[end]] == label and edge[end] != edge[other]:
                    edges.add((edge[other], end, norm(edge["relation"]), edge["polarity"]))
        incident[label] = edges
    shared = set.intersection(*incident.values())
    return sorted({(directed(relation, end), sign) for _, end, relation, sign in shared})


def predicate_witness(label, title, triples, predicates, target, texts, encoder):
    candidates = []
    for tr in triples:
        for end in ("source", "target"):
            if norm(tr[end]) in {label, norm(title)}:
                for query, sign in predicates:
                    if sign == tr["polarity"]:
                        candidates.append((tr["sent_id"], query, directed(tr["relation"], end)))
    if not candidates:
        return None
    encoder.encode_many({v for _, q, p in candidates for v in (q, p)})
    scored = [
        (encoder.similarity(q, p), encoder.similarity(target, texts[i]), -i, q, p)
        for i, q, p in candidates
    ]
    score, _, neg_id, query, predicate = max(scored)
    return dict(
        title=title,
        sent_id=-neg_id,
        query=query,
        predicate=predicate,
        score=score,
        candidate_sentences=sorted({i for i, _, _ in candidates}),
    )


def make_plan(e, graph, contexts, encoder):
    paragraphs = grouped_paragraphs(e)
    previous, _ = evidence_from_match(e, [], 5)
    common = plan(e, previous, graph, paragraphs, contexts, encoder)
    anchors = common["anchors"]
    arms = dict(
        bm25=previous,
        opening=common["arms"]["opening"],
        joint=common["arms"]["joint"],
        wide=common["arms"]["both"],
        predicate=previous,
    )
    witnesses = []
    if anchors:
        predicates = shared_relations(graph, anchors)
        for label, title in anchors:
            texts = paragraphs[title]
            row = contexts[digest_paragraph(title, texts)]
            witness = predicate_witness(
                label, title, row["triples"], predicates, common["target"], texts, encoder
            )
            if witness is not None:
                witnesses.append(witness)
        order = reserve(previous, [(w["title"], w["sent_id"]) for w in witnesses])
        available = {(s.title, s.sent_id): asdict(s) for s in e.sentences}
        arms["predicate"] = [available[k] for k in order]
    return dict(id=e.id, question=e.question, anchors=anchors, witnesses=witnesses, arms=arms)


def read_with_retry(args, key, question, evidence):
    for attempt in range(3):
        try:
            return read_evidence(args, key, question, evidence)
        except (ConnectionError, TimeoutError, urllib.error.URLError) as exc:
            if attempt == 2 or (
                isinstance(exc, urllib.error.HTTPError) and exc.code < 500 and exc.code != 429
            ):
                raise
            time.sleep(2**attempt)


def read_plans(args, plans):
    path = args.out_dir / "reader.jsonl"
    answers = {r["digest"]: r for r in read_jsonl(path)}
    work = {}
    for r in plans:
        for ev in r["arms"].values():
            fingerprint = digest(r["id"], r["question"], ev, args.model)
            if fingerprint not in answers:
                work[fingerprint] = r["id"], r["question"], ev
    if not work:
        return answers
    if not args.fetch:
        raise ValueError(f"{len(work)} missing reader inputs")
    key = auth_key(args)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {
            executor.submit(read_with_retry, args, key, question, ev): fingerprint
            for fingerprint, (_, question, ev) in work.items()
        }
        try:
            for n, future in enumerate(as_completed(pending), 1):
                fingerprint = pending[future]
                answer, usage, seconds = future.result()
                row = dict(
                    id=work[fingerprint][0],
                    digest=fingerprint,
                    model=args.model,
                    answer=answer,
                    usage=usage,
                    seconds=seconds,
                )
                append_jsonl(path, row)
                answers[fingerprint] = row
                if n % 25 == 0 or n == len(work):
                    print(f"reader: {n}/{len(work)}", flush=True)
        finally:
            for future in pending:
                future.cancel()
    return answers


def summarize(rows):
    stats = {}
    for arm in ARMS:
        values = [r["scores"][arm] for r in rows]
        stats[arm] = dict(
            both=sum(v["both"] for v in values),
            exact=sum(v["answer_em"] for v in values),
            support_f1=mean(v["support_f1"] for v in values),
            answer_f1=mean(v["answer_f1"] for v in values),
        )
    pairs = {}
    for control in ("opening", "joint"):
        deltas = [r["scores"]["predicate"]["both"] - r["scores"][control]["both"] for r in rows]
        wins, losses = deltas.count(1), deltas.count(-1)
        pairs[control] = dict(
            wins=wins,
            losses=losses,
            ties=deltas.count(0),
            exact_p=exact_binary_pvalue(wins, losses),
        )
    return dict(n=len(rows), eligible=sum(r["eligible"] for r in rows), arms=stats, pairs=pairs)


def late_article_counts(plans, gold, groups, examples, contexts):
    counts = dict(
        total=0, anchored=0, valid_graph=0, gold_in_graph=0, gold_in_candidates=0, reserved_gold=0
    )
    for r, example in zip(plans, examples, strict=True):
        if r["id"] != example.id:
            raise ValueError("Mismatched example in late-article audit")
        if groups[r["id"]] != "later":
            continue
        facts = gold[r["id"]].supporting_facts
        anchored = {title for _, title in r["anchors"]}
        paragraphs = grouped_paragraphs(example)
        witnesses = {w["title"]: w for w in r["witnesses"]}
        for title in {t for t, _ in facts if (t, 0) not in facts}:
            ids = {i for t, i in facts if t == title}
            witness = witnesses.get(title)
            counts["total"] += 1
            if title not in anchored:
                continue
            counts["anchored"] += 1
            ctx = contexts[digest_paragraph(title, paragraphs[title])]
            counts["valid_graph"] += ctx["valid"]
            counts["gold_in_graph"] += any(tr["sent_id"] in ids for tr in ctx["triples"])
            if witness is not None:
                counts["gold_in_candidates"] += bool(
                    ids.intersection(witness["candidate_sentences"])
                )
                counts["reserved_gold"] += witness["sent_id"] in ids
    return counts


def export_cases(path, rows):
    metrics = ("both", "support_f1", "answer_em", "answer_f1")
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "group", "eligible", *(f"{a}.{m}" for a in ARMS for m in metrics)])
        for r in rows:
            writer.writerow(
                [
                    r["id"],
                    r["group"],
                    int(r["eligible"]),
                    *(r["scores"][a][m] for a in ARMS for m in metrics),
                ]
            )


def evaluate(args, examples, gold, groups, queries, contexts):
    encoder = OnnxRelationEncoder()
    plans = [make_plan(e, queries[e.id]["graph"], contexts, encoder) for e in examples]
    (args.out_dir / "plans.jsonl").write_text("".join(json.dumps(r) + "\n" for r in plans))
    answers = read_plans(args, plans)
    scored = []
    for r in plans:
        qid = r["id"]
        g = gold[qid]
        titles = {t for t, _ in g.supporting_facts}
        opening = all((t, 0) in g.supporting_facts for t in titles)
        if len(titles) != 2 or opening != (groups[qid] == "opening"):
            raise ValueError(f"Incorrect frozen stratum for {qid}")
        values = {}
        for arm, ev in r["arms"].items():
            selected = {(s["title"], s["sent_id"]) for s in ev}
            if len(ev) != 5 or len(selected) != 5:
                raise ValueError(f"Wrong evidence budget for {qid} {arm}")
            found = {t for t, _ in selected & g.supporting_facts}
            answer = answers[digest(qid, r["question"], ev, args.model)]["answer"]
            values[arm] = dict(
                both=int(found == titles),
                answer=answer,
                support_f1=supporting_metrics(selected, g.supporting_facts)["support_f1"],
                **answer_metrics(answer, g.answer),
            )
        scored.append(dict(id=qid, group=groups[qid], eligible=bool(r["anchors"]), scores=values))
    (args.out_dir / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in scored))
    summary = {k: summarize([r for r in scored if r["group"] == k]) for k in GROUPS}
    summary["all"] = summarize(scored)
    summary["coverage_criterion_met"] = all(
        p["wins"] > p["losses"] and p["exact_p"] < 0.05 for p in summary["later"]["pairs"].values()
    )
    all_arms = summary["all"]["arms"]
    summary["answer_criterion_met"] = all(
        all_arms["predicate"]["answer_f1"] >= all_arms[c]["answer_f1"] for c in ("opening", "joint")
    )
    summary["late_articles"] = late_article_counts(plans, gold, groups, examples, contexts)
    export_cases(args.out_dir / "cases.tsv", scored)
    summary["cost"] = {}
    for name in ("queries", "articles", "reader"):
        records = read_jsonl(args.out_dir / f"{name}.jsonl")
        summary["cost"][name] = dict(
            completions=len(records),
            tokens=sum(r["usage"]["total_tokens"] for r in records),
            usable=sum(r["valid"] if "valid" in r else bool(r["answer"]) for r in records),
        )
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def run(args):
    examples, gold, groups = load_data()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    queries, contexts = graphs(args, examples)
    if args.graphs_only:
        print(f"Cached {len(queries)} query graphs and {len(contexts)} article graphs.", flush=True)
        return
    evaluate(args, examples, gold, groups, queries, contexts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/evaluation/relation-holdout"))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--graphs-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.set_defaults(
        server_url="https://api.duckduck.cloud",
        model="iairlab/qwen3.8-27b",
        kilo_auth_provider="itmo_lab",
        query_max_tokens=512,
        context_max_tokens=1536,
        reader_max_tokens=128,
        request_timeout=45,
    )
    run(parser.parse_args())
