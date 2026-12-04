"""Freeze and evaluate a title-grounded comparison-role matcher on unseen HotpotQA inputs."""

import argparse
import csv
import hashlib
import json
import time
import urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from factkg_e1_pilot import call_model
from factkg_e4_experiment import OnnxRelationEncoder
from hotpotqa_compare import exact_binary_pvalue
from hotpotqa_conditional_matching import longest_pair, text_pair
from hotpotqa_evidence_slots import literal_mentions, opening_and_semantic
from hotpotqa_graph_aware_extract import grouped_paragraphs
from hotpotqa_graph_pilot import append_jsonl, auth_key, read_jsonl
from hotpotqa_relation_holdout import read_plans
from hotpotqa_structured_pilot import evidence_from_match
from hotpotqa_two_object_pilot import digest, norm, rank_article_sentences

from soft_isomorphism.hotpotqa import answer_metrics, load_hotpot_split, supporting_metrics

DATA = Path("data/hotpotqa")
TRAIN = [DATA / f"train-{i}.parquet" for i in range(2)]
SPLIT = Path("configs/splits/hotpotqa-role-matching.json")
ARMS = ("longest", "direct", "roles")
PROMPTS = {
    "direct": (
        "Given a comparison question and a numbered list of candidate article titles, "
        "select the two articles about the entities the question compares. Return JSON "
        'of the form {"pair":[1,2]} with their integer IDs. Use an empty list if unknown.'
    ),
    "roles": (
        "Build a small graph centered on the comparison in the question. For EVERY candidate "
        "article, label its edge to that comparison as target (one of the two objects being "
        "compared on the same property), context (a related entity mentioned to describe "
        "a target), or other (incidental words, a misleading substring, or irrelevant title). "
        'Return JSON of the form {"edges":[{"id":1,"role":"target"},'
        '{"id":2,"role":"context"}]}. Use target only when supported by the question.'
    ),
}


def disjoint_count(mentions):
    end = -1
    count = 0
    for start, stop, _, _ in sorted(mentions, key=lambda mention: mention[1]):
        if start >= end:
            end = stop
            count += 1
    return count


def freeze():
    import pyarrow.parquet as pq

    valid = pq.read_table(DATA / "validation.parquet", columns=["id", "question"]).to_pylist()
    ids = {row["id"] for row in valid}
    questions = {norm(row["question"]) for row in valid}
    counts = Counter()
    eligible = []
    for path in TRAIN:
        for batch in pq.ParquetFile(path).iter_batches(
            columns=["id", "question", "type", "context.title"], batch_size=1024
        ):
            for row in batch.to_pylist():
                if row["type"] != "comparison":
                    continue
                counts["train_comparison"] += 1
                q = norm(row["question"])
                if row["id"] in ids or q in questions:
                    continue
                ids.add(row["id"])
                questions.add(q)
                counts["unique_new_comparison"] += 1
                mentions = literal_mentions(q, dict.fromkeys(row["context"]["title"]))
                if disjoint_count(mentions) >= 3:
                    eligible.append(row["id"])
    eligible.sort(key=lambda i: hashlib.sha256(("roles-v1/" + i).encode()).hexdigest())
    manifest = dict(counts=counts, eligible=len(eligible), roles=eligible[:120])
    serialized = json.dumps(manifest, indent=2) + "\n"
    if SPLIT.exists() and SPLIT.read_text() != serialized:
        raise ValueError("Selection differs from the frozen manifest")
    SPLIT.write_text(serialized)
    print(f"{dict(counts)}, eligible={len(eligible)}, selected={len(manifest['roles'])}")
    return eligible


def candidates(example):
    return literal_mentions(example.question, grouped_paragraphs(example))


def parse_pair(arm, raw, mentions):
    try:
        data = json.loads(raw)
        if arm == "direct":
            pair = data["pair"]
        else:
            edges = data["edges"]
            if not isinstance(edges, list) or len(edges) != len(mentions):
                return []
            labels = {}
            for edge in edges:
                idx, role = edge["id"], edge["role"]
                if type(idx) is not int or role not in ("target", "context", "other"):
                    return []
                labels[idx] = role
            if set(labels) != set(range(1, len(mentions) + 1)):
                return []
            pair = [idx for idx, role in labels.items() if role == "target"]
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(i) is not int or not 1 <= i <= len(mentions) for i in pair)
        ):
            return []
        left, right = (mentions[i - 1] for i in sorted(pair))
        if left[1] > right[0]:
            return []
        return [(left[2], left[3]), (right[2], right[3])]
    except (ValueError, KeyError, TypeError):
        return []


def model_pairs(args, examples):
    cache = args.out_dir / "pairs.jsonl"
    rows = {r["key"]: r for r in read_jsonl(cache)}
    work = {}
    selected = {}
    for e in examples:
        names = [entry[3] for entry in candidates(e)]
        user = json.dumps(
            dict(question=e.question, titles=dict(enumerate(names, 1))), ensure_ascii=False
        )
        for arm, prompt in PROMPTS.items():
            key = hashlib.sha256(json.dumps([args.model, prompt, user, 384]).encode()).hexdigest()
            selected[e.id, arm] = key
            if key not in rows:
                work[key] = (e.id, arm, user)
    if work and not args.fetch:
        raise ValueError(f"{len(work)} missing pair selections")
    if work:
        token = auth_key(args)

        def request(key):
            qid, arm, user = work[key]
            for attempt in range(3):
                try:
                    raw, usage, seconds = call_model(
                        args.server_url,
                        PROMPTS[arm],
                        user,
                        384,
                        model=args.model,
                        api_key=token,
                        json_mode="object",
                        timeout=args.request_timeout,
                    )
                    return dict(key=key, id=qid, arm=arm, raw=raw, usage=usage, seconds=seconds)
                except (TimeoutError, urllib.error.URLError) as exc:
                    if attempt == 2 or (
                        isinstance(exc, urllib.error.HTTPError)
                        and exc.code < 500
                        and exc.code != 429
                    ):
                        raise
                    time.sleep(2**attempt)

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            pending = [executor.submit(request, key) for key in work]
            try:
                for n, future in enumerate(as_completed(pending), 1):
                    r = future.result()
                    append_jsonl(cache, r)
                    rows[r["key"]] = r
                    if n % 25 == 0 or n == len(work):
                        print(f"pairs: {n}/{len(work)}", flush=True)
            finally:
                for future in pending:
                    future.cancel()
    return {entry: rows[key] for entry, key in selected.items()}


def plan(example, replies, encoder):
    paragraphs = grouped_paragraphs(example)
    mentions = candidates(example)
    if disjoint_count(mentions) < 3:
        raise ValueError(f"Fewer than three disjoint mentions: {example.id}")
    lexical = longest_pair(mentions)
    if lexical:
        base = lexical, None
    else:
        text_titles, mask = text_pair(example, paragraphs)
        base = [(t, t) for t in text_titles], mask
    previous, _ = evidence_from_match(example, [], 5)
    available = {(s.title, s.sent_id): asdict(s) for s in example.sentences}
    arms, titles, matched = {}, {}, {}
    for arm in ARMS:
        proposal = (
            lexical
            if arm == "longest"
            else parse_pair(arm, replies[example.id, arm]["raw"], mentions)
        )
        anchors, mask = (proposal, None) if proposal else base
        matched[arm] = bool(proposal)
        titles[arm] = [t for _, t in anchors]
        _, ranked = rank_article_sentences(
            example.question, anchors, [], paragraphs, encoder, mask_labels=mask
        )
        order = opening_and_semantic(ranked, previous)
        if len(set(order)) != 5 or len(order) != 5:
            raise ValueError(f"Invalid evidence budget for {example.id}")
        arms[arm] = [available[k] for k in order]
    return dict(
        id=example.id,
        question=example.question,
        arms=arms,
        matched=matched,
        titles=titles,
        mentions=mentions,
    )


def run(args):
    import pyarrow as pa
    import pyarrow.parquet as pq

    ids = json.loads(args.split.read_text())["roles"]
    args.out_dir.mkdir(exist_ok=True, parents=True)
    subset = args.out_dir / "subset.parquet"
    pq.write_table(
        pa.concat_tables([pq.read_table(p, filters=[("id", "in", ids)]) for p in TRAIN]), subset
    )
    examples, gold = load_hotpot_split(subset, args.split, "roles")
    replies = model_pairs(args, examples)
    encoder = OnnxRelationEncoder()
    plans = [plan(e, replies, encoder) for e in examples]
    (args.out_dir / "plans.jsonl").write_text("".join(json.dumps(r) + "\n" for r in plans))
    predictions = read_plans(args, plans)
    rows = []
    for plan_row in plans:
        qid = plan_row["id"]
        annotation = gold[qid]
        correct = {t for t, _ in annotation.supporting_facts}
        matched_gold = [m for m in plan_row["mentions"] if m[3] in correct]
        reachable = len(correct) == 2 and disjoint_count(matched_gold) == 2
        for arm, evidence in plan_row["arms"].items():
            guess = predictions[digest(qid, plan_row["question"], evidence, args.model)]
            found = {(s["title"], s["sent_id"]) for s in evidence}
            rows.append(
                dict(
                    id=qid,
                    arm=arm,
                    selected=json.dumps(plan_row["titles"][arm], ensure_ascii=False),
                    fallback=int(not plan_row["matched"][arm]),
                    literal_gold_pair=int(reachable),
                    pair=int(set(plan_row["titles"][arm]) == correct),
                    both=int(
                        len(correct) == 2
                        and {t for t, _ in found & annotation.supporting_facts} == correct
                    ),
                    support_f1=supporting_metrics(found, annotation.supporting_facts)["support_f1"],
                    **answer_metrics(guess["answer"], annotation.answer),
                    selector_tokens=0
                    if arm == "longest"
                    else replies[qid, arm]["usage"]["total_tokens"],
                    reader_tokens=guess["usage"]["total_tokens"],
                )
            )
    with (args.out_dir / "cases.tsv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    arms = {a: [r for r in rows if r["arm"] == a] for a in ARMS}
    summary = {
        a: {
            k: (mean if k in ("support_f1", "answer_f1") else sum)(r[k] for r in records)
            for k in (
                "pair",
                "both",
                "answer_em",
                "support_f1",
                "answer_f1",
                "selector_tokens",
                "reader_tokens",
                "fallback",
            )
        }
        for a, records in arms.items()
    }
    for method, control in (("roles", "longest"), ("roles", "direct"), ("direct", "longest")):
        delta = [a["pair"] - b["pair"] for a, b in zip(arms[method], arms[control], strict=True)]
        wins, losses = delta.count(1), delta.count(-1)
        summary[f"{method}_vs_{control}"] = dict(
            wins=wins, losses=losses, ties=delta.count(0), p=exact_binary_pvalue(wins, losses)
        )
    summary["n"] = len(examples)
    summary["literal_gold_pairs"] = sum(r["literal_gold_pair"] for r in arms["longest"])
    summary["unique_reader_inputs"] = len(
        {digest(r["id"], r["question"], ev, args.model) for r in plans for ev in r["arms"].values()}
    )
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("data/evaluation/hotpotqa-role-matching")
    )
    parser.set_defaults(
        model="iairlab/qwen3.8-27b",
        server_url="https://api.duckduck.cloud",
        kilo_auth_provider="itmo_lab",
        request_timeout=45,
        reader_max_tokens=128,
    )
    opts = parser.parse_args()
    if opts.freeze:
        freeze()
    else:
        run(opts)
