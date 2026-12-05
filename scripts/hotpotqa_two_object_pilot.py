"""Factorial development pilot of sentence access and joint two-object coverage."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from factkg_e4_experiment import OnnxRelationEncoder
from hotpotqa_compare import bootstrap_interval, direction_counts, read_rows, sign_flip_pvalue
from hotpotqa_graph_aware_extract import grouped_paragraphs
from hotpotqa_graph_pilot import append_jsonl, auth_key, digest_paragraph, read_jsonl
from hotpotqa_structured_pilot import read_evidence

from soft_isomorphism.hotpotqa import answer_metrics, load_hotpot_split, supporting_metrics

ROOT = Path("data/evaluation")
PREVIOUS = ROOT / "missed-support-dev60"
GRAPHS = ROOT / "hotpotqa-feasibility-20-graph"
FROZEN = ROOT / "hotpotqa-confirmation-180-graph-aware"
ARMS = ("previous", "neither", "sentences", "joint", "both", "opening")
METRICS = ("both_sources", "support_f1", "answer_f1", "answer_em")


def norm(value):
    return " ".join(value.casefold().split())


def stem(name):
    return re.sub(r"\s+\([^()]+\)$", "", norm(name))


def anchor_pair(question, graph, paragraphs, selected):
    labels = {n["id"]: norm(n["label"]) for n in graph["nodes"]}
    anchored = {}
    for node, label in labels.items():
        if label == "?" or not re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", norm(question)):
            continue
        exact = [t for t in paragraphs if norm(t) == label]
        candidates = exact or [t for t in paragraphs if stem(t) == stem(label)]
        if len(candidates) == 1 and candidates[0] in selected:
            anchored[node] = candidates[0]
    groups = defaultdict(set)
    for edge in graph["edges"]:
        for end, other in (("source", "target"), ("target", "source")):
            node = edge[end]
            if node in anchored and node != edge[other]:
                sig = edge[other], end, norm(edge["relation"]), edge["polarity"]
                groups[sig].add(node)
    pairs = defaultdict(set)
    for (_, _, relation, _), nodes in groups.items():
        if len(nodes) > 2:
            return None
        if len(nodes) == 2:
            a, b = sorted(nodes)
            if anchored[a] != anchored[b]:
                pairs[a, b].add(relation)
    if len(pairs) != 1:
        return None
    ((nodes, relations),) = pairs.items()
    return [(labels[n], anchored[n]) for n in nodes], sorted(relations)


def reserve(previous, proposed):
    """Protect up to two identities, keeping the relative order of surviving sentences."""
    keys = [(r["title"], r["sent_id"]) for r in previous]
    protected = set(proposed)
    available = len(keys) - len(protected)
    kept = set(k for k in keys if k in protected)
    kept.update([k for k in keys if k not in protected][:available])
    return [k for k in keys if k in kept] + [k for k in proposed if k not in kept]


def choose(ranked, joint):
    if not joint:
        return ranked[:2]
    selected = []
    used_titles = set()
    for k in ranked:
        if k[0] not in used_titles:
            selected.append(k)
            used_titles.add(k[0])
        if len(selected) == 2:
            break
    return (selected + [k for k in ranked if k not in selected])[:2]


def rank_article_sentences(question, anchors, relations, paragraphs, encoder, *, mask_labels=None):
    residual = norm(question)
    if mask_labels is None:
        mask_labels = [label for label, _ in anchors]
    for label in sorted(mask_labels, key=len, reverse=True):
        residual = re.sub(r"(?<!\w)" + re.escape(label) + r"(?!\w)", " ", residual)
    target = " ".join((" ".join(relations) + " " + residual).split())
    texts = {(title, i): text for _, title in anchors for i, text in enumerate(paragraphs[title])}
    encoder.encode_many({target, *texts.values()})
    ranked = sorted(texts, key=lambda k: (-encoder.similarity(target, texts[k]), k[1], k[0]))
    return target, ranked


def plan(example, previous, graph, selected, contexts, encoder):
    paragraphs = grouped_paragraphs(example)
    match = anchor_pair(example.question, graph, paragraphs, selected)
    arms = dict.fromkeys(ARMS, previous)
    if not match:
        return dict(id=example.id, question=example.question, anchors=[], arms=arms)
    anchors, relations = match
    target, ranked = rank_article_sentences(
        example.question, anchors, relations, paragraphs, encoder
    )
    evidence = {(s.title, s.sent_id): asdict(s) for s in example.sentences}
    narrow = set()
    for label, title in anchors:
        ctx = contexts[digest_paragraph(title, paragraphs[title])]
        if ctx["valid"]:
            for tr in ctx["triples"]:
                if any(norm(tr[end]) in {label, norm(title)} for end in ("source", "target")):
                    narrow.add((title, tr["sent_id"]))
    opening = [(t, 0) for _, t in anchors]
    arms["opening"] = [evidence[k] for k in reserve(previous, opening)]
    for arm, full, joint in (
        ("neither", False, False),
        ("sentences", True, False),
        ("joint", False, True),
        ("both", True, True),
    ):
        candidates = [k for k in ranked if full or k in narrow]
        arms[arm] = [evidence[k] for k in reserve(previous, choose(candidates, joint))]
    return dict(
        id=example.id,
        question=example.question,
        anchors=anchors,
        relations=relations,
        target=target,
        arms=arms,
    )


def digest(qid, question, evidence, model):
    payload = json.dumps([qid, question, evidence, model], sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def summarize(rows):
    means = {
        arm: {k: mean(r["scores"][arm][k] for r in rows) for k in METRICS}
        for arm in (*ARMS, "bm25")
    }
    contrasts = {}
    for control in ("previous", "sentences", "joint", "opening", "interaction", "bm25"):
        contrasts[control] = {}
        for metric in METRICS:
            deltas = []
            for row in rows:
                s = row["scores"]
                delta = s["both"][metric]
                if control == "interaction":
                    delta += s["neither"][metric] - s["sentences"][metric] - s["joint"][metric]
                else:
                    delta -= s[control][metric]
                deltas.append(round(delta, 12))
            contrasts[control][metric] = dict(
                delta=mean(deltas), **direction_counts(deltas), p=sign_flip_pvalue(deltas)
            )
    diffs = [r["scores"]["both"]["answer_f1"] - r["scores"]["previous"]["answer_f1"] for r in rows]
    return dict(
        count=len(rows),
        means=means,
        contrasts=contrasts,
        answer_delta_ci95=bootstrap_interval(diffs),
    )


def run(args):
    examples, gold = load_hotpot_split(
        Path("data/hotpotqa/validation.parquet"),
        Path("configs/splits/hotpotqa-e1.json"),
        "development",
        120,
        80,
    )
    prev = read_rows(PREVIOUS / "title-retrieval.jsonl")
    titles = read_rows(PREVIOUS / "title-check.jsonl")
    queries = read_rows(GRAPHS / "query-extractions.jsonl")
    contexts = {
        r["digest"]: r
        for p in (GRAPHS / "context-extractions.jsonl", PREVIOUS / "title-contexts.jsonl")
        for r in read_jsonl(p)
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    encoder = OnnxRelationEncoder()
    plans = [
        plan(
            e,
            prev[e.id]["soft_evidence"],
            queries[e.id]["graph"],
            titles[e.id]["selected"]["soft"],
            contexts,
            encoder,
        )
        for e in examples
    ]
    print(f"Applicable: {sum(bool(r['anchors']) for r in plans)}/{len(plans)}", flush=True)
    frozen_predictions = read_rows(FROZEN / "structured-predictions.jsonl")
    bm25_dir = ROOT / "hotpotqa-confirmation-180-b1"
    bm25 = read_rows(bm25_dir / "bm25-retrieval.jsonl")
    bm25_predictions = read_rows(bm25_dir / "bm25-predictions.jsonl")
    answers = {}
    for e in examples:
        p = frozen_predictions[e.id]
        answers[digest(e.id, e.question, prev[e.id]["original_evidence"], p["model"])] = p["answer"]
    # The saved lexical control uses the same reader and no graph extraction.
    # Preserve its original evidence order and strip the retrieval-only BM25 score.
    for r in plans:
        qid = r["id"]
        ev = [{k: s[k] for k in ("title", "sent_id", "text")} for s in bm25[qid]["evidence"]]
        pred = bm25_predictions[qid]
        if bm25[qid]["question"] != r["question"] or pred["model"] != args.model:
            raise ValueError(f"Different BM25 control inputs for {qid}")
        r["arms"]["bm25"] = ev
        answers[digest(qid, r["question"], ev, args.model)] = pred["answer"]
    (args.out_dir / "plans.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in plans)
    )
    cache = args.out_dir / "reader.jsonl"
    for path in (PREVIOUS / "title-answers.jsonl", cache):
        for r in read_jsonl(path):
            answers[digest(r["id"], r["question"], r["evidence"], r["model"])] = r["answer"]
    results = []
    for r in plans:
        scored, predicted = {}, {}
        qid, question = r["id"], r["question"]
        for arm, ev in r["arms"].items():
            identifier = digest(qid, question, ev, args.model)
            if identifier not in answers:
                if not args.read_missing:
                    raise ValueError("Missing reader input. Use --read-missing to query Qwen.")
                answer, usage, seconds = read_evidence(args, auth_key(args), question, ev)
                append_jsonl(
                    cache,
                    dict(
                        id=qid,
                        question=question,
                        evidence=ev,
                        model=args.model,
                        answer=answer,
                        usage=usage,
                        seconds=seconds,
                    ),
                )
                answers[identifier] = answer
                print(f"Reader {qid} {arm}", flush=True)
            facts = gold[qid].supporting_facts
            selected = {(x["title"], x["sent_id"]) for x in ev}
            supported = {t for t, _ in facts & selected}
            gold_titles = {t for t, _ in facts}
            if len(gold_titles) != 2:
                raise ValueError(f"Expected two annotated supporting articles for {qid}")
            predicted[arm] = answers[identifier]
            scored[arm] = dict(
                both_sources=int(supported == gold_titles),
                support_f1=supporting_metrics(selected, facts)["support_f1"],
                **answer_metrics(predicted[arm], gold[qid].answer),
            )
        results.append(dict(id=qid, eligible=bool(r["anchors"]), answers=predicted, scores=scored))
    calls = read_jsonl(cache)
    eligible = [r for r in results if r["eligible"]]
    summary = dict(
        all=summarize(results),
        eligible=summarize(eligible) if eligible else None,
        extraction_calls=0,
        reader_calls=len(calls),
        reader_tokens=sum(r["usage"]["total_tokens"] for r in calls),
    )
    (args.out_dir / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({arm: stats for arm, stats in summary["all"]["means"].items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "two-object-dev120")
    parser.add_argument("--read-missing", action="store_true")
    parser.set_defaults(
        server_url="https://api.duckduck.cloud",
        model="iairlab/qwen3.8-27b",
        kilo_auth_provider="itmo_lab",
        reader_max_tokens=128,
    )
    run(parser.parse_args())
