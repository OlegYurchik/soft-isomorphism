"""Audit where the two-article retriever loses evidence at a fixed five-sentence budget."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from factkg_e4_experiment import OnnxRelationEncoder
from hotpotqa_graph_aware_extract import grouped_paragraphs
from hotpotqa_graph_pilot import read_jsonl
from hotpotqa_relation_holdout import GROUPS, load_data
from hotpotqa_two_object_pilot import anchor_pair, norm, rank_article_sentences, reserve, stem

from soft_isomorphism.hotpotqa import bm25_sentences, supporting_metrics

METHODS = ("semantic", "opening", "lexical")


def reserve_per_title(order, limit, previous):
    counts = Counter()
    protected = []
    for title, index in order:
        if counts[title] < limit:
            protected.append((title, index))
            counts[title] += 1
    return reserve(previous, protected)


def evidence_keys(rows):
    return [(s["title"], s["sent_id"]) for s in rows]


def opening_and_semantic(order, previous):
    protected = {k for k in order if k[1] == 0}
    extra_titles = set()
    for key in order:
        title, index = key
        if index != 0 and title not in extra_titles:
            protected.add(key)
            extra_titles.add(title)
    return reserve(previous, [k for k in order if k in protected])


def literal_mentions(question, paragraphs):
    bases = Counter(stem(title) for title in paragraphs)
    candidates = []
    for title in paragraphs:
        names = [norm(title)]
        if bases[stem(title)] == 1 and stem(title) != norm(title):
            names.append(stem(title))
        for name in names:
            hit = re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", norm(question))
            if hit:
                candidates.append((hit.start(), hit.end(), name, title))
                break
    candidates.sort()
    return candidates


def literal_pair(question, paragraphs):
    candidates = literal_mentions(question, paragraphs)
    if len(candidates) != 2 or candidates[0][1] > candidates[1][0]:
        return []
    return [(name, title) for _, _, name, title in candidates]


def proposals(example, frozen, graph, encoder):
    previous = frozen["arms"]["bm25"]
    paragraphs = grouped_paragraphs(example)
    match = anchor_pair(example.question, graph, paragraphs, paragraphs)
    orders = dict(semantic=[], opening=[], lexical=[])
    if match:
        anchors, relations = match
        if [list(pair) for pair in anchors] != frozen["anchors"]:
            raise ValueError(f"Different anchor pair for {example.id}")
        titles = {t for _, t in anchors}
        _, orders["semantic"] = rank_article_sentences(
            example.question, anchors, relations, paragraphs, encoder
        )
        orders["opening"] = sorted(orders["semantic"], key=lambda k: (k[1], k[0]))
        orders["lexical"] = [
            (s.title, s.sent_id)
            for s, _ in bm25_sentences(example, len(example.sentences))
            if s.title in titles
        ]
    elif frozen["anchors"]:
        raise ValueError(f"Missing anchor pair for {example.id}")
    arms = {
        f"{method}{limit}": reserve_per_title(orders[method], limit, previous)
        for method in METHODS
        for limit in (1, 2)
    }
    arms["opening_semantic"] = opening_and_semantic(orders["semantic"], previous)
    literal = literal_pair(example.question, paragraphs)
    literal_order = []
    if literal:
        _, literal_order = rank_article_sentences(
            example.question, literal, [], paragraphs, encoder
        )
    arms["literal_hybrid"] = opening_and_semantic(literal_order, previous)
    arms["conditional"] = arms["literal_hybrid"] if literal else arms["opening_semantic"]
    if arms["semantic1"] != evidence_keys(frozen["arms"]["wide"]):
        raise ValueError(f"Baseline replay differs for {example.id}")
    if set(arms["opening1"]) != set(evidence_keys(frozen["arms"]["opening"])):
        raise ValueError(f"Opening control differs for {example.id}")
    if any(len(set(keys)) != 5 or len(keys) != 5 for keys in arms.values()):
        raise ValueError(f"Evidence budget differs for {example.id}")
    return arms, orders["semantic"], literal


def run(root):
    examples, gold, groups = load_data()
    plans = {r["id"]: r for r in read_jsonl(root / "plans.jsonl")}
    queries = {r["id"]: r for r in read_jsonl(root / "queries.jsonl")}
    scores, misses = [], []
    encoder = OnnxRelationEncoder()
    for example in examples:
        qid = example.id
        frozen = plans[qid]
        arms, ranked, literal = proposals(example, frozen, queries[qid]["graph"], encoder)
        facts = gold[qid].supporting_facts
        titles = {t for t, _ in facts}
        found = {arm: {t for t, _ in facts.intersection(items)} for arm, items in arms.items()}
        scores.append(
            dict(
                id=qid,
                group=groups[qid],
                graph_anchors=frozen["anchors"],
                literal_anchors=literal,
                arms={
                    arm: dict(
                        both=int(found[arm] == titles),
                        f1=supporting_metrics(set(items), facts)["support_f1"],
                    )
                    for arm, items in arms.items()
                },
            )
        )
        if groups[qid] == "later" and found["semantic1"] != titles:
            anchored = {t for _, t in frozen["anchors"]}
            missing_ranks = {}
            for title in sorted(titles - found["semantic1"]):
                order = [k for k in ranked if k[0] == title]
                missing_ranks[title] = next((i for i, k in enumerate(order, 1) if k in facts), None)
            reason = (
                "unmatched" if not anchored else "ranking" if anchored == titles else "wrong_titles"
            )
            misses.append(
                dict(
                    id=qid,
                    cause=reason,
                    missing_ranks=missing_ranks,
                    recovered=found["semantic2"] == titles,
                )
            )
    summary = {}
    for group in (*GROUPS, "all"):
        rows = [r["arms"] for r in scores if r["group"] == group or group == "all"]
        summary[group] = {}
        for arm in rows[0]:
            deltas = [r[arm]["both"] - r["semantic1"]["both"] for r in rows]
            summary[group][arm] = dict(
                both=sum(r[arm]["both"] for r in rows),
                n=len(rows),
                support_f1=mean(r[arm]["f1"] for r in rows),
                wins=deltas.count(1),
                losses=deltas.count(-1),
            )
    summary["causes"] = Counter(r["cause"] for r in misses)
    summary["missing_gold_ranks_in_correct_articles"] = Counter(
        rank for r in misses if r["cause"] == "ranking" for rank in r["missing_ranks"].values()
    )
    for name, records in (("slot-misses", misses), ("slot-scores", scores)):
        (root / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        )
    (root / "slot-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/evaluation/relation-holdout"))
    run(parser.parse_args().root)
