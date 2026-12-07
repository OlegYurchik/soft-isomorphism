"""Rerank frozen document-subgraph candidate pools with isolated score variants."""

import argparse
import gzip
import json
import pickle
from collections import Counter, defaultdict
from math import log
from pathlib import Path

from document_subgraph_search import MIN_SCORE, better, pair_facts
from factkg_e4_experiment import OnnxRelationEncoder, relation_text
from factkg_h11_type_sample import KG

OUT = Path("docs/benchmarks/document-subgraph")


def load(folder):
    with gzip.open(folder / "documents.jsonl.gz", "rt") as source:
        docs = {row["article"]: row for row in map(json.loads, source)}
    with gzip.open(folder / "predictions.jsonl.gz", "rt") as source:
        runs = {row["article"]: row for row in map(json.loads, source)}
    return docs, runs


def context_score(doc, mapping, signatures, relation_weights):
    """Compare directional relation signatures around mapped query vertices."""
    query_signatures = defaultdict(list)
    for source, relation, target in doc["edges"]:
        query_signatures[source].append(("out", relation))
        query_signatures[target].append(("in", relation))
    values = []
    for query_node, signature in query_signatures.items():
        candidate = mapping[query_node]
        candidate_signature = signatures.get(candidate, {"in": set(), "out": set()})
        matched = 0.0
        total = 0.0
        for direction, relation in signature:
            normalized = relation_text(relation)
            weight = relation_weights.get(normalized, 1.0)
            total += weight
            if normalized in candidate_signature[direction]:
                matched += weight
        values.append(matched / total if total else 0.0)
    return sum(values) / max(1, len(values))


def choose(doc, run, graph, score, signatures, relation_weights, semantic_weight, context_weight):
    edges = doc["edges"]
    anchors = doc["anchors"]
    pools = run["pools"]
    wanted = defaultdict(set)
    for x in pools[0]:
        wanted[x].update(pools[1])
    for x in pools[1]:
        wanted[x].update(pools[0])
    physical = pair_facts(graph, wanted, Counter())
    best = None
    for left in pools[0]:
        for right in pools[1]:
            if left == right:
                continue
            support = []
            for h, relation, t in edges:
                source = left if h == 0 else right if h == 1 else anchors[h - 2]
                target = left if t == 0 else right if t == 1 else anchors[t - 2]
                facts = physical.get((source, target), ())
                if not facts:
                    continue
                value = max(score(relation, fact[1]) for fact in facts)
                exact = any(relation_text(relation) == relation_text(fact[1]) for fact in facts)
                support.append((value, exact))
            coverage = len(support) / len(edges)
            semantic = sum(value for value, _ in support) / max(1, len(support))
            exact = sum(exact for _, exact in support)
            mapping = {0: left, 1: right}
            mapping.update({index + 2: anchor for index, anchor in enumerate(anchors)})
            contextual = context_score(doc, mapping, signatures, relation_weights)
            # Coverage remains the structural component.  The coefficient
            # controls how much semantic relation similarity can reorder
            # candidates with comparable structural support.
            if context_weight == 0:
                rank = (coverage + semantic_weight * semantic / 1_000_000, coverage, exact, semantic)
            else:
                rank = (
                    coverage + semantic_weight * semantic / 1_000_000 + context_weight * contextual,
                    coverage,
                    contextual,
                    exact,
                    semantic,
                )
            best = better(best, (rank, (left, right)))
    return None if best is None else best[1]


def main(webnlg):
    folder = OUT / "webnlg" if webnlg else OUT
    docs, runs = load(folder)
    with KG.open("rb") as source:
        graph = pickle.load(source)
    encoder = OnnxRelationEncoder()
    properties = {p for values in graph.values() for p in values if not p.startswith("~")}
    encoder.encode_many(properties)
    relevant = {anchor for doc in docs.values() for anchor in doc["anchors"]}
    relevant.update(x for run in runs.values() for pool in run["pools"] for x in pool)
    signatures = {}
    for node in relevant:
        relations = graph.get(node, {})
        signatures[node] = {"in": set(), "out": set()}
        for relation in relations:
            side = "in" if relation.startswith("~") else "out"
            signatures[node][side].add(relation_text(relation.lstrip("~")))
    relation_frequency = Counter()
    for node in relevant:
        relation_frequency.update(signatures[node]["in"])
        relation_frequency.update(signatures[node]["out"])
    relation_weights = {
        relation: log((len(relevant) + 1) / (frequency + 1)) + 1.0
        for relation, frequency in relation_frequency.items()
    }

    def score(a, b):
        return round(1_000_000 * encoder.similarity(a, b))

    result = {}
    decisions = {}
    for mode, semantic_weight, context_weight in (
        ("baseline", 0.0, 0.0),
        ("semantic_1", 1.0, 0.0),
        ("context_0_25", 0.0, 0.25),
        ("context_0_50", 0.0, 0.50),
        ("context_1", 0.0, 1.0),
        ("semantic_context", 1.0, 1.0),
    ):
        counts = {
            split: {"correct": 0, "wrong": 0, "abstain": 0}
            for split in sorted({doc["split"] for doc in docs.values()})
        }
        decisions[mode] = {}
        for article, doc in docs.items():
            pair = choose(
                doc,
                runs[article],
                graph,
                score,
                signatures,
                relation_weights,
                semantic_weight,
                context_weight,
            )
            decisions[mode][article] = pair
            split_counts = counts[doc["split"]]
            if pair is None:
                split_counts["abstain"] += 1
            elif list(pair) == doc["gold"]:
                split_counts["correct"] += 1
            else:
                split_counts["wrong"] += 1
        result[mode] = counts
    baseline = decisions["baseline"]
    result["changed_vs_weight_0"] = {
        mode: sum(decisions[mode][article] != baseline[article] for article in docs)
        for mode in decisions
    }
    result["paired_vs_baseline"] = {}
    for mode in decisions:
        if mode == "baseline":
            continue
        wins = losses = 0
        for article, doc in docs.items():
            gold = list(doc["gold"])
            baseline_correct = baseline[article] == tuple(gold)
            candidate_correct = decisions[mode][article] == tuple(gold)
            wins += candidate_correct and not baseline_correct
            losses += baseline_correct and not candidate_correct
        result["paired_vs_baseline"][mode] = {"wins": wins, "losses": losses}
    output = folder / "fixed-score-summary.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--webnlg", action="store_true")
    main(parser.parse_args().webnlg)
