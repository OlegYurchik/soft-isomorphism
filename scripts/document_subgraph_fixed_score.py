"""Rerank frozen document-subgraph candidate pools with isolated score variants."""

import argparse
import gzip
import json
import pickle
from collections import Counter, defaultdict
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


def choose(doc, run, graph, score, mode):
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
            if mode == "base":
                rank = (coverage, semantic)
            elif mode == "coverage":
                rank = (coverage, exact, semantic)
            elif mode == "strict_structure":
                rank = (coverage, exact, semantic, -abs(len(support) - len(edges)))
            else:
                raise ValueError(mode)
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

    def score(a, b):
        return round(1_000_000 * encoder.similarity(a, b))

    result = {}
    for mode in ("base", "coverage", "strict_structure"):
        counts = {
            split: {"correct": 0, "wrong": 0, "abstain": 0}
            for split in sorted({doc["split"] for doc in docs.values()})
        }
        for article, doc in docs.items():
            pair = choose(doc, runs[article], graph, score, mode)
            split_counts = counts[doc["split"]]
            if pair is None:
                split_counts["abstain"] += 1
            elif list(pair) == doc["gold"]:
                split_counts["correct"] += 1
            else:
                split_counts["wrong"] += 1
        result[mode] = counts
    output = folder / "fixed-score-summary.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--webnlg", action="store_true")
    main(parser.parse_args().webnlg)
