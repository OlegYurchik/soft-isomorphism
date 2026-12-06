"""Freeze grounded triples by source ID and restore their text from the public corpora."""

import gzip
import json
from pathlib import Path

from hotpotqa_graph_pilot import digest_paragraph, read_jsonl
from source_budget_musique import ROOT, documents, selected

BUNDLE = Path("docs/benchmarks/source-budget/graph-inputs.json.gz")
PARQUET = Path("data/hotpotqa/validation.parquet")
FIELDS = ("source", "relation", "target", "polarity", "sent_id")


def freeze():
    contents = {}
    queries = {}
    for folder in ("hotpotqa-feasibility-20-graph", "hotpotqa-evaluation-500-graph", "musique"):
        path = ROOT if folder == "musique" else ROOT.parent / folder
        for kind in ("query", "context"):
            name = f"musique-{kind}.jsonl" if folder == "musique" else f"{kind}-extractions.jsonl"
            for row in read_jsonl(path / name):
                if kind == "query":
                    queries[row["id"]] = {k: row[k] for k in ("id", "question", "graph", "valid")}
                else:
                    contents[row["digest"]] = [[edge[k] for k in FIELDS] for edge in row["triples"]]
    with gzip.open(BUNDLE, "wt") as f:
        json.dump(
            {"queries": queries, "facts": contents}, f, ensure_ascii=False, separators=(",", ":")
        )


def restore():
    import pyarrow.parquet as pq

    with gzip.open(BUNDLE, "rt") as f:
        bundle = json.load(f)
    facts = bundle["facts"]
    paragraphs = {}

    def add(digest, title, sentences):
        if digest in facts and digest not in paragraphs:
            paragraphs[digest] = {
                "digest": digest,
                "title": title,
                "sentences": sentences,
                "triples": [dict(zip(FIELDS, edge, strict=True)) for edge in facts[digest]],
            }

    for batch in pq.ParquetFile(PARQUET).iter_batches(batch_size=400, columns=["context"]):
        for row in batch.to_pylist():
            ctx = row["context"]
            for title, sentences in zip(ctx["title"], ctx["sentences"], strict=True):
                add(digest_paragraph(title, sentences), title, sentences)
    for row in selected():
        for digest, title, sentences in documents(row):
            add(digest, title, sentences)
    if paragraphs.keys() != facts.keys():
        raise ValueError(f"{len(facts.keys() - paragraphs.keys())} frozen paragraph IDs missing")
    return paragraphs, bundle["queries"]


if __name__ == "__main__":
    freeze()
