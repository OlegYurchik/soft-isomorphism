"""Freeze disjoint question cohorts for the full-text graph experiment."""

import json
import re
from pathlib import Path

import pyarrow.parquet as pq
from hotpotqa_graph_pilot import read_jsonl
from missing_match_inputs import fingerprint
from source_budget_inputs import PARQUET
from source_budget_musique import SOURCE

OUT = Path("docs/benchmarks/text-graph-path")
WORK = Path("data/evaluation/text-graph-path")


def normalized(question):
    return " ".join(question.casefold().split())


def freeze():
    paths = [*Path("configs/splits").glob("hotpotqa*.json")]
    paths.append(OUT.parent / "missing-match/split.json")
    excluded = set().union(*(set(re.findall(r'"([0-9a-f]{24})"', p.read_text())) for p in paths))
    old = {normalized(r["query"]) for r in read_jsonl(SOURCE.with_name("hotpotqa.jsonl"))}
    for path in sorted(PARQUET.parent.glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(columns=["id", "question"]):
            old.update(normalized(r["question"]) for r in batch.to_pylist() if r["id"] in excluded)
    rows = pq.read_table(PARQUET, columns=["id", "question"]).to_pylist()
    chosen = []
    for row in sorted(rows, key=lambda r: fingerprint("text-graph-path-v1|" + r["id"])):
        q = normalized(row["question"])
        if row["id"] not in excluded and q not in old:
            chosen.append(row["id"])
            old.add(q)
        if len(chosen) == 400:
            break
    assert len(set(chosen)) == 400
    splits = {"primary": chosen[:200], "replication": chosen[200:]}
    path = OUT / "split.json"
    if path.exists() and json.loads(path.read_text()) != splits:
        raise ValueError("Frozen split differs")
    path.write_text(json.dumps(splits, indent=2) + "\n")


if __name__ == "__main__":
    freeze()
