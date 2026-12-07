"""Freeze disjoint question cohorts for the full-text graph experiment."""

import argparse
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
CONFIRM_GROUPS = tuple(f"block-{i}" for i in range(1, 7))


def normalized(question):
    return " ".join(question.casefold().split())


def output_dir(group):
    return OUT / "answer-confirmation" if group in CONFIRM_GROUPS else OUT


def split_path(group):
    return output_dir(group) / ("evidence-split.json" if group == "evidence" else "split.json")


def freeze(evidence=False, confirmation=False):
    paths = [*Path("configs/splits").glob("hotpotqa*.json")]
    paths.append(OUT.parent / "missing-match/split.json")
    if confirmation:
        paths.extend((split_path("primary"), split_path("evidence")))
    excluded = set().union(*(set(re.findall(r'"([0-9a-f]{24})"', p.read_text())) for p in paths))
    old = {normalized(r["query"]) for r in read_jsonl(SOURCE.with_name("hotpotqa.jsonl"))}
    for path in sorted(PARQUET.parent.glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(columns=["id", "question"]):
            old.update(normalized(r["question"]) for r in batch.to_pylist() if r["id"] in excluded)
    rows = pq.read_table(PARQUET, columns=["id", "question"]).to_pylist()
    size = 1200 if confirmation else (600 if evidence else 400)
    salt = "text-graph-path-answer-confirm-v1|" if confirmation else "text-graph-path-v1|"
    chosen = []
    for row in sorted(rows, key=lambda r: fingerprint(salt + r["id"])):
        q = normalized(row["question"])
        if row["id"] not in excluded and q not in old:
            chosen.append(row["id"])
            old.add(q)
        if len(chosen) == size:
            break
    assert len(set(chosen)) == size
    splits = {"primary": chosen[:200], "replication": chosen[200:400]}
    path = split_path("primary")
    if confirmation:
        splits = {g: chosen[i * 200 : (i + 1) * 200] for i, g in enumerate(CONFIRM_GROUPS)}
        path = split_path(CONFIRM_GROUPS[0])
    elif evidence:
        if json.loads(path.read_text()) != splits:
            raise ValueError("Primary and reserve IDs must match the preregistered split")
        splits = {"evidence": chosen[400:]}
        path = split_path("evidence")
    if path.exists() and json.loads(path.read_text()) != splits:
        raise ValueError("Frozen split differs")
    path.write_text(json.dumps(splits, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--evidence", action="store_true")
    mode.add_argument("--confirmation", action="store_true")
    args = cli.parse_args()
    freeze(args.evidence, args.confirmation)
