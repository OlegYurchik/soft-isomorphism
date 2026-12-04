"""Freeze disjoint input-only cohorts for successive bridge matching hypotheses."""

import argparse
import hashlib
import json
from pathlib import Path

from hotpotqa_evidence_slots import literal_mentions
from hotpotqa_role_matching import DATA, TRAIN
from hotpotqa_two_object_pilot import norm

ROOT = Path("configs/splits")
RUNS = Path("data/evaluation/hotpotqa-bridge")
# Input examples inspected while proposing the experiment.
SEEN = {
    "5a879ab05542996e4f30887e",
    "5a8d7341554299441c6b9fe5",
    "5a7d0db955429909bec76924",
    "5aba66c855429939ce03dcdb",
    "5a7722d655429966f1a36c99",
    "5ade025e5542997dc790711e",
}


def freeze(attempt):
    import pyarrow.parquet as pq

    valid = pq.read_table(DATA / "validation.parquet", columns=["id", "question"]).to_pylist()
    excluded = {r["id"] for r in valid} | SEEN
    questions = {norm(r["question"]) for r in valid}
    index = {}
    for shard in TRAIN:
        for batch in pq.ParquetFile(shard).iter_batches(
            columns=["id", "question", "type", "context.title"], batch_size=2048
        ):
            for r in batch.to_pylist():
                if r["type"] != "bridge" or r["id"] in excluded:
                    continue
                q = norm(r["question"])
                if q in questions:
                    continue
                questions.add(q)
                index[r["id"]] = q, r["context"]["title"]
    used_titles = set()
    for prev in range(1, attempt):
        old = json.loads((ROOT / f"hotpotqa-bridge-{prev}.json").read_text())
        for group in old.values():
            for qid in group:
                used_titles.update(map(norm, index[qid][1]))
                excluded.add(qid)
    ordered = sorted(index, key=lambda k: hashlib.sha256(f"bridge-{attempt}/{k}".encode()).digest())
    groups = {"development": [], "confirmation": [], "replication": []}
    needed = {"development": 30, "confirmation": 200, "replication": 200}
    group = iter(groups)
    name = next(group)
    for qid in ordered:
        q, titles = index[qid]
        if qid in excluded or any(norm(t) in used_titles for t in titles):
            continue
        if len(literal_mentions(q, dict.fromkeys(titles))) != 1:
            continue
        groups[name].append(qid)
        used_titles.update(map(norm, titles))
        if len(groups[name]) == needed[name]:
            name = next(group, None)
            if name is None:
                break
    if name is not None:
        raise ValueError("Too few independent title contexts")
    path = ROOT / f"hotpotqa-bridge-{attempt}.json"
    out = json.dumps(groups, indent=2) + "\n"
    if path.exists() and path.read_text() != out:
        raise ValueError("Frozen cohort mismatch")
    path.write_text(out)


def dataset(attempt, group):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from soft_isomorphism.hotpotqa import load_hotpot_split

    split = ROOT / f"hotpotqa-bridge-{attempt}.json"
    ids = json.loads(split.read_text())[group]
    directory = RUNS / str(attempt) / group
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / "subset.parquet"
    if not file.exists():
        pq.write_table(
            pa.concat_tables([pq.read_table(p, filters=[("id", "in", ids)]) for p in TRAIN]), file
        )
    return load_hotpot_split(file, split, group)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=int)
    args = parser.parse_args()
    freeze(args.attempt)
