"""Freeze OPIEC singleton edges and prepare shared surface-name candidates."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from opiec_witness_experiment import published
from opiec_witness_extract import RAW, scan_selected_batch

WORK = Path("data/evaluation/opiec-singleton")
OUT = Path("docs/benchmarks/opiec-singleton-context")


def extract():
    previous = set()
    with gzip.open(RAW / "sample.jsonl.gz", "rt") as f:
        for line in f:
            _, _, edge = json.loads(line)
            if edge:
                previous.add(tuple(sorted((edge[0], edge[2]))))
    human = {int(uid.split("_")[1]) for uid in published()}
    articles = defaultdict(dict)
    counts = Counter()
    with ZipFile(RAW / "linked.zip") as archive:
        files = sorted(n for n in archive.namelist() if n.endswith(".avro"))
    with ProcessPoolExecutor(6) as pool:
        jobs = ((files[i : i + 64], set(), (31, 199), True) for i in range(0, len(files), 64))
        for read, rows in pool.map(scan_selected_batch, jobs):
            counts.update(read)
            for aid, uid, edge, *sentence in rows:
                if aid in human or not edge:
                    continue
                key = tuple(edge[:3])
                order = tuple(map(int, uid.split("_")[2:])) + tuple(edge[3:]) + tuple(sentence)
                old = articles[aid].get(key)
                if old is None or order < old[0]:
                    articles[aid][key] = (order, uid, edge[3:], sentence[0])
    WORK.mkdir(exist_ok=True, parents=True)
    with gzip.open(WORK / "articles.jsonl.gz", "wt") as f:
        for aid, items in sorted(articles.items()):
            split = "dev" if aid % 251 == 31 else "holdout"
            labels = Counter(r for _, r, _ in items)
            edges = sorted(items)
            targets = []
            for (h, r, t), (_, uid, surfaces, sentence) in sorted(items.items()):
                if labels[r] != 1:
                    continue
                counts[split + "_before"] += 1
                if split == "holdout" and tuple(sorted((h, t))) in previous:
                    counts["excluded"] += 1
                    continue
                targets.append([uid, [h, r, t], surfaces, sentence])
            if targets:
                counts[split + "_articles"] += 1
                counts[split + "_targets"] += len(targets)
                f.write(json.dumps([aid, split, edges, targets], ensure_ascii=False) + "\n")
    (OUT / "cohort.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(dict(counts), flush=True)


def articles():
    with gzip.open(WORK / "articles.jsonl.gz", "rt") as f:
        yield from map(json.loads, f)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("extract",))
    cli.parse_args()
    extract()
