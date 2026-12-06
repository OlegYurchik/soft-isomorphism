"""Construct disjoint, article-level OPIEC cohorts before grounding the two conditions."""

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from opiec_singleton_inputs import articles
from opiec_witness_experiment import published
from opiec_witness_extract import RAW, scan_selected_batch

OUT = Path("docs/benchmarks/opiec-missing-condition")
WORK = Path("data/evaluation/opiec-missing-condition")
SPLITS = (67, 103)
KINDS = ("village", "town", "city", "commune", "municipality")
PHRASE = re.compile(r"be (?:an? )?(" + "|".join(KINDS) + r") (?:(?:locate|located) )?in")


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def old_pairs():
    pairs = set()
    with gzip.open(RAW / "sample.jsonl.gz", "rt") as source:
        for _, _, row in map(json.loads, source):
            if row:
                pairs.add(tuple(sorted((row[0], row[2]))))
    for _, _, edges, _ in articles():
        pairs.update(tuple(sorted((h, t))) for h, _, t in edges)
    return pairs


def extract(mixed):
    WORK.mkdir(parents=True, exist_ok=True)
    old = old_pairs()
    splits = (109,) if mixed else SPLITS
    if mixed:
        with (WORK / "fresh.jsonl").open() as source:
            old.update(tuple(sorted(row[3:5])) for row in map(json.loads, source))
    human_articles = {int(uid.split("_")[1]) for uid in published()}
    with ZipFile(RAW / "linked.zip") as archive:
        names = sorted(n for n in archive.namelist() if n.endswith(".avro"))
    grouped = defaultdict(dict)
    counts = Counter()
    with ProcessPoolExecutor(6) as pool:
        jobs = ((names[i : i + 64], set(), splits, True) for i in range(0, len(names), 64))
        for read, records in pool.map(scan_selected_batch, jobs):
            counts.update(read)
            for aid, uid, edge, *sentence in records:
                if not edge or aid in human_articles:
                    continue
                h, role, t, sh, st = edge
                match = PHRASE.fullmatch(role)
                if not match:
                    continue
                counts["match_rows"] += 1
                row = [uid, aid, match[1], h, t, sh, st, role, sentence[0]]
                group = grouped[aid]
                if uid in group and group[uid] != row:
                    raise ValueError(f"Conflicting source ID {uid}")
                group[uid] = row
    chosen = []
    for split in splits:
        seen = set()
        for aid, group in sorted(grouped.items()):
            if aid % 251 != split:
                continue
            eligible = []
            for row in group.values():
                pair = tuple(sorted(row[3:5]))
                if pair not in old:
                    eligible.append(row)
                    seen.add(pair)
                else:
                    counts[f"excluded_rows_{split}"] += 1
            if eligible:
                chosen.append(min(eligible, key=lambda row: digest(row[0])))
        old.update(seen)
    (WORK / ("mixed.jsonl" if mixed else "fresh.jsonl")).write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chosen)
    )
    (OUT / ("mixed-extraction.json" if mixed else "extraction.json")).write_text(
        json.dumps(counts, indent=2) + "\n"
    )
    print("Selected", len(chosen), counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mixed", action="store_true")
    extract(cli.parse_args().mixed)
