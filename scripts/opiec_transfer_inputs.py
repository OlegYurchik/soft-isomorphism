"""Freeze whole-article test splits for directional transfer and the pre-existing train split."""

import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from opiec_missing_inputs import OUT as PREVIOUS
from opiec_missing_inputs import digest, old_pairs
from opiec_singleton_inputs import articles
from opiec_witness_experiment import published
from opiec_witness_extract import RAW, scan_selected_batch

OUT = Path("docs/benchmarks/opiec-rule-transfer")
WORK = Path("data/evaluation/opiec-rule-transfer")
SPLITS = {"A": (19, 53, 79, 137), "B": (23, 59, 83, 139)}


def dictionary():
    goals, lexicon = {}, {}
    for family, members in json.loads((OUT / "goals.json").read_text()).items():
        for name, (canonical, direct, roles) in members.items():
            goals[name] = (family, canonical, direct)
            for role in roles:
                if role in lexicon:
                    raise ValueError(f"Ambiguous goal for {role}")
                lexicon[role] = name
    return goals, lexicon


def exclusions():
    pairs = old_pairs()
    for filename in ("fresh.jsonl", "mixed.jsonl"):
        with (PREVIOUS / filename).open() as f:
            pairs.update(tuple(sorted(r["gold"])) for r in map(json.loads, f))
    with gzip.open(PREVIOUS / "capital-holdout.jsonl.gz", "rt") as f:
        pairs.update(tuple(sorted((r[1], r[3]))) for r in map(json.loads, f))
    return pairs


def record(uid, aid, fact, names, text, lexicon):
    h, role, t = fact
    return dict(
        id=uid,
        article=aid,
        goal=lexicon[role],
        role=role,
        surfaces=names,
        gold=[h, t],
        sentence=text,
    )


def extract_test(lexicon, old, splits, cap):
    human = {int(uid.split("_")[1]) for uid in published()}
    by_article = defaultdict(dict)
    counts = Counter()
    buckets = set().union(*splits.values())
    with ZipFile(RAW / "linked.zip") as archive:
        files = sorted(n for n in archive.namelist() if n.endswith(".avro"))
    with ProcessPoolExecutor(6) as pool:
        jobs = ((files[i : i + 48], set(), buckets, True) for i in range(0, len(files), 48))
        for read, rows in pool.map(scan_selected_batch, jobs):
            counts.update(read)
            for aid, uid, edge, *text in rows:
                if aid in human or not edge or edge[1] not in lexicon:
                    continue
                fact = tuple(edge[:3])
                order = tuple(map(int, uid.split("_")[2:])) + tuple(edge[3:]) + tuple(text)
                group = by_article[aid]
                if fact not in group or order < group[fact][0]:
                    group[fact] = (order, record(uid, aid, fact, edge[3:], text[0], lexicon))
    groups = {}
    for split, buckets in splits.items():
        cohort = []
        seen = set()
        for aid, group in sorted(by_article.items()):
            if aid % 251 not in buckets:
                continue
            freq = Counter(r for _, r, _ in group)
            eligible = []
            for (h, r, t), (_, row) in group.items():
                pair = tuple(sorted((h, t)))
                if freq[r] != 1 or pair in old:
                    continue
                seen.add(pair)
                eligible.append(row)
            if eligible:
                cohort.append(min(eligible, key=lambda v: digest(v["id"])))
        counts[split + "_before_cap"] = len(cohort)
        groups[split] = sorted(cohort, key=lambda v: digest(v["id"]))[:cap]
        old.update(seen)
    return groups, counts


def main():
    _, lexicon = dictionary()
    WORK.mkdir(exist_ok=True, parents=True)
    training = [
        record(uid, aid, fact, names, text, lexicon)
        for aid, split, _, rows in articles()
        if split == "dev"
        for uid, fact, names, text in rows
        if fact[1] in lexicon
    ]
    old = exclusions()
    groups, counts = extract_test(lexicon, old, SPLITS, 400)
    groups["train"] = training
    for split, cohort in groups.items():
        with (WORK / (split + ".jsonl")).open("w") as f:
            for row in cohort:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[split] = len(cohort)
    with gzip.GzipFile(filename=str(OUT / "train.jsonl.gz"), mode="wb", mtime=0) as archive:
        archive.write((WORK / "train.jsonl").read_bytes())
    (OUT / "cohorts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(dict(counts))


if __name__ == "__main__":
    main()
