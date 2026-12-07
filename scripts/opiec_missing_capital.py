"""Diagnostic upper bound for a single directed rule on existing OPIEC development articles."""

import argparse
import gzip
import json
import pickle
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile

from factkg_h11_type_sample import KG
from opiec_missing_inputs import OUT, old_pairs
from opiec_missing_search import LOCATION
from opiec_singleton_inputs import articles
from opiec_witness_experiment import published
from opiec_witness_extract import RAW, scan_selected_batch

GOALS = {"be capital of": "capital", "be the capital of": "capital", "be in": "located"}


def entails(fact, city, territory, request):
    head, prop, obj = fact
    if (head, prop, obj) == (territory, "capital", city):
        return request in {"capital", "located"}
    return request == "located" and head == city and obj == territory and prop in LOCATION


def fresh_targets():
    prior = old_pairs()
    for file in ("fresh.jsonl", "mixed.jsonl"):
        with (OUT / file).open() as source:
            prior.update(tuple(sorted(row["gold"])) for row in map(json.loads, source))
    human = {int(uid.split("_")[1]) for uid in published()}
    groups = defaultdict(dict)
    with ZipFile(RAW / "linked.zip") as archive:
        files = sorted(n for n in archive.namelist() if n.endswith(".avro"))
    with ProcessPoolExecutor(6) as pool:
        jobs = ((files[i : i + 64], set(), (113,), True) for i in range(0, len(files), 64))
        for _, rows in pool.map(scan_selected_batch, jobs):
            for aid, uid, edge, *sentence in rows:
                if aid in human or not edge or edge[1] not in GOALS:
                    continue
                fact = tuple(edge[:3])
                order = tuple(map(int, uid.split("_")[2:])) + tuple(edge[3:]) + tuple(sentence)
                candidate = (order, uid, sentence[0])
                if fact not in groups[aid] or candidate < groups[aid][fact]:
                    groups[aid][fact] = candidate
    selected = []
    for aid, rows in sorted(groups.items()):
        freq = Counter(r for _, r, _ in rows)
        for (h, r, t), (_, uid, sentence) in sorted(rows.items()):
            if freq[r] == 1 and tuple(sorted((h, t))) not in prior:
                selected.append((uid, h, r, t, sentence))
    return selected


def main(fresh):
    if fresh:
        selected = fresh_targets()
    else:
        selected = [
            (uid, h, r, t, sentence)
            for _, split, _, rows in articles()
            if split == "dev"
            for uid, (h, r, t), _, sentence in rows
            if r in GOALS
        ]
    with KG.open("rb") as f:
        graph = pickle.load(f)
    counts = {goal: Counter() for goal in ("located", "capital")}
    examples = []
    audit = []
    for uid, city, role, territory, sentence in selected:
        goal = GOALS[role]
        count = counts[goal]
        count["goals"] += 1
        ordinary = [
            (city, p, territory) for p in LOCATION if territory in graph.get(city, {}).get(p, ())
        ]
        cap = (territory, "capital", city)
        specific = [cap] if city in graph.get(territory, {}).get("capital", ()) else []
        strict = bool(ordinary if goal == "located" else specific)
        directed = any(entails(fact, city, territory, goal) for fact in ordinary + specific)
        symmetric = bool(ordinary or specific)
        count["direct_match"] += strict
        count["directed"] += directed
        count["symmetric_accepts"] += symmetric
        count["both_kinds_exist"] += bool(ordinary and specific)
        count["with_location_only"] += bool(ordinary and not specific)
        count["with_capital_only"] += bool(specific and not ordinary)
        if goal == "capital" or strict != directed:
            examples.append(
                dict(
                    id=uid,
                    role=role,
                    sentence=sentence,
                    ends=[city, territory],
                    ordinary=ordinary,
                    capital=specific,
                    strict=strict,
                    directed=directed,
                    symmetric=symmetric,
                )
            )
        audit.append([uid, city, role, territory, strict, directed, symmetric])
    if fresh:
        with gzip.GzipFile(filename=str(OUT / "capital-holdout.jsonl.gz"), mode="wb", mtime=0) as f:
            for row in audit:
                f.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
    (OUT / ("capital-transfer.json" if fresh else "capital-diagnostic.json")).write_text(
        json.dumps(dict(counts=counts, cases=examples), indent=2, ensure_ascii=False) + "\n"
    )
    print(counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fresh", action="store_true")
    main(cli.parse_args().fresh)
