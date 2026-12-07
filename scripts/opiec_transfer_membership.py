"""Fresh article-level test of schema-grounded versus lexical membership evidence."""

import argparse
import gzip
import json
import re
import time

from opiec_transfer_evaluate import paired, statistics
from opiec_transfer_inputs import OUT, WORK, dictionary, exclusions, extract_test
from opiec_transfer_rules import axioms, compile_rules, schema_edges
from opiec_transfer_run import bind_and_index, key, write_predictions

DEST = OUT / "membership"
SPLITS = {"C": (5, 13, 29, 41, 71, 89, 113, 149), "D": (7, 17, 43, 61, 97, 107, 127, 151)}
ARMS = ("direct", "directed", "anchored", "lexical")


def extract():
    _, lexicon = dictionary()
    old = exclusions()
    for split in ("A", "B", "train"):
        old.update(
            tuple(sorted(r["gold"]))
            for r in map(json.loads, (WORK / (split + ".jsonl")).read_text().splitlines())
        )
    groups, counts = extract_test(
        {r: g for r, g in lexicon.items() if g == "member"}, old, SPLITS, 200
    )
    for split, rows in groups.items():
        (WORK / (split + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
        counts[split] = len(rows)
    (DEST / "cohorts.json").write_text(json.dumps(counts, indent=2) + "\n")


def membership_rules(rules, properties):
    direct = rules["direct"]
    anchored, lexical = dict(direct), dict(direct)
    for prop in properties:
        normalized = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", prop.lstrip("~"))
        words = re.findall(r"[a-z]+", normalized.lower())
        if not {"member", "members"}.intersection(words):
            continue
        if prop in rules["directed"]:
            anchored[prop] = rules["directed"][prop]
        if prop.startswith("~"):
            oriented = words[-1] in ("member", "members")
        else:
            oriented = len(words) > 1 and words[0] in ("member", "members") and words[1] == "of"
        if oriented:
            lexical.setdefault(prop, ((prop, "lexical", "member"),))
    rules.update(anchored=anchored, lexical=lexical)


def run():
    groups = {
        s: [json.loads(line) for line in (WORK / (s + ".jsonl")).read_text().splitlines()]
        for s in SPLITS
    }
    start = time.perf_counter()
    goals, _ = dictionary()
    rules = compile_rules({"member": goals["member"]}, schema_edges(axioms(WORK)))
    cost = {"schema_compile_seconds": time.perf_counter() - start}
    bindings, index = bind_and_index(groups["C"] + groups["D"], [], cost)
    start = time.perf_counter()
    membership_rules(rules["member"], {p for edges in index.values() for p, _ in edges})
    cost["membership_compile_seconds"] = time.perf_counter() - start
    write_predictions(DEST, groups, SPLITS, ARMS, bindings, index, rules, cost)


def evaluate():
    with gzip.open(DEST / "predictions.jsonl.gz", "rt") as source:
        rows = list(map(json.loads, source))
    judgments = [json.loads(line) for line in (DEST / "reviews.jsonl").read_text().splitlines()]
    reviews = {r["review_id"]: r["label"] for r in judgments}
    needed = {key(r["id"], a["fact"]) for r in rows for a in r["runs"]["names"].values() if a}
    if set(reviews) != needed or len(reviews) != len(judgments):
        raise ValueError("Membership review IDs differ")
    overlap = set()
    articles = set()
    with gzip.open(OUT / "predictions.jsonl.gz", "rt") as source:
        original = list(map(json.loads, source))
    with gzip.open(OUT / "train.jsonl.gz", "rt") as source:
        cohorts = {"train": list(map(json.loads, source))}
    for row in original + rows:
        cohorts.setdefault(row["split"], []).append(row)
    for s, items in cohorts.items():
        pairs = {tuple(sorted(r["gold"])) for r in items}
        ids = {r["article"] for r in items}
        if pairs & overlap or ids & articles:
            raise ValueError(f"Overlap in {s}")
        overlap.update(pairs)
        articles.update(ids)
    result = {}
    for s in SPLITS:
        items = [r for r in rows if r["split"] == s]
        result[s] = {
            "n": len(items),
            "all": statistics(items, reviews, ARMS),
            "paired_anchored": {
                a: paired(items, reviews, "anchored", a) for a in ("directed", "lexical")
            },
            "different_from_lexical": sum(
                (r["runs"]["names"]["anchored"] or {}).get("fact")
                != (r["runs"]["names"]["lexical"] or {}).get("fact")
                for r in items
            ),
        }
    (DEST / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("extract", "run", "evaluate"))
    DEST.mkdir(exist_ok=True)
    {"extract": extract, "run": run, "evaluate": evaluate}[cli.parse_args().step]()
