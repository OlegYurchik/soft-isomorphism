"""Measure explicit title coordination on a disjoint, question-blind extension."""

import argparse
import csv
import json
import re
from itertools import combinations
from pathlib import Path

from hotpotqa_compare import exact_binary_pvalue
from hotpotqa_conditional_matching import longest_pair, text_pair
from hotpotqa_evidence_slots import literal_mentions
from hotpotqa_graph_aware_extract import grouped_paragraphs
from hotpotqa_role_matching import SPLIT, TRAIN, freeze
from hotpotqa_two_object_pilot import norm

from soft_isomorphism.hotpotqa import load_hotpot_split

OUT = Path("data/evaluation/hotpotqa-role-matching")


def coordinated_pair(question, mentions):
    question = norm(question)
    best = []
    size = 0
    for left, right in combinations(mentions, 2):
        if left[1] > right[0] or not re.fullmatch(
            r"[\W_]*(?:and|or)[\W_]*", question[left[1] : right[0]]
        ):
            continue
        covered = left[1] - left[0] + right[1] - right[0]
        if covered > size:
            best, size = [], covered
        if covered == size:
            best.append([left[3], right[3]])
    return best[0] if len(best) == 1 else []


def run():
    import pyarrow as pa
    import pyarrow.parquet as pq

    ids = freeze()
    frozen = json.loads(SPLIT.read_text())["roles"]
    if ids[: len(frozen)] != frozen:
        raise ValueError("Initial cohort differs from manifest")
    OUT.mkdir(exist_ok=True, parents=True)
    full_split = OUT / "coordination-split.json"
    full_split.write_text(json.dumps({"all": ids}) + "\n")
    full_data = OUT / "coordination.parquet"
    pq.write_table(
        pa.concat_tables([pq.read_table(p, filters=[("id", "in", ids)]) for p in TRAIN]), full_data
    )
    examples, gold = load_hotpot_split(full_data, full_split, "all")
    rows = []
    for example in examples:
        paragraphs = grouped_paragraphs(example)
        mentions = literal_mentions(example.question, paragraphs)
        length = [t for _, t in longest_pair(mentions)] or text_pair(example, paragraphs)[0]
        explicit = coordinated_pair(example.question, mentions)
        correct = {t for t, _ in gold[example.id].supporting_facts}
        rows.append(
            dict(
                id=example.id,
                cohort="initial" if example.id in frozen else "unseen",
                longest=int(set(length) == correct),
                coordinated=int(set(explicit or length) == correct),
                rule_fired=int(bool(explicit)),
                selected=json.dumps(explicit or length, ensure_ascii=False),
            )
        )
    with (OUT / "coordination.tsv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for cohort in ("initial", "unseen"):
        selected = [r for r in rows if r["cohort"] == cohort]
        deltas = [r["coordinated"] - r["longest"] for r in selected]
        wins, losses = deltas.count(1), deltas.count(-1)
        print(
            cohort,
            len(selected),
            {k: sum(r[k] for r in selected) for k in ("longest", "coordinated", "rule_fired")},
            dict(wins=wins, losses=losses, p=exact_binary_pvalue(wins, losses)),
        )


def combine():
    """Score the frozen conditional policy. Only unresolved questions have model calls."""
    with (OUT / "coordination.tsv").open() as stream:
        cases = {
            r["id"]: r for r in csv.DictReader(stream, delimiter="\t") if r["cohort"] == "unseen"
        }
    unresolved = {key for key, row in cases.items() if not int(row["rule_fired"])}
    with (OUT / "residual/cases.tsv").open() as stream:
        residual = {(r["id"], r["arm"]): r for r in csv.DictReader(stream, delimiter="\t")}
    if set(residual) != {
        (qid, arm) for qid in unresolved for arm in ("longest", "direct", "roles")
    }:
        raise ValueError("Residual evaluation differs from questions without a coordinated pair")
    if any(
        int(residual[qid, "longest"]["pair"]) != int(cases[qid]["coordinated"])
        for qid in unresolved
    ):
        raise ValueError("Shared fallback scores differ")
    for arm in ("longest", "direct", "roles"):
        correct = sum(int(r["coordinated"]) for qid, r in cases.items() if qid not in unresolved)
        correct += sum(int(residual[qid, arm]["pair"]) for qid in unresolved)
        print(
            arm,
            dict(
                correct=correct,
                n=len(cases),
                selector_calls=0 if arm == "longest" else len(unresolved),
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combine", action="store_true")
    if parser.parse_args().combine:
        combine()
    else:
        run()
