"""Reconcile the 1% working point and prepare a method-blind review of complete triples."""

import csv
import gzip
import hashlib
import json
import math
from collections import Counter

from opiec_singleton_inputs import OUT, articles
from opiec_singleton_match import ARMS


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def select(rows, arm):
    available = [r for r in rows if r["results"][arm]]
    quota = math.ceil(len(rows) / 100)
    ranked = sorted(available, key=lambda r: (-r["results"][arm][1], digest(r["id"])))
    if len(ranked) < quota:
        raise ValueError(f"{arm} cannot reach the working point")
    return {(r["id"], tuple(r["results"][arm][0])) for r in ranked[:quota]}


def review_key(uid, fact):
    return digest(json.dumps([uid, fact], ensure_ascii=False))


def evaluate(rows):
    by_id = {r["id"]: r for r in rows}
    assert len(by_id) == len(rows)

    def correct_ends(key):
        uid, (h, _, t) = key
        return [h, t] == by_id[uid]["gold"]

    selected = {arm: select(rows, arm) for arm in ARMS}
    reference = selected["fr"]
    n = len(reference)
    summary = dict(
        targets=len(rows),
        quota=n,
        articles=len({r["article"] for r in rows}),
        known_candidates=sum(r["both_gold_candidates"] for r in rows),
        with_context=sum(r["has_context"] for r in rows),
        with_target_triple=sum(r["any_candidate_triple"] for r in rows),
        with_context_contribution=sum(r["context_changed_score"] for r in rows),
        with_weight_effect=sum(r["weight_changed_score"] for r in rows),
        order_change=sum(r["order_change"] for r in rows),
        strict_reversal=sum(r["strict_reversal"] for r in rows),
        arms={},
    )
    for arm, group in selected.items():
        new, old = reference - group, group - reference
        entries = [r["results"][arm] for r in rows]
        m = dict(
            emitted=sum(x is not None for x in entries),
            selected=len(group),
            selected_correct_endpoints=sum(map(correct_ends, group)),
            identical_predictions_across_all=sum(
                (x[0] if x else None) == (y[0] if y else None)
                for x, y in zip(entries, (r["results"]["fr"] for r in rows), strict=True)
            ),
            shared_with_fr=len(group & reference),
            changed_articles=len({by_id[uid]["article"] for uid, _ in new | old}),
            possible_extra_correct_fr=sum(map(correct_ends, new)),
            possible_extra_correct_control=sum(map(correct_ends, old)),
        )
        # Every shared (claim, directed fact) cancels for every possible common judgment.
        m["possible_full_precision_delta_pp"] = [
            -100 * m["possible_extra_correct_control"] / n,
            100 * m["possible_extra_correct_fr"] / n,
        ]
        if not new and not old:
            m["paired_full_precision_delta_pp"] = 0
            m["paired_full_precision_interval_pp"] = [0, 0]
        summary["arms"][arm] = m
    union = set.union(*selected.values())
    summary["unique_review_items"] = len(union)
    return summary, union


def write_review(items):
    material = {
        uid: (aid, relation, surfaces, sentence)
        for aid, split, _, targets in articles()
        if split == "holdout"
        for uid, (_, relation, _), surfaces, sentence in targets
    }
    with (OUT / "blind-review.tsv").open("w", newline="") as out:
        writer = csv.writer(out, delimiter="\t", quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(
            [
                "review_id",
                "source_id",
                "article_id",
                "sentence",
                "subject_mention",
                "relation_lemma",
                "object_mention",
                "kg_subject",
                "kg_property",
                "kg_object",
                "equivalent_yes_no_uncertain",
                "reason",
            ]
        )
        for uid, fact in sorted(items, key=lambda k: review_key(*k)):
            aid, r, (h, t), sentence = material[uid]
            writer.writerow([review_key(uid, fact), uid, aid, sentence, h, r, t, *fact, "", ""])


def main():
    report = {}
    for split in ("dev", "holdout"):
        with gzip.open(OUT / (split + ".jsonl.gz"), "rt") as f:
            report[split], items = evaluate(list(map(json.loads, f)))
        if split == "holdout":
            write_review(items)
    ext = [json.loads(line) for line in (OUT / "external.jsonl").read_text().splitlines()]
    stats = {}
    for arm in ARMS:
        sel = select(ext, arm)
        stats[arm] = dict(
            all=dict(Counter(r["semantic"][arm] for r in ext)),
            working_point=[
                (r["id"], r["semantic"][arm])
                for r in ext
                if r["results"][arm] and (r["id"], tuple(r["results"][arm][0])) in sel
            ],
        )
    report["external"] = dict(eligible=len(ext), arms=stats)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
