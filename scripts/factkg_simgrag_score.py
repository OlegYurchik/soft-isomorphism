"""Reconcile per-case API usage, evidence, data splits, and declared Pareto axes."""

import json
import re
from collections import Counter

from factkg_h11_semantic_proof import MODEL, SYSTEM
from factkg_simgrag_certificate import (
    OUT,
    author_module,
    canonical,
    digest,
    load_split,
    packet_item,
    read_jsonl,
    split_paths,
)


def keyed(path, field):
    rows = read_jsonl(path)
    by_key = {r[field]: r for r in rows}
    if len(rows) != len(by_key):
        raise ValueError(f"Duplicate {field} in {path}")
    return by_key


def decision(reviews, claim, facts):
    item = packet_item(claim, facts)
    r = reviews[item["key"]]
    if r["version"] != digest(SYSTEM + MODEL) or r["label"] not in ("S", "I", "U"):
        raise ValueError("Incompatible judge")
    return r["label"]


def stats(cases):
    return dict(
        changed=len(cases),
        distinct_facts=len({tuple(r["fact"]) for r in cases}),
        subjects=len({r["fact"][0] for r in cases}),
        predicates=dict(Counter(r["fact"][1] for r in cases)),
        changed_positive=sum(r["gold"] for r in cases),
        gate_S=sum(r["gate_S"] for r in cases),
        baseline_S=sum(r["baseline_S"] for r in cases),
        baseline_true_answers=sum(r["answer_true"] for r in cases),
        lexical=sum(r["lexical"] for r in cases),
        rewrite_tokens=sum(r["rewrite_tokens"] for r in cases),
        answer_tokens=sum(r["answer_tokens"] for r in cases),
        saved_tokens=sum(r["rewrite_tokens"] + r["answer_tokens"] for r in cases),
    )


def main():
    prompts = {k: author_module(k, f"prompts/{k}_FactKG.py") for k in ("rewrite", "answer")}
    demo_text = {canonical(e["query"]).rstrip(".!? ") for p in prompts.values() for e in p.examples}
    pool = keyed(OUT / "paired-pools.jsonl", "id")
    pairs = keyed(OUT / "paired.jsonl", "id")
    evidence_reviews = keyed(OUT / "paired-judge.jsonl", "key")
    report = {}
    all_pairs = set()
    all_ids = set()
    for split in ("dev", "test", "reserve"):
        manifest, f = split_paths(split)
        sid = json.loads(manifest.read_text())
        raw = {
            digest(q): (q, r)
            for q, r in load_split("test" if split == "reserve" else split).items()
        }
        groups = {tuple(sorted(raw[i][1]["Entity_set"])) for i in sid}
        if (
            len(set(sid)) != len(sid)
            or len(groups) != len(sid)
            or groups & all_pairs
            or set(sid) & all_ids
        ):
            raise ValueError("Cohort overlap")
        all_pairs.update(groups)
        all_ids.update(sid)
        review = keyed(OUT / f"{split}-judge.jsonl", "key")
        rewrites = keyed(OUT / f"{split}-rewrite.jsonl", "id")
        hits = keyed(f, "id")
        ids = {k for k, r in pairs.items() if r["split"] == split}
        if not (
            ids == set(hits) == set(rewrites) == {k for k, r in pool.items() if r["split"] == split}
        ) or ids - set(sid):
            raise ValueError("Missing or extraneous paired case")
        comparison = []
        for i in sorted(ids):
            q, r = raw[i]
            row = hits[i]
            baseline = pairs[i]
            rewrite = rewrites[i]
            if (
                not (q == row["claim"] == baseline["claim"] == pool[i]["claim"])
                or row["gold"] != r["Label"][0]
            ):
                raise ValueError("Input mismatch")
            if rewrite["prompt_hash"] != digest(prompts["rewrite"].get(q, shot=12)):
                raise ValueError("Non-author rewrite input")
            (fact,) = row["facts"]
            if fact not in pool[i]["facts"] or any(
                t not in pool[i]["facts"] for t in baseline["directed_evidence"]
            ):
                raise ValueError("Evidence absent from shared graph")
            words = re.findall(r"\b(true|false)\b", baseline["answer"], re.I)
            for use in (rewrite["usage"], baseline["usage"]):
                if (
                    use["total_tokens"] != use["prompt_tokens"] + use["completion_tokens"]
                    or use["total_tokens"] <= 0
                ):
                    raise ValueError("Invalid reported token usage")
            comparison.append(
                dict(
                    id=i,
                    fact=fact,
                    gold=row["gold"],
                    lexical=row["literal"],
                    gate_S=decision(review, q, row["facts"]) == "S",
                    baseline_S=decision(evidence_reviews, q, baseline["directed_evidence"]) == "S",
                    answer_true=bool(words and words[-1].lower() == "true"),
                    rewrite_tokens=rewrite["usage"]["total_tokens"],
                    answer_tokens=baseline["usage"]["total_tokens"],
                    demo=canonical(q).rstrip(".!? ") in demo_text,
                )
            )
        demo_ids = [i for i in sid if canonical(raw[i][0]).rstrip(".!? ") in demo_text]
        clean = [r for r in comparison if not r["demo"]]
        metrics = stats(comparison)
        report[split] = dict(
            n=len(sid),
            positive=sum(raw[i][1]["Label"][0] for i in sid),
            unchanged=len(sid) - len(ids),
            cohort_demo_ids=demo_ids,
            **metrics,
            gold_and_S_pass=all(r["gate_S"] and r["gold"] for r in comparison)
            and metrics["distinct_facts"] >= 6,
            without_author_examples=dict(n=len(sid) - len(demo_ids), **stats(clean)),
            judgment_tokens=sum(r["tokens"] for r in review.values())
            + sum(
                evidence_reviews[
                    packet_item(pairs[i]["claim"], pairs[i]["directed_evidence"])["key"]
                ]["tokens"]
                for i in ids
            ),
        )
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
