"""Measure whether a development-calibrated graph-match cost can gate the H11 reader."""

import argparse
import ast
import hashlib
import json
import math
import pickle
from collections import Counter
from pathlib import Path

from factkg_e1_pilot import digest, read_jsonl
from factkg_h11_unknown_fallback import evidence_hash
from hotpotqa_compare import exact_binary_pvalue

DATA = Path("data/evaluation")
FRESH = DATA / "h11-fact-or-fiction"
AUTHOR = DATA / "fact-or-fiction-author/chatgpt/test"
OUT = Path("docs/benchmarks/h11-cost-gate")
MODEL = "iairlab/qwen3.8-27b"
AUTHOR_HASHES = [
    "182008570b057c603b151bac740c5b301a23672310e14da9b785052970f495a4",
    "373b2bcb3c3b4659a811b2d374c997ee749d0d7651e79260fa0f40d6c8a69133",
    "6f1d0cc27172136323cd6863afe17b7e8dde26034f1f8621b754d6ec1dab3ea5",
    "7556e83cca97ba8a3cbef87fa0fea3bbc56722af5696192f3903a98009d2fc71",
]


def author_text(path, checksum):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Unexpected reference file: {path}")
    return raw.decode()


def questions():
    rows = author_text(AUTHOR / "all_questions_100.txt", AUTHOR_HASHES[0]).splitlines()
    result = []
    for i, line in enumerate(rows, 1):
        number, text = line.split(". ", 1)
        if int(number) != i:
            raise ValueError("Reference question numbering changed")
        result.append(text)
    if len(set(result)) != 100 or len(result) != 100:
        raise ValueError("Expected 100 unique questions")
    return result


def author_answers():
    claims = questions()
    predictions = {digest(q): [] for q in claims}
    for run, sha in enumerate(AUTHOR_HASHES[1:], 1):
        path = AUTHOR / "sub_100" / f"answers_n1_r{run}.txt"
        answers = ast.literal_eval(author_text(path, sha))
        if sorted(row[0] for row in answers) != list(range(1, 101)):
            raise ValueError(f"Incomplete reference run {run}")
        for i, label, _ in answers:
            if type(label) is not bool:
                raise ValueError(f"Non-binary reference label in run {run}")
            predictions[digest(claims[i - 1])].append(str(label).upper())
    return predictions


def prepare():
    (FRESH / "input").mkdir(parents=True, exist_ok=True)
    (FRESH / "extract").mkdir(exist_ok=True)
    (FRESH / "input/factkg_test.pickle").write_bytes(pickle.dumps(dict.fromkeys(questions(), {})))
    (FRESH / "extract/relations.json").write_text("[]")


def by_id(path):
    rows = read_jsonl(path)
    index = {r["id"]: r for r in rows}
    if len(rows) != len(index):
        raise ValueError(f"Duplicate claim in {path}")
    return index


def collect(split, extracts, reader, matches, arm, n):
    b1 = by_id(reader / "b1-predictions.jsonl")
    fallback = by_id(reader / f"{arm.lower()}-predictions.jsonl")
    graphs = by_id(extracts / "extract.jsonl")
    matched = by_id(matches)
    unknown = {i for i, r in b1.items() if r["verdict"] == "UNKNOWN"}
    if (
        len(b1) != n
        or set(b1) != set(graphs)
        or set(fallback) != unknown
        or not unknown <= matched.keys()
    ):
        raise ValueError(f"Unpaired records in {split}")
    cases = []
    for i, base in sorted(b1.items()):
        extraction = graphs[i]
        if (
            base["model"] != MODEL
            or extraction["extract_model"] != MODEL
            or digest(extraction["text"]) != i
        ):
            raise ValueError(f"Model or text mismatch in {i}")
        row = dict(
            split=split,
            id=i,
            gold=str(base["gold"]).upper(),
            b1=base["verdict"],
            base_tokens=sum(u["tokens"]["total_tokens"] for u in extraction["usage"])
            + base["usage"].get("total_tokens", 0),
            fallback="UNKNOWN",
            cost=None,
            extra_tokens=0,
        )
        if i in unknown:
            r = fallback[i]
            match = matched[i]["match"] if arm == "full" else matched[i]["arms"]["H10"]
            if (
                r["model"] != MODEL
                or r["gold"] != base["gold"]
                or r["arm"] != arm
                or r["evidence_sha256"] != evidence_hash(match["evidence"])
            ):
                raise ValueError(f"Different fallback input in {i}")
            row.update(fallback=r["verdict"], cost=match["cost"])
            if r["evidence_sha256"] != base["evidence_sha256"]:
                row["extra_tokens"] = r["usage"].get("total_tokens", 0)
        cases.append(row)
    return cases


def pack():
    cases = []
    for name, run in [("dev", "dev-500-confirm"), ("test", "test-500")]:
        cases.extend(
            collect(
                name,
                DATA / f"h11-{run}-extract",
                DATA / f"h11-{run}-reader",
                DATA / f"h11-{run}-h10/retrieval.jsonl",
                "H10",
                500,
            )
        )
    pinned = by_id(DATA / "h11-pin-dev/reader/pinned-predictions.jsonl")
    pinned_matches = by_id(DATA / "h11-pin-dev/pinned.jsonl")
    base_dev = by_id(DATA / "h11-dev-500-confirm-reader/b1-predictions.jsonl")
    expected = {r["id"] for r in cases if r["split"] == "dev" and r["b1"] == "UNKNOWN"}
    if pinned.keys() != expected or pinned_matches.keys() != expected:
        raise ValueError("Incomplete pinned development experiment")
    for r in cases:
        if r["split"] != "dev" or r["b1"] != "UNKNOWN":
            continue
        i = r["id"]
        pred, match = pinned[i], pinned_matches[i]
        sha = pred["evidence_sha256"]
        if (
            pred["model"] != MODEL
            or pred["arm"] != "pinned"
            or str(pred["gold"]).upper() != r["gold"]
            or sha != evidence_hash(match["match"]["evidence"])
        ):
            raise ValueError(f"Different pinned reader input in {i}")
        extra = 0 if sha == base_dev[i]["evidence_sha256"] else pred["usage"].get("total_tokens", 0)
        r.update(pinned=pred["verdict"], pinned_tokens=extra, pin_conflict=match["conflict"])
    external = author_answers()
    fresh = collect(
        "external", FRESH / "extract", FRESH / "reader", FRESH / "match/full.jsonl", "full", 100
    )
    if {r["id"] for r in fresh} != external.keys():
        raise ValueError("Foreign external sample")
    for r in fresh:
        r["author"] = external[r["id"]]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "cases.jsonl").open("w") as stream:
        for r in cases + fresh:
            stream.write(json.dumps(r, separators=(",", ":")) + "\n")


def calibrate(rows):
    eligible = [r for r in rows if r["b1"] == "UNKNOWN"]
    worst_valid = max(
        r["cost"]
        for r in eligible
        if r["fallback"] == r["gold"] and r["cost"] is not None and math.isfinite(r["cost"])
    )
    labels = Counter(r["gold"] for r in eligible)
    majority = max(("FALSE", "TRUE"), key=labels.__getitem__)
    return worst_valid, majority


def accept(cost, threshold):
    return cost is None or not math.isfinite(cost) or cost <= threshold


def tally(predictions, gold):
    known = sum(p != "UNKNOWN" for p in predictions)
    correct = sum(p == g for p, g in zip(predictions, gold, strict=True))
    return dict(
        correct=correct,
        wrong=known - correct,
        unknown=len(gold) - known,
        answered_accuracy=correct / known if known else None,
    )


def paired(a, b, gold):
    delta = [int(x == z) - int(y == z) for x, y, z in zip(a, b, gold, strict=True)]
    wins, losses = delta.count(1), delta.count(-1)
    return dict(wins=wins, losses=losses, p=exact_binary_pvalue(wins, losses))


def assess(rows, threshold, majority):
    base = [r["b1"] for r in rows]
    gold = [r["gold"] for r in rows]
    full = [v if v != "UNKNOWN" else r["fallback"] for v, r in zip(base, rows, strict=True)]
    keep = [accept(r["cost"], threshold) for r in rows]
    gated = [v if k else b for v, k, b in zip(full, keep, base, strict=True)]
    base_tokens = sum(r["base_tokens"] for r in rows)
    costs = [r["extra_tokens"] for r in rows]
    before, after = sum(costs), sum(c for c, k in zip(costs, keep, strict=True) if k)
    result = {}
    for name, arm, extra in [("B1", base, 0), ("H11", full, before), ("gate", gated, after)]:
        result[name] = dict(**tally(arm, gold), tokens=base_tokens + extra, extra_tokens=extra)
    gained = result["H11"]["correct"] - result["B1"]["correct"]
    saved_correct = result["gate"]["correct"] - result["B1"]["correct"]
    avoided = result["H11"]["wrong"] - result["gate"]["wrong"]
    result.update(
        n=len(rows),
        full_vs_b1=paired(full, base, gold),
        saved_reader_calls=sum(c > 0 and not k for c, k in zip(costs, keep, strict=True)),
        avoided_wrong=avoided,
        lost_correct=gained - saved_correct,
        pass_gate=bool(
            before
            and (before - after) / before >= 0.1
            and gained
            and saved_correct / gained >= 0.9
            and avoided >= 1
        ),
    )
    forced = {}
    for name, arm in [("B1", base), ("H11", full)]:
        forced[name] = [v if v != "UNKNOWN" else majority for v in arm]
    result["forced_correct"] = {k: tally(a, gold)["correct"] for k, a in forced.items()}
    result["forced_h11_vs_b1"] = paired(forced["H11"], forced["B1"], gold)
    result["fallback_vs_gold"] = {
        v: dict(Counter(r["gold"] for r in rows if r["b1"] == "UNKNOWN" and r["fallback"] == v))
        for v in ("TRUE", "FALSE", "UNKNOWN")
    }
    if rows[0]["split"] == "dev":
        pinned = [r["pinned"] if r["b1"] == "UNKNOWN" else r["b1"] for r in rows]
        extra = sum(r.get("pinned_tokens", 0) for r in rows)
        result["pinned"] = dict(
            **tally(pinned, gold),
            tokens=base_tokens + extra,
            extra_tokens=extra,
            conflicts=sum(r.get("pin_conflict", False) for r in rows),
            vs_h11=paired(pinned, full, gold),
        )
    if "author" in rows[0]:
        result["external_runs"] = []
        for run in range(3):
            ref = [r["author"][run] for r in rows]
            result["external_runs"].append(
                dict(
                    correct=tally(ref, gold)["correct"],
                    h11_vs_ref=paired(full, ref, gold),
                    binary_h11_vs_ref=paired(forced["H11"], ref, gold),
                )
            )
    return result


def score():
    data = read_jsonl(OUT / "cases.jsonl")
    slices = {s: [r for r in data if r["split"] == s] for s in ("dev", "test", "external")}
    old = {r["id"] for r in slices["test"] + slices["dev"]}
    slices["external_new"] = [r for r in slices["external"] if r["id"] not in old]
    if [len(v) for v in slices.values()] != [500, 500, 100, 93] or len(old) != 1000:
        raise ValueError("Unexpected overlap between calibration and evaluation")
    threshold, majority = calibrate(slices["dev"])
    report = dict(
        cost_threshold=threshold,
        binary_default=majority,
        results={k: assess(v, threshold, majority) for k, v in slices.items()},
    )
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("prepare", "pack", "score"))
    step = cli.parse_args().step
    {"prepare": prepare, "pack": pack, "score": score}[step]()
