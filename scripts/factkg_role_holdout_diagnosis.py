"""Audit all reached paths and the other branches on missed positive claims."""

import argparse
import json
from collections import Counter, defaultdict

from factkg_e1_pilot import read_jsonl, write_jsonl
from factkg_h11_semantic_proof import MODEL, SYSTEM, digest, grade, packet_item, validate_result
from factkg_h11_two_conditions import load_split
from factkg_role_holdout_inputs import OUT
from factkg_role_holdout_score import inputs, keyed
from factkg_role_holdout_search import path_options, substitute


def investigate(step):
    cases, _, pools, _, runs, _, refs = inputs()
    original = keyed(OUT / "judgments.jsonl", "key")
    raw = load_split("dev")
    packets = {}
    candidates = []
    per_case = {}
    for uid, q in cases.items():
        claim = q["claim"]
        baseline = original[refs[uid]["simgrag"]]["label"]
        gold = raw[claim]["Label"][0]
        per_case[uid] = (gold, baseline)
        row = runs[uid]
        star = row["star"]
        if not star:
            continue
        miss = gold and baseline != "S"
        chosen = row["arms"]["role"]["leaves"]
        centre = star[2]
        roles = [(n, t, r, tuple(f)) for n, t, r, f in star[4]]
        base = [tuple(t) for t in row["arms"]["simgrag"]["facts"]]
        adj = defaultdict(list)
        for t in pools[uid]["facts"]:
            for n in dict.fromkeys((t[0], t[2])):
                adj[n].append(tuple(t))
        reserved = {centre, *(r[0] for r in roles)}
        tested = 0
        for leaf, _, _, old in roles:
            targeted = leaf in chosen
            if not (targeted or miss):
                continue
            options, reads = path_options(centre, leaf, reserved, 64, adj)
            if targeted:
                tested += len(options)
                if reads != row["arms"]["role"]["reads"]:
                    raise ValueError("Different adjacency budget")
            for _, x, y in options:
                item = packet_item(claim, substitute(base, roles, old, x, y))
                packets[item["key"]] = item
                candidates.append(
                    dict(
                        id=uid,
                        leaf=leaf,
                        role_branch=targeted,
                        path=[list(x), list(y)],
                        key=item["key"],
                    )
                )
        if tested != row["arms"]["role"]["tested_paths"]:
            raise ValueError("Different candidate pool")
    extra = {k: v for k, v in packets.items() if k not in original}
    path = OUT / "diagnostic-judgments.jsonl"
    if step == "judge":
        write_jsonl(OUT / "diagnostic-paths.jsonl", candidates)
        write_jsonl(OUT / "diagnostic-packets.jsonl", [packets[k] for k in sorted(packets)])
        print("Extra blind packets:", len(extra), flush=True)
        with path.open("a") as out:
            grade(extra, out)
        return
    if candidates != read_jsonl(OUT / "diagnostic-paths.jsonl") or [
        packets[k] for k in sorted(packets)
    ] != read_jsonl(OUT / "diagnostic-packets.jsonl"):
        raise ValueError("Diagnostic packet changed")
    supplemental = keyed(path, "key")
    if extra.keys() != supplemental.keys():
        raise ValueError("Missing or extraneous judgments")
    for record in supplemental.values():
        validate_result(record)
        if record["version"] != digest(SYSTEM + MODEL):
            raise ValueError("Judge version mismatch")
    reviews = {**original, **supplemental}
    rows = defaultdict(list)
    for c in candidates:
        rows[c["id"]].append(c)
    result = {
        "diagnostic_tokens": sum(r["tokens"] for r in supplemental.values()),
        "new_requests": len(extra),
        "raw_options_considered": len(candidates),
    }
    for cohort in ("role_branch", "any_branch_on_missed_true"):
        counts = Counter()
        recoverable = []
        for uid, (gold, baseline) in per_case.items():
            if cohort == "any_branch_on_missed_true" and not (gold and baseline != "S"):
                continue
            counts["cohort"] += 1
            opts = [c for c in rows[uid] if cohort != "role_branch" or c["role_branch"]]
            labels = [reviews[c["key"]]["label"] for c in opts]
            counts["path_candidates"] += len(opts)
            counts["cases_with_paths"] += bool(opts)
            counts["positive_cases_with_paths"] += bool(gold and opts)
            counts["missed_true_with_paths"] += bool(gold and baseline != "S" and opts)
            counts["previously_full_true_with_paths"] += bool(gold and baseline == "S" and opts)
            counts["false_cases_with_any_S_path"] += not gold and "S" in labels
            counts["positive_cases_with_any_S_path"] += gold and "S" in labels
            if gold and baseline != "S" and "S" in labels:
                recoverable.append(uid)
        result[cohort] = {**counts, "recoverable": recoverable}
    (OUT / "diagnosis.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("judge", "score"))
    investigate(cli.parse_args().step)
