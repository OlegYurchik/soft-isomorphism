"""Blindly judge unique evidence packets and reconcile the paired FactKG experiment."""

import argparse
import json
from collections import Counter

from factkg_e1_pilot import digest, read_jsonl
from factkg_h11_semantic_proof import MODEL, SYSTEM, grade, packet_item, validate_result
from factkg_h11_two_conditions import load_split
from factkg_role_holdout_inputs import FROZEN, OUT
from factkg_role_holdout_search import ARMS
from factkg_simgrag_certificate import author_module
from hotpotqa_compare import exact_binary_pvalue


def keyed(path, key="id"):
    rows = read_jsonl(path)
    result = {r[key]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate records in {path}")
    return result


def inputs():
    cases = keyed(FROZEN)
    patterns, pools, base, runs = (
        keyed(OUT / f"{n}.jsonl") for n in ("patterns", "pools", "simgrag", "runs")
    )
    if not all(rows.keys() == cases.keys() for rows in (patterns, pools, base, runs)):
        raise ValueError("Incomplete paired cases")
    prompts = author_module("rewrite", "prompts/rewrite_FactKG.py")
    packets = {}
    refs = {}
    for uid, c in cases.items():
        p = patterns[uid]
        if uid != digest(c["claim"]) or p["prompt_hash"] != digest(
            prompts.get(c["claim"], shot=12)
        ):
            raise ValueError("Wrong question or rewrite prompt")
        usage = p["usage"]
        if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
            raise ValueError("Invalid API token counts")
        physical = {tuple(t) for t in pools[uid]["facts"]}
        if len(physical) > 256 or len(physical) != len(pools[uid]["facts"]):
            raise ValueError("Bad common graph")
        arms = runs[uid]["arms"]
        if set(arms) != set(ARMS):
            raise ValueError("Missing arm")
        refs[uid] = {}
        for name, value in arms.items():
            fs = {tuple(t) for t in value["facts"]}
            if (
                not fs <= physical
                or len(fs) != len(value["facts"])
                or len(fs) > 4
                or not 0 <= value["reads"] <= 64
            ):
                raise ValueError("Evidence or read budget violated")
            change = value["change"]
            if change and (not {tuple(t) for t in change["path"]} <= fs or change["gain"] <= 0):
                raise ValueError("Invalid replacement")
            if not change and fs != {tuple(t) for t in arms["simgrag"]["facts"]}:
                raise ValueError("Unexplained change")
            item = packet_item(c["claim"], value["facts"])
            packets[item["key"]] = item
            refs[uid][name] = item["key"]
    return cases, patterns, pools, base, runs, packets, refs


def main(step):
    cases, pats, pools, base, runs, packets, refs = inputs()
    path = OUT / "judgments.jsonl"
    if step == "judge":
        with path.open("a") as out:
            grade(packets, out)
        return
    js = keyed(path, "key")
    if js.keys() != packets.keys():
        raise ValueError("Missing blind verdicts")
    for record in js.values():
        validate_result(record)
        if record["version"] != digest(SYSTEM + MODEL):
            raise ValueError("Judge version mismatch")
    raw = load_split("dev")
    gold = {i: raw[r["claim"]]["Label"][0] for i, r in cases.items()}

    def sufficient(i, arm):
        return js[refs[i][arm]]["label"] == "S"

    def total(rows, field):
        return sum(r[field] for r in rows.values())

    result = dict(
        n=len(cases),
        positive=sum(gold.values()),
        negative=len(cases) - sum(gold.values()),
        patterns_nonempty=sum(bool(v["graph"]) for v in pats.values()),
        pattern_tokens=sum(v["usage"]["total_tokens"] for v in pats.values()),
        nonempty_pools=sum(bool(v["facts"]) for v in pools.values()),
        pool_facts=sum(len(p["facts"]) for p in pools.values()),
        index_input_edges=total(pools, "index_input_edges"),
        index_seconds=total(pools, "seconds"),
        author_search_seconds=total(base, "seconds"),
        author_reads=total(base, "reads"),
        author_failures=dict(Counter(e for b in base.values() for e in b["errors"])),
        stars=sum(r["star"] is not None for r in runs.values()),
        common_choice_prep_seconds=total(runs, "choice_prep_seconds"),
        judge_packets=len(js),
        judge_calls=sum(v["tokens"] > 0 for v in js.values()),
        judge_tokens=total(js, "tokens"),
        arms={},
        paired={},
    )
    for arm in ARMS:
        rows = [r["arms"][arm] for r in runs.values()]
        result["arms"][arm] = dict(
            full_true=sum(bool(gold[i]) and sufficient(i, arm) for i in cases),
            erroneous_S_false=sum(not gold[i] and sufficient(i, arm) for i in cases),
            false_nonempty=sum(not gold[i] and bool(runs[i]["arms"][arm]["facts"]) for i in cases),
            nonempty=sum(bool(a["facts"]) for a in rows),
            eligible=sum(bool(a["leaves"]) for a in rows),
            explored_any_path=sum(bool(a["tested_paths"]) for a in rows),
            path_candidates=sum(a["tested_paths"] for a in rows),
            replacements=sum(bool(a["change"]) for a in rows),
            changed_vs_simgrag=sum(r[arm] != r["simgrag"] for r in refs.values()),
            extra_reads=sum(a["reads"] for a in rows),
            max_extra_reads=max(a["reads"] for a in rows),
            extra_seconds=sum(a["seconds"] for a in rows),
        )
        if arm == "role":
            continue
        wins = [i for i in cases if gold[i] and sufficient(i, "role") and not sufficient(i, arm)]
        losses = [i for i in cases if gold[i] and not sufficient(i, "role") and sufficient(i, arm)]
        result["paired"][arm] = dict(
            wins=wins,
            losses=losses,
            p=exact_binary_pvalue(len(wins), len(losses)),
            changed_evidence=sum(v[arm] != v["role"] for v in refs.values()),
            new_false=[
                i for i in cases if not gold[i] and sufficient(i, "role") and not sufficient(i, arm)
            ],
            removed_false=[
                i for i in cases if not gold[i] and not sufficient(i, "role") and sufficient(i, arm)
            ],
        )
    selected = [r["arms"] for r in runs.values() if r["arms"]["role"]["leaves"]]
    result["role_and_weak_different_when_both_selected"] = sum(
        a["role"]["leaves"] != a["weak"]["leaves"] for a in selected
    )
    # Diagnostic upper bound on structural availability inside the common graph.
    # No labels or additional edges can affect the already frozen runs.
    structural = Counter()
    attribution = Counter()
    for uid, run in runs.items():
        arms = run["arms"]
        star = run["star"]
        if not star:
            continue
        centre, spokes = star[2], run["star"][4]
        reserved = {centre, *(edge[0] for edge in spokes)}
        adjacent = {}
        for h, _, t in pools[uid]["facts"]:
            adjacent.setdefault(h, set()).add(t)
            adjacent.setdefault(t, set()).add(h)
        with_path = {
            edge[0]
            for edge in spokes
            if any(
                not mid.startswith('"') for mid in (adjacent[centre] & adjacent[edge[0]]) - reserved
            )
        }
        structural["star_any_branch_has_path"] += bool(with_path)
        for arm in ("role", "weak"):
            visited = set(arms[arm]["leaves"])
            structural[arm + "_chosen_branch_has_path"] += bool(visited & with_path)
            structural[arm + "_path_available_but_no_path_with_budget"] += bool(
                visited & with_path and not arms[arm]["tested_paths"]
            )
        if not arms["role"]["leaves"]:
            group = "no_swap"
        elif arms["role"]["leaves"] == arms["weak"]["leaves"]:
            group = "same_leaf"
        else:
            group = "different_leaf"
        attribution[group + "_cases"] += 1
        attribution[group + "_different_evidence"] += refs[uid]["role"] != refs[uid]["weak"]
        attribution[group + "_positive_S_difference"] += bool(gold[uid]) * (
            int(sufficient(uid, "role")) - int(sufficient(uid, "weak"))
        )
    result["path_availability"] = dict(structural)
    result["branch_attribution"] = dict(attribution)
    result["any_arm_full_true"] = sum(
        gold[i] and any(sufficient(i, a) for a in ARMS) for i in cases
    )
    result["success"] = all(
        len(result["paired"][a]["wins"]) > len(result["paired"][a]["losses"])
        and result["paired"][a]["p"] < 0.05
        and result["arms"]["role"]["erroneous_S_false"] <= result["arms"][a]["erroneous_S_false"]
        for a in ("simgrag", "weak")
    )
    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("judge", "score"))
    main(cli.parse_args().step)
