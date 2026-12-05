"""Recompute the paired natural-claim and object-level controlled metrics offline."""

import argparse
import json
from collections import Counter

from factkg_e1_pilot import norm, read_jsonl
from factkg_h11_cost_gate import paired
from factkg_h11_endpoint_type import ARMS, predicate_type
from factkg_h11_shared_score import pack, path_checks, summarize
from factkg_h11_type_sample import MANIFEST, OUT, WORK
from hotpotqa_compare import exact_binary_pvalue


def event_values(facts, item, *, surface_place):
    """Secondary audit: allow the two DBpedia predicate spellings for each event."""
    event = item["event"]
    dates, places = (
        ({"birthDate", "dateOfBirth"}, {"birthPlace", "placeOfBirth"})
        if event == "birth"
        else ({"deathDate", "dateOfDeath"}, {"deathPlace", "placeOfDeath"})
    )
    targets = [(p, v) for s, p, v in facts if s == item["subject"]]
    return any(p in dates and v == item["date"] for p, v in targets) and any(
        p in places
        and (v == item["place"] or (surface_place and norm(v.strip('"')) == norm(item["place"])))
        for p, v in targets
    )


def score():
    manifest = json.loads(MANIFEST.read_text())
    rows = read_jsonl(OUT / "cases.jsonl")
    if [r["id"] for r in rows] != [r["id"] for r in manifest]:
        raise ValueError("Incorrect natural cohort")
    gold = [r["gold"] for r in rows]
    predictions, stats = {}, {}
    fallbacks = [r for r in rows if r["b1"] == "UNKNOWN"]
    for a in ("B1", "full", *ARMS):
        predictions[a], stats[a] = summarize(rows, a)
        if a in ARMS:
            stats[a]["selected_pairs"] = sum(bool(r["arms"][a]["supports"]) for r in fallbacks)
    pairs = {}
    for b in ("full", "strict", "loose", "typed-independent"):
        comp = paired(predictions["typed"], predictions[b], gold)
        comp["changed_verdict"] = sum(
            x != y for x, y in zip(predictions["typed"], predictions[b], strict=True)
        )
        comp["changed_evidence"] = sum(
            r["arms"]["typed"]["facts"] != r["arms"][b]["facts"] for r in fallbacks
        )
        diff = [
            sum(path_checks(r, "typed")) - sum(path_checks(r, b))
            for r in fallbacks
            if r["gold"] == "TRUE"
        ]
        wins, losses = sum(v > 0 for v in diff), sum(v < 0 for v in diff)
        comp["path_gain_claims"], comp["path_loss_claims"], comp["path_sign_p"] = (
            wins,
            losses,
            exact_binary_pvalue(wins, losses),
        )
        pairs[b] = comp
    criteria = {
        b: dict(
            path_gain=stats["typed"]["paths_covered"] > stats[b]["paths_covered"],
            correct_gain=stats["typed"]["correct"] > stats[b]["correct"],
            no_extra_errors=stats["typed"]["wrong"] <= stats[b]["wrong"],
            paired_significant=pairs[b]["p"] < 0.05,
        )
        for b in ("full", "strict", "loose")
    }
    cost_ok = stats["typed"]["total_tokens"] <= 1.05 * stats["full"]["total_tokens"]
    weak = Counter(
        predicate_type(h["fact"][1])
        for r in fallbacks
        for h in r["arms"]["typed"]["supports"]
        if h["score"] < 0.55
    )
    data = dict(
        n=len(rows),
        gold_counts=dict(Counter(gold)),
        with_candidate_centres=sum(bool(r["centres"]) for r in manifest),
        with_single_candidate=sum(len(r["centres"]) == 1 for r in manifest),
        valid_extractions=sum(r["valid_graph"] for r in rows),
        fallback=len(fallbacks),
        two_anchors=sum(r["trace"]["two_anchors"] for r in fallbacks),
        selected_weak_types=dict(weak),
        arms=stats,
        typed_vs=pairs,
        criteria=criteria,
        cost_ok=cost_ok,
        confirmed=cost_ok and all(all(v.values()) for v in criteria.values()),
    )
    (OUT / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    design = json.loads((OUT / "probe-manifest.json").read_text())
    items = {v["subject"]: v for v in design}
    probe = read_jsonl(OUT / "probe-cases.jsonl")
    expected = {(v["subject"], v["event"], tag) for v in design for tag in (True, False)}
    if (
        not design
        or len({v["subject"] for v in design}) != len(design)
        or len(probe) != len(expected)
        or {(v["subject"], v["event"], v["positive"]) for v in probe} != expected
    ):
        raise ValueError("Incomplete controlled object pairs")
    by_group = {}
    for g in ("all", "birth", "death"):
        group = [r for r in probe if g == "all" or r["event"] == g]
        pos = [r for r in group if r["positive"]]
        neg = [r for r in group if not r["positive"]]
        by_group[g] = dict(
            positive=len(pos),
            crossed=len(neg),
            arms={
                a: dict(
                    exact_positive=sum(r["arms"][a]["exact"] for r in pos),
                    joined_positive=sum(r["arms"][a]["joined"] for r in pos),
                    joined_crossed=sum(r["arms"][a]["joined"] for r in neg),
                    correct_subject=sum(
                        bool(r["arms"][a]["facts"])
                        and all(t[0] == r["subject"] for t in r["arms"][a]["facts"])
                        for r in pos
                    ),
                    alias_predicates_exact_values=sum(
                        event_values(
                            r["arms"][a]["facts"], items[r["subject"]], surface_place=False
                        )
                        for r in pos
                    ),
                    alias_predicates_surface_place=sum(
                        event_values(r["arms"][a]["facts"], items[r["subject"]], surface_place=True)
                        for r in pos
                    ),
                )
                for a in ARMS
            },
        )
        for b in ("strict", "loose"):
            wins = sum(r["arms"]["typed"]["exact"] and not r["arms"][b]["exact"] for r in pos)
            losses = sum(r["arms"][b]["exact"] and not r["arms"]["typed"]["exact"] for r in pos)
            by_group[g]["typed_vs_" + b] = dict(
                wins=wins, losses=losses, p=exact_binary_pvalue(wins, losses)
            )
    (OUT / "probe-summary.json").write_text(json.dumps(by_group, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("pack", "score"))
    if cli.parse_args().step == "pack":
        ids = [r["id"] for r in json.loads(MANIFEST.read_text())]
        pack(WORK, OUT, ids, ("full", *ARMS), "typed")
    else:
        score()
