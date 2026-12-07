"""Pack authenticated reader outputs and score the shared-vertex trial without model calls."""

import argparse
import json
import pickle
from collections import Counter

from factkg_e1_pilot import digest, read_jsonl, write_jsonl
from factkg_e4_experiment import has_annotated_path
from factkg_h11_contradiction import FACTKG
from factkg_h11_cost_gate import MODEL, by_id, paired, tally
from factkg_h11_shared_sample import MANIFEST, OUT, WORK
from factkg_h11_shared_vertex import query_stars
from factkg_h11_unknown_fallback import evidence_hash
from hotpotqa_compare import exact_binary_pvalue

ARMS = ("full", "independent", "shared")


def usage(tokens):
    ins = tokens.get("prompt_tokens", 0)
    outs = tokens.get("completion_tokens", 0)
    if ins + outs != tokens.get("total_tokens", 0):
        raise ValueError("Unreconciled token ledger")
    return [ins, outs]


def pack(work=WORK, out=OUT, ids=None, arms=ARMS, trace_arm="shared"):
    b1 = by_id(work / "reader/b1-predictions.jsonl")
    extraction = by_id(work / "extract/extract.jsonl")
    if ids is None:
        ids = json.loads(MANIFEST.read_text())
        if len(ids) != 180:
            raise ValueError("Invalid shared-vertex manifest")
    if not (ids and len(ids) == len(set(ids)) and b1.keys() == extraction.keys() == set(ids)):
        raise ValueError("Unpaired frozen claims")
    unknown = {i for i in ids if b1[i]["verdict"] == "UNKNOWN"}
    matched = {a: by_id(work / f"match/{a}.jsonl") for a in arms}
    predictions = {a: by_id(work / f"reader/{a}-predictions.jsonl") for a in arms}
    if any(matched[a].keys() != unknown or predictions[a].keys() != unknown for a in arms):
        raise ValueError("Missing or unexpected fallback")
    with (FACTKG / "factkg_dev.pickle").open("rb") as stream:
        gold = {digest(q): v for q, v in pickle.load(stream).items()}
    cases = []
    for i in ids:
        e, base, label = extraction[i], b1[i], gold[i]["Label"][0]
        if (
            digest(e["text"]) != i
            or e["extract_model"] != MODEL
            or base["model"] != MODEL
            or base["gold"] != label
            or base["arm"] != "B1"
        ):
            raise ValueError("Claim, label or model mismatch")
        rec = dict(
            id=i,
            gold=str(label).upper(),
            b1=base["verdict"],
            b1_evidence_sha=base["evidence_sha256"],
            valid_graph=bool(e["valid_views"]),
            max_focus_degree=max((len(v) for _, v in query_stars(e["graph"])), default=-1),
            extract_usage=usage(e["usage"][0]["tokens"]),
            b1_usage=usage(base["usage"]),
        )
        if i in unknown:
            rec.update(
                claim=e["text"],
                query_graph=e["graph"],
                annotation=gold[i]["Evidence"],
                trace=matched[trace_arm][i]["trace"],
                arms={},
            )
            for a in arms:
                m, pred = matched[a][i], predictions[a][i]
                facts = m["match"]["evidence"]
                if (
                    pred["arm"] != a
                    or pred["model"] != MODEL
                    or pred["gold"] != label
                    or pred["evidence_sha256"] != evidence_hash(facts)
                    or m["text"] != e["text"]
                    or len(facts) != rec["trace"]["budget"]
                ):
                    raise ValueError("Model, evidence or budget mismatch")
                rec["arms"][a] = dict(
                    facts=facts,
                    verdict=pred["verdict"],
                    usage=[0, 0]
                    if pred["evidence_sha256"] == base["evidence_sha256"]
                    else usage(pred["usage"]),
                    supports=m.get("supports", []),
                )
        cases.append(rec)
    write_jsonl(out / "cases.jsonl", cases)


def selected_arm(row, arm):
    if arm == "independent_on_shared":
        return "independent" if row["trace"]["shared_candidate"] else "full"
    return arm


def path_checks(row, arm):
    facts = row["arms"][selected_arm(row, arm)]["facts"]
    return [
        has_annotated_path(v, path, facts)
        for v, paths in row["annotation"].items()
        for path in paths
        if path
    ]


def summarize(rows, arm):
    predictions, inputs, outputs = [], 0, 0
    covered = total = at_least_one = complete = annotated = 0
    for r in rows:
        inputs += r["extract_usage"][0] + r["b1_usage"][0]
        outputs += r["extract_usage"][1] + r["b1_usage"][1]
        answer = r["b1"]
        if answer == "UNKNOWN" and arm != "B1":
            a = r["arms"][selected_arm(r, arm)]
            answer = a["verdict"]
            inputs += a["usage"][0]
            outputs += a["usage"][1]
            if r["gold"] == "TRUE":
                checks = path_checks(r, arm)
                if checks:
                    annotated += 1
                    total += len(checks)
                    covered += sum(checks)
                    at_least_one += any(checks)
                    complete += all(checks)
        predictions.append(answer)
    info = dict(
        **tally(predictions, [r["gold"] for r in rows]),
        input_tokens=inputs,
        output_tokens=outputs,
        total_tokens=inputs + outputs,
    )
    if arm != "B1":
        info.update(
            paths_covered=covered,
            paths_total=total,
            true_annotated_claims=annotated,
            claims_covering_any_path=at_least_one,
            claims_covering_all_paths=complete,
        )
    return predictions, info


def score():
    rows = read_jsonl(OUT / "cases.jsonl")
    if len(rows) != 180 or [r["id"] for r in rows] != json.loads(MANIFEST.read_text()):
        raise ValueError("Unexpected evaluation cohort")
    if any((r["b1"] == "UNKNOWN") != ("arms" in r) for r in rows):
        raise ValueError("Missing or unexpected fallback")
    gold = [r["gold"] for r in rows]
    predictions, stats = {}, {}
    for arm in ("B1", *ARMS, "independent_on_shared"):
        predictions[arm], stats[arm] = summarize(rows, arm)
    fallback = [r for r in rows if "arms" in r]
    diffs = {}
    for a, b in (
        ("shared", "full"),
        ("shared", "independent"),
        ("shared", "independent_on_shared"),
        ("independent", "full"),
        ("full", "B1"),
    ):
        result = paired(predictions[a], predictions[b], gold)
        if b != "B1":
            result["changed_evidence"] = sum(
                r["arms"][selected_arm(r, a)]["facts"] != r["arms"][selected_arm(r, b)]["facts"]
                for r in fallback
            )
            result["changed_verdict"] = sum(
                x != y for x, y in zip(predictions[a], predictions[b], strict=True)
            )
            changes = [
                sum(path_checks(r, a)) - sum(path_checks(r, b))
                for r in fallback
                if r["gold"] == "TRUE"
            ]
            better, worse = sum(x > 0 for x in changes), sum(x < 0 for x in changes)
            result["path_change_by_claim"] = dict(
                better=better, worse=worse, sign_test_p=exact_binary_pvalue(better, worse)
            )
        diffs[f"{a}_vs_{b}"] = result
    stages = Counter(k for r in fallback for k, v in r["trace"].items() if k != "budget" and v)
    centres = Counter()
    for r in fallback:
        supports = r["arms"]["shared"]["supports"]
        if supports:
            hit = supports[0]
            if not hit["h11_centre"]:
                centres["previously_unmapped"] += 1
            elif hit["h11_centre"] == hit["centre"]:
                centres["unchanged"] += 1
            else:
                centres["changed"] += 1
    criteria = {
        b: dict(
            path_gain=stats["shared"]["paths_covered"] > stats[b]["paths_covered"],
            correct_gain=stats["shared"]["correct"] > stats[b]["correct"],
            no_extra_errors=stats["shared"]["wrong"] <= stats[b]["wrong"],
            paired_significant=diffs[f"shared_vs_{b}"]["p"] < 0.05,
        )
        for b in ("independent", "full")
    }
    cost_ok = stats["shared"]["total_tokens"] <= 1.05 * stats["full"]["total_tokens"]
    result = dict(
        n=len(rows),
        fallback=len(fallback),
        valid_graphs=sum(r["valid_graph"] for r in rows),
        recognized_focus=sum(r["max_focus_degree"] >= 0 for r in rows),
        focus_with_two_neighbours=sum(r["max_focus_degree"] >= 2 for r in rows),
        stages=dict(stages),
        shared_focus_vs_h11=dict(centres),
        budget_ge_two=sum(r["trace"]["budget"] >= 2 for r in fallback),
        arms=stats,
        pairs=diffs,
        criteria=criteria,
        cost_ok=cost_ok,
        confirmed=cost_ok and all(all(v.values()) for v in criteria.values()),
    )
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("pack", "score"))
    {"pack": pack, "score": score}[cli.parse_args().step]()
