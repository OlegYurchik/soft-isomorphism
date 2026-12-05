"""Post-hoc best available two-edge proof according to the same frozen judge."""

import argparse
import json
import pickle

from factkg_e1_pilot import digest, read_jsonl, write_jsonl
from factkg_h11_semantic_proof import MODEL, SYSTEM, grade, packet_item, validate_result
from factkg_h11_two_conditions import ARMS, KG, OUT, candidates, inputs


def prepare():
    rows, _, _ = inputs()
    with KG.open("rb") as stream:
        kg = pickle.load(stream)
    paths = []
    for r in rows:
        choices = [packet_item(r["claim"], fs) for fs, _ in candidates(kg, r["anchors"])]
        if len(choices) != r["candidates"]:
            raise ValueError("Candidate pool changed")
        for item in choices:
            paths.append(dict(id=r["id"], **item))
    write_jsonl(OUT / "available-paths.jsonl", paths)


def review_and_score(judge):
    rows, selected, refs = inputs()
    choices = read_jsonl(OUT / "available-paths.jsonl")
    pool = {r["key"]: r for r in choices}
    extra = {k: v for k, v in pool.items() if k not in selected}
    path = OUT / "available-paths-qwen.jsonl"
    if judge:
        with path.open("a") as f:
            grade(extra, f)
    js = read_jsonl(OUT / "qwen.jsonl") + read_jsonl(path)
    decisions = {r["key"]: r for r in js}
    if len(decisions) != len(js) or set(decisions) != selected.keys() | extra.keys():
        raise ValueError("Incomplete judgments or duplicate packet")
    for r in js:
        validate_result(r)
        if r["version"] != digest(SYSTEM + MODEL):
            raise ValueError("Judge version mismatch")
    supported = {r["id"] for r in choices if decisions[r["key"]]["label"] == "S"}
    result = {}
    for gold, name in [(True, "positive"), (False, "negative")]:
        cohort = [r for r in rows if r["gold"] == gold]
        result[name] = dict(
            n=len(cohort),
            no_path=sum(not r["candidates"] for r in cohort),
            paths_but_no_S=sum(bool(r["candidates"]) and r["id"] not in supported for r in cohort),
            any_S=sum(r["id"] in supported for r in cohort),
            with_missed_S={
                a: [
                    r["id"]
                    for r in cohort
                    if r["id"] in supported and decisions[refs[r["id"]][a]]["label"] != "S"
                ]
                for a in ARMS
            },
        )
    result["additional_packets"] = len(extra)
    result["additional_tokens"] = sum(decisions[k]["tokens"] for k in extra)
    result["unique_nonempty_packets"] = len(pool)
    (OUT / "ceiling.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("prepare", "judge", "score"))
    step = cli.parse_args().step
    if step == "prepare":
        prepare()
    else:
        review_and_score(step == "judge")
