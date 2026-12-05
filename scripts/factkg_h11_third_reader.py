"""Diagnose relation ambiguity with the same blinded reader on positive oracle-anchor cases."""

import argparse
import csv
import json
from collections import Counter
from types import SimpleNamespace

from factkg_e1_pilot import digest, read_jsonl, write_jsonl
from factkg_h11_cost_gate import MODEL
from factkg_h11_third_edge import physical
from factkg_h11_third_eval import exact_witness
from factkg_h11_third_sample import NORMALIZED, OUT, WORK
from factkg_h11_unknown_fallback import evidence_hash, read_arm
from hotpotqa_compare import exact_binary_pvalue

ARMS = ("annotation", "names", "words", "context")


def representation(facts, required, solutions):
    if not facts:
        return "no_proof"
    if exact_witness(facts, required, solutions):
        return "exact"
    for c in solutions:
        expected = {a for a in required}
        actual = {o if s == c else s for s, _, o in facts if c in (s, o)}
        if actual != expected:
            continue

        def alias(p):
            return {
                "placeOfBirth": "birthPlace",
                "placeOfDeath": "deathPlace",
                "dateOfBirth": "birthDate",
                "dateOfDeath": "deathDate",
            }.get(p, p)

        target = {(s, alias(p), o) for a, r in required.items() for s, p, o in [physical(c, a, r)]}
        if {(s, alias(p), o) for s, p, o in facts} == target:
            return "birth_death_alias"
        return "same_centre_other_relation"
    return "different_centre"


def run():
    data = read_jsonl(OUT / "normalized-cases.jsonl")
    if [r["id"] for r in data] != json.loads(NORMALIZED.read_text()):
        raise ValueError("Invalid input cohort")
    settings = SimpleNamespace(
        out_dir=WORK / "relation-reader",
        model=MODEL,
        kilo_auth_provider="itmo_lab",
        server_url="https://api.duckduck.cloud",
        reader_max_tokens=256,
    )
    settings.out_dir.mkdir(exist_ok=True)
    records = []
    for r in data:
        if not r["gold"] or not r["solutions"]:
            continue
        # The reference can use any single valid vertex. Choose independently of model outputs.
        gold = [physical(r["solutions"][0], a, p) for a, p in r["required"].items()]
        arms = {}
        for arm in ARMS:
            facts = gold if arm == "annotation" else r["gold_names"][arm]
            evidence = [
                dict(zip(("source", "relation", "target"), f, strict=True)) for f in sorted(facts)
            ]
            arms[arm] = dict(
                evidence=evidence,
                classification=representation(facts, r["required"], r["solutions"]),
            )
        records.append(dict(id=r["id"], text=r["text"], arms=arms))
    ids = {r["id"] for r in records}
    cache = {}
    for arm in ARMS:
        outputs = read_arm(settings, records, dict.fromkeys(ids, True), arm, ids, cache)
        if outputs.keys() != ids:
            raise ValueError("Unexpected reader outputs")
        for r in records:
            a = r["arms"][arm]
            pred = outputs[r["id"]]
            if pred["evidence_sha256"] != evidence_hash(a["evidence"]) or pred["model"] != MODEL:
                raise ValueError("Reader input mismatch")
            a.update(verdict=pred["verdict"], tokens=pred["usage"].get("total_tokens", 0))
    write_jsonl(OUT / "reader-cases.jsonl", records)


def score():
    data = read_jsonl(OUT / "reader-cases.jsonl")
    expected = {
        r["id"] for r in read_jsonl(OUT / "normalized-cases.jsonl") if r["gold"] and r["solutions"]
    }
    if len(data) != len(expected) or {r["id"] for r in data} != expected:
        raise ValueError("Incomplete paired diagnostic")
    out = {}
    for arm in ARMS:
        rows = [r["arms"][arm] for r in data]
        out[arm] = dict(
            verdicts=dict(Counter(r["verdict"] for r in rows)),
            classifications=dict(Counter(r["classification"] for r in rows)),
            tokens=sum(r["tokens"] for r in rows),
        )
    for arm in ("annotation", "names", "words"):
        both = [
            (r["arms"]["context"]["verdict"] == "TRUE", r["arms"][arm]["verdict"] == "TRUE")
            for r in data
        ]
        wins, losses = both.count((True, False)), both.count((False, True))
        out["context_vs_" + arm] = dict(
            wins=wins, losses=losses, p=exact_binary_pvalue(wins, losses)
        )
    # A reviewer may already have filled the last two columns. Preserve their work on replay.
    if not (OUT / "evidence-review.tsv").exists():
        with (OUT / "evidence-review.tsv").open("x", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_ALL)
            writer.writerow(("id", "claim", "evidence_A", "evidence_B", "supports_claim", "reason"))
            for r in sorted(data, key=lambda r: digest("review-order/" + r["id"])):
                if r["arms"]["context"]["classification"] == "exact":
                    continue
                pair = [r["arms"][key]["evidence"] for key in ("annotation", "context")]
                if int(digest("review-position/" + r["id"]), 16) % 2:
                    pair.reverse()
                writer.writerow(
                    (r["id"], r["text"], *(json.dumps(v, ensure_ascii=False) for v in pair), "", "")
                )
    (OUT / "reader-summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("run", "score"))
    if cli.parse_args().step == "run":
        run()
    score()
