"""Summarise the blinded text/triple reads and the per-premise evidence audit."""

import csv
import gzip
import json
from collections import Counter

from missing_match_inputs import OUT


def records(name):
    with gzip.open(OUT / (name + ".jsonl.gz"), "rt") as f:
        return [json.loads(line) for line in f]


def run():
    measurements = {(r["qid"], r["arm"]): r for r in records("semantics")}
    structural = Counter()
    semantic = Counter()
    gaps = Counter()
    readings = Counter()
    rows = []
    for r in records("audit"):
        qid = r["qid"]
        structural["work_cap"] += any(
            r["base_work"].get(k, 0) for k in ("edges_cap", "sources_cap")
        )
        feasible = []
        for mask, p in r["probes"].items():
            structural[f"{mask}_individual"] += all(p["per_edge"])
            structural[f"{mask}_joint"] += p["witness"] is not None
            if p["witness"] is not None:
                feasible.append(int(mask))
        text = measurements[qid, "text"]
        triples = measurements[qid, "triples"]
        readings[f"text_{int(text['exact'])}_triples_{int(triples['exact'])}"] += 1
        scored = measurements[qid, "judge"]["annotation"]
        source_names = {s["id"]: s["title"] + " #" + str(s["sent_id"]) for s in r["sources"]}
        minimal = [m for m in feasible if not any(j != m and j & m == j for j in feasible)]
        fields = dict(
            qid=qid,
            question=r["question"],
            gold_answer=" / ".join(r["reference_answers"]),
            sentence_reader=text["answer"],
            triples_reader=triples["answer"],
            minimal_relaxations=",".join(map(str, minimal)) or "none",
        )
        if not scored:
            semantic["unvalidated"] += 1
            rows.append(dict(**fields, query_gap="unvalidated", matching_triples="unvalidated"))
            continue
        absent = [f for f in scored["facts"] if not f["tids"]]
        semantic["validated"] += 1
        semantic["reported_premises"] += len(scored["facts"])
        semantic["reported_without_triple"] += len(absent)
        semantic["case_has_missing_premise"] += bool(absent)
        semantic["case_all_premises_in_triples"] += not absent
        semantic["case_text_incomplete"] += not scored["text_complete"]
        semantic["missing_given_text_complete"] += bool(absent) and scored["text_complete"]
        gaps[scored["query_gap"]] += 1
        for fact in scored["facts"]:
            rows.append(
                dict(
                    **fields,
                    query_gap=scored["query_gap"],
                    query_note=scored["reason"],
                    source=source_names[fact["sid"]],
                    quote=fact["quote"],
                    indispensable_fact=fact["claim"],
                    matching_triples=",".join(map(str, fact["tids"])) or "missing",
                )
            )
    with (OUT / "premises.tsv").open("w") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "qid",
                "question",
                "gold_answer",
                "sentence_reader",
                "triples_reader",
                "minimal_relaxations",
                "query_gap",
                "query_note",
                "source",
                "quote",
                "indispensable_fact",
                "matching_triples",
            ],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    costs = Counter()
    for r in measurements.values():
        logs = r["usage"] if r["arm"] == "judge" else [r["usage"]]
        costs["recorded_calls"] += len(logs)
        costs["recorded_tokens"] += sum(u["total_tokens"] for u in logs)
    (OUT / "audit-summary.json").write_text(
        json.dumps(
            dict(
                structure=structural,
                readings=readings,
                model_annotations=semantic,
                model_query_gap=gaps,
                diagnostic_cost=costs,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    run()
