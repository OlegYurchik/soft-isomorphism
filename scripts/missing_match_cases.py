"""Small labelled counterfactuals for tracing three concrete failures on reference sources."""

import copy
import gzip
import json

from missing_match_audit import joined, options
from missing_match_inputs import OUT
from source_budget_pilot import TOKENIZER, dataset
from source_budget_search import Graph, norm
from tokenizers import Tokenizer


def example(label, query, local, graph):
    picks = options(graph, query, local, 0)
    proof = joined(query, picks)
    return dict(
        edit=label,
        individually_feasible=[len(c) for c in picks],
        witness=[[local[i] for i in path] for path in proof] if proof else None,
    )


def run():
    paragraphs, _, _, _ = dataset()
    g = Graph(paragraphs.values(), Tokenizer.from_file(str(TOKENIZER)))
    with gzip.open(OUT / "audit.jsonl.gz", "rt") as f:
        audit = {r["qid"]: r for r in map(json.loads, f)}
    results = {}
    for r in audit.values():
        q = r["question"]
        if not (
            q.startswith("Staten Island Summer,")
            or q.startswith("Neil B. Shulman was")
            or q.startswith("Jihad: A Story")
        ):
            continue
        physical = {f["id"]: tuple(f["edge"]) for f in r["facts"]}
        query = r["query"]
        rows = [example("original", query, physical, g)]
        if q.startswith("Staten Island Summer,"):
            literal = copy.deepcopy(query)
            for e in literal["edges"]:
                if e["relation"] == "starred":
                    e["relation"] = "stars"
            rows.append(example("literal cast predicate alone", literal, physical, g))
            for name in ("cecily strong", "cecily legler strong"):
                augmented = physical | {-1: ("staten island summer", "stars", name, "positive")}
                rows.append(example("restore cast fact / " + name, query, augmented, g))
                rows.append(
                    example(
                        "literal cast predicate and restored fact / " + name, literal, augmented, g
                    )
                )
        elif q.startswith("Neil B."):
            corrected = copy.deepcopy(query)
            for n in corrected["nodes"]:
                if norm(n["label"]) == "neil b shulman":
                    n["label"] = "neil barnett shulman"
            actual = ("doc hollywood", "directed by", "michael caton jones", "positive")
            assert actual in physical.values()
            augmented = physical | {
                -1: ("michael caton jones", "directed", "doc hollywood", "positive")
            }
            rows.extend(
                [
                    example("resolve author name", corrected, physical, g),
                    example("licensed inverse of directed by", query, augmented, g),
                    example("name plus inverse", corrected, augmented, g),
                ]
            )
        else:
            corrected = copy.deepcopy(query)
            for n in corrected["nodes"]:
                if n["label"] == "director":
                    n["label"] = "?"
            literal = copy.deepcopy(query)
            for e in literal["edges"]:
                if e["relation"] == "descent":
                    e["relation"] = "has descent"
            both = copy.deepcopy(corrected)
            for e in both["edges"]:
                if e["relation"] == "descent":
                    e["relation"] = "has descent"
            rows.extend(
                [
                    example("director as a variable", corrected, physical, g),
                    example("use physical predicate name", literal, physical, g),
                    example("variable plus physical predicate", both, physical, g),
                ]
            )
        results[r["qid"]] = dict(question=q, trials=rows)
    assert len(results) == 3
    (OUT / "case-probes.json").write_text(json.dumps(results, indent=2) + "\n")
    for item in results.values():
        print(item["question"], [(r["edit"], r["witness"] is not None) for r in item["trials"]])


if __name__ == "__main__":
    run()
