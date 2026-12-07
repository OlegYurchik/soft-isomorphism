"""Run blind searches before attaching annotations, or replay scores without the KG or Qwen."""

import argparse
import itertools
import json
import pickle
import sqlite3

from factkg_e1_pilot import digest, direct_id_variants, link_candidates, read_jsonl, write_jsonl
from factkg_e4_experiment import OnnxRelationEncoder
from factkg_h11_shared_vertex import query_stars
from factkg_h11_third_edge import (
    ARMS,
    lexicon,
    mentions,
    physical,
    query_search,
    spans,
    star_graph,
    text_search,
)
from factkg_h11_third_sample import (
    FACTKG,
    KG,
    MANIFEST,
    OUT,
    RESERVE,
    WORK,
    requirements,
    solutions,
)
from hotpotqa_compare import exact_binary_pvalue

COHORTS = (("dev", MANIFEST, WORK), ("train", RESERVE, WORK / "reserve"))


def exact_witness(facts, spec, centres):
    actual = set(map(tuple, facts))
    return any({physical(c, a, p) for a, p in spec.items()} == actual for c in centres)


def score(rows):
    pos = [r for r in rows if r["gold"]]
    neg = [r for r in rows if not r["gold"]]
    matches = {
        a: {r["id"] for r in pos if exact_witness(r["arms"][a], r["required"], r["solutions"])}
        for a in ARMS
    }
    measures = {
        a: dict(
            exact=len(matches[a]),
            positive_issued=sum(bool(r["arms"][a]) for r in pos),
            negative_issued=sum(bool(r["arms"][a]) for r in neg),
        )
        for a in ARMS
    }
    pairs = {}
    for arm, ref in [("complete", a) for a in ("single", "uniform35", "uniform20")] + [
        ("context", a) for a in ("names", "words")
    ]:
        wins, losses = len(matches[arm] - matches[ref]), len(matches[ref] - matches[arm])
        pairs[f"{arm}_vs_{ref}"] = dict(
            wins=wins,
            losses=losses,
            p=exact_binary_pvalue(wins, losses),
            no_more_negative=measures[arm]["negative_issued"] <= measures[ref]["negative_issued"],
        )
    return dict(
        positive=len(pos),
        negative=len(neg),
        extraction_tokens=sum(r["extract_tokens"] for r in rows),
        valid_graphs=sum(r["valid_graph"] for r in rows),
        positive_stage_counts={k: sum(r["stages"][k] for r in pos) for k in pos[0]["stages"]},
        arms=measures,
        paired=pairs,
    )


def run():
    data = []
    for split, manifest, work in COHORTS:
        extraction = {r["id"]: r for r in read_jsonl(work / "extract/extract.jsonl")}
        ids = json.loads(manifest.read_text())
        if set(ids) != extraction.keys() or len(ids) != len(set(ids)):
            raise ValueError(f"Incomplete extraction for {split}")
        with (FACTKG / f"factkg_{split}.pickle").open("rb") as stream:
            raw = {digest(q): r for q, r in pickle.load(stream).items()}
        data.extend((split, extraction[i], raw[i]) for i in ids)
    with KG.open("rb") as stream:
        kg = pickle.load(stream)
    encoder = OnnxRelationEncoder()
    vocab = lexicon(kg, [r["text"] for _, r, _ in data])
    cohorts = {s: [] for s, _, _ in COHORTS}
    with sqlite3.connect("file:data/factkg/index/entities-fts.sqlite?mode=ro", uri=True) as db:
        for split, row, annotation in data:
            q, graph = row["text"], row["graph"]
            if digest(q) != row["id"] or row["extract_model"] != "iairlab/qwen3.8-27b":
                raise ValueError("Unexpected extraction")
            has_focus = any(len(adj) == 3 for _, adj in query_stars(graph))
            ids = {}
            if has_focus:
                for n in graph["nodes"]:
                    label = n["label"]
                    if label != "?":
                        ids[n["id"]] = list(
                            dict.fromkeys(
                                [
                                    *direct_id_variants(label, kg),
                                    *(a for a in link_candidates(db, label) if a in kg),
                                ]
                            )
                        )[:5]
            stars = list(star_graph(graph, q, ids, kg))
            items = mentions(q, vocab)
            arms = {**query_search(kg, encoder, stars), **text_search(kg, encoder, q, items)}
            spec = requirements(annotation)
            centres = sorted(c for c in solutions(kg, spec) if c and not c.startswith('"'))
            alignments = [
                (slots, order)
                for slots in stars
                for order in itertools.permutations(spec)
                if all(a in slot[0] for a, slot in zip(order, slots, strict=True))
            ]
            oriented = any(
                all(
                    spec[a].startswith("~") == slot[1] for a, slot in zip(order, slots, strict=True)
                )
                for slots, order in alignments
            )
            grounds = [{a for a in item[3]} for item in items]
            stages = dict(
                kg_witness=bool(centres),
                generic_three=has_focus,
                three_grounded=bool(stars),
                gold_grounded=bool(alignments),
                graph_ceiling=bool(centres and oriented),
                all_names_visible=all(
                    any(a in vocab.get(name, ()) for _, _, name in spans(q)) for a in spec
                ),
                all_names_in_shortlist=all(any(a in g for g in grounds) for a in spec),
            )
            cohorts[split].append(
                dict(
                    id=row["id"],
                    text=q,
                    gold=annotation["Label"][0],
                    required=spec,
                    solutions=centres,
                    graph=graph,
                    valid_graph=bool(row["valid_views"]),
                    extract_tokens=row["usage"][0]["tokens"]["total_tokens"],
                    stages=stages,
                    mentions=[m[2] for m in items],
                    arms=arms,
                )
            )
            if len(cohorts[split]) % 10 == 0:
                print(split, len(cohorts[split]), flush=True)
    for split, rows in cohorts.items():
        write_jsonl(OUT / f"{split}-cases.jsonl", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("run", "score"))
    if parser.parse_args().step == "run":
        run()
    summary = {}
    for split, manifest, _ in COHORTS:
        rows = read_jsonl(OUT / f"{split}-cases.jsonl")
        if [r["id"] for r in rows] != json.loads(manifest.read_text()):
            raise ValueError("Unexpected cohort at scoring")
        summary[split] = score(rows)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
