"""Measure masked-link coverage exhaustively for the preregistered disjoint-witness rule."""

import gzip
import json
import pickle
import sqlite3
import time
from collections import Counter, defaultdict
from functools import lru_cache

from factkg_h11_type_sample import KG
from opiec_witness_experiment import candidate_lookup, masked_inputs, write_jsonl
from opiec_witness_extract import OUT, RAW
from opiec_witness_match import match, support, two


def main():
    summary = json.loads((OUT / "summary.json").read_text())
    with (OUT / "articles.jsonl").open() as f:
        roster = {r["article"]: r for line in f if (r := json.loads(line))}
    articles = defaultdict(dict)
    prior = set()
    with gzip.open(RAW / "sample.jsonl.gz", "rt") as f:
        for line in f:
            aid, uid, row = json.loads(line)
            if aid not in roster or not row:
                continue
            edge = tuple(row[:3])
            if roster[aid]["split"] == "development":
                prior.add(tuple(sorted((edge[0], edge[2]))))
            if not roster[aid].get("common_property_bound"):
                continue
            order = tuple(map(int, uid.split("_")[2:])) + tuple(row[3:])
            old = articles[aid].get(edge)
            if old is None or order < old[0]:
                articles[aid][edge] = (order, row)
    with KG.open("rb") as f:
        kg = pickle.load(f)

    @lru_cache(maxsize=131072)
    def props(a, b):
        return frozenset(p for p, vs in kg.get(a, {}).items() if b in vs)

    results = []
    totals = defaultdict(Counter)
    with sqlite3.connect("file:data/factkg/index/entities-fts.sqlite?mode=ro", uri=True) as db:
        candidates = candidate_lookup(db, kg)
        for aid, edges in sorted(articles.items()):
            split = roster[aid]["split"]
            counts = totals[split]
            possible = 0
            for (h, r, t), (_, raw) in sorted(edges.items()):
                if split == "holdout" and tuple(sorted((h, t))) in prior:
                    continue
                ws = support(edges, r, {h, t}, props)
                if not any(two(pairs) for pairs in ws.values()):
                    continue
                possible += 1
                tic = time.process_time()
                args = masked_inputs(edges, raw, candidates)
                pred, n, reads = match(*args, props, "witness")
                counts["link_and_match_cpu_seconds"] += time.process_time() - tic
                counts["attempts"] += 1
                counts["assignments"] += n
                counts["reads"] += reads
                counts["both_gold_candidates"] += (
                    h in args[2]["@subject"] and t in args[2]["@object"]
                )
                result = dict(
                    article=aid,
                    split=split,
                    target=raw[:3],
                    surface=raw[3:],
                    candidates=args[2],
                    assignments=n,
                    reads=reads,
                )
                if pred:
                    fact, _ = pred
                    result["triple"] = fact
                    result["has_gold_endpoints"] = {fact[0], fact[2]} == {h, t}
                    counts["emitted"] += 1
                    counts["emitted_with_gold_endpoints"] += result["has_gold_endpoints"]
                results.append(result)
            if possible != roster[aid]["common_property_bound"]:
                raise ValueError(f"Different gate for article {aid}")
    for split, counts in totals.items():
        total = summary[split]
        assert counts["attempts"] == total["common_property_bound"]
        counts["all_edges"] = total["edges"]
        counts["structural_abstentions"] = total["edges"] - counts["attempts"]
        counts["required"] = total["required_for_one_percent"]
        counts["articles_with_output"] = len(
            {r["article"] for r in results if r["split"] == split and "triple" in r}
        )
    write_jsonl("masked-natural.jsonl", results)
    (OUT / "masked-summary.json").write_text(json.dumps(totals, indent=2) + "\n")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
