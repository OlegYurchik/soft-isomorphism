"""Post-hoc ceiling with known IDs. Checks every admissible seed and its three separate edges."""

import gzip
import json
import pickle
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product

from document_edge_inputs import OUT
from document_subgraph_inputs import write_archive
from document_subgraph_search import MIN_SCORE
from factkg_e4_experiment import OnnxRelationEncoder, relation_text
from factkg_h11_type_sample import KG

STAGES = ("either", "directed", "accepted")


def audit(row, graph, mode, score):
    edges, nodes = row["edges"], row["gold"] + row["anchors"]
    flags = []
    for h, role, t in edges:
        props = [p for p, vs in graph.get(nodes[h], {}).items() if nodes[t] in vs]
        direct = sorted(p for p in props if not p.startswith("~"))
        accepted = [
            p
            for p in direct
            if (
                relation_text(role) == relation_text(p)
                if mode == "literal"
                else score(role, p) >= MIN_SCORE
            )
        ]
        flags.append(
            dict(
                either=bool(props),
                directed=bool(direct),
                accepted=bool(accepted),
                available=sorted(props),
                matching=accepted,
            )
        )
    center = [i for i, (h, _, t) in enumerate(edges) if {h, t} == {0, 1}]
    spokes = [
        [i for i, (h, _, t) in enumerate(edges) if min(h, t) == s and max(h, t) >= 2]
        for s in (0, 1)
    ]
    seeds = [
        (a, c, b)
        for a, c, b in product(spokes[0], center, spokes[1])
        if max(edges[a][::2]) != max(edges[b][::2])
    ]
    assert set(row["seed"]) in [set(s) for s in seeds]
    return dict(
        article=row["article"],
        split=row["split"],
        mode=mode,
        chosen={k: all(flags[i][k] for i in row["seed"]) for k in STAGES},
        any_seed={k: any(all(flags[i][k] for i in s) for s in seeds) for k in STAGES},
        max_accepted=max(sum(flags[i]["accepted"] for i in seed) for seed in seeds),
        edge_support=flags,
    )


def main():
    with gzip.open(OUT / "queries.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    with KG.open("rb") as f:
        graph = pickle.load(f)
    encoder = OnnxRelationEncoder()
    labels = {p for r in rows for _, p, _ in r["edges"]}
    properties = set()
    for values in graph.values():
        properties.update(values)
    encoder.encode_many(labels | {p for p in properties if not p.startswith("~")})

    @lru_cache(maxsize=400000)
    def score(a, b):
        return round(1_000_000 * encoder.similarity(a, b))

    results = [
        audit(row, graph, mode, score)
        for row in rows
        for mode in (("soft", "literal") if row["split"].startswith("web-") else ("soft",))
    ]
    with gzip.open(OUT / "decisions.jsonl.gz", "rt") as f:
        runs = {(r["article"], r["mode"]): r for r in map(json.loads, f)}
    counts = defaultdict(Counter)
    for r in results:
        run = runs[r["article"], r["mode"]]
        if run["status"] == "complete":
            assert run["has_gold"] == r["chosen"]["accepted"]
        groups = [r["split"]]
        if r["split"].startswith("opiec-"):
            groups.append("opiec-all")
        for group in groups:
            c = counts[group + "/" + r["mode"]]
            c["documents"] += 1
            c[f"max_accepted_{r['max_accepted']}"] += 1
            for where in ("chosen", "any_seed"):
                for k, v in r[where].items():
                    c[f"{where}_{k}"] += v
            c["accepted_but_truncated"] += r["chosen"]["accepted"] and run["status"] != "complete"
    write_archive(OUT / "ceiling.jsonl.gz", results)
    (OUT / "ceiling-summary.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    main()
