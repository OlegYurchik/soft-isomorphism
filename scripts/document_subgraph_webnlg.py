"""Audit the nine previously identified nonliteral WebNLG graphs against DBpedia Light."""

import argparse
import hashlib
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

from document_subgraph_inputs import OUT, components, write_archive
from document_subgraph_search import pair_facts
from factkg_h11_type_sample import KG
from opiec_missing_inputs import digest

PARQUET = Path("data/evaluation/document-subgraph/webnlg-validation.parquet")
CHECKSUM = "8f826d4db058ca18edc3aa937268077a63cea87234834a9d3511eccae774494c"


def materialize():
    import pyarrow.parquet as pq

    checksums = {
        "validation": CHECKSUM,
        "train": "52a854fea82c9896e79f65b2ad9b5cf57e6e175986ac75ca3cb0bfd194c605a8",
        "test": "83d9b577d6b984c0bb5cd2e7a936d2c632ba92d35804d520205de3baaf5ef0c0",
    }
    folder = OUT / "webnlg"
    folder.mkdir(exist_ok=True)
    used_graphs = set()
    used_pairs = set()
    rows = []
    counts = Counter()
    for split, sha in checksums.items():
        path = PARQUET.with_name("webnlg-" + split + ".parquet")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected {split} file")
        cohort = []
        for row in sorted(pq.read_table(path).to_pylist(), key=lambda d: digest(d["gem_id"])):
            edges = tuple(sorted({tuple(s.strip() for s in e.split(" | ")) for e in row["input"]}))
            if edges in used_graphs:
                continue
            used_graphs.add(edges)
            adj = defaultdict(set)
            for h, _, t in edges:
                adj[h].add(t)
                adj[t].add(h)
            if any(h == t for h, _, t in edges) or len(list(components(adj))) != 1:
                continue
            if split != "validation" and not (4 <= len(adj) <= 7 and 3 <= len(edges) <= 10):
                continue
            possible = []
            for h in adj:
                for t in adj[h]:
                    left, right = adj[h] - {t}, adj[t] - {h}
                    if h < t and left and right and len(left | right) >= 2:
                        possible.append(
                            (
                                (
                                    -min(len(left), len(right)),
                                    -len(left) - len(right),
                                    digest(json.dumps([h, t])),
                                ),
                                (h, t),
                            )
                        )
            if not possible:
                continue
            _, pair = min(possible)
            if pair in used_pairs:
                continue
            used_pairs.add(pair)
            if split == "validation":
                continue
            order = [*pair, *sorted(set(adj) - set(pair))]
            cohort.append(
                dict(
                    split=split,
                    article=row["gem_id"],
                    source_id=row["webnlg_id"],
                    text=row["target"],
                    edges=[[order.index(h), r, order.index(t)] for h, r, t in edges],
                    anchors=order[2:],
                    gold=order[:2],
                    surfaces=order,
                )
            )
        counts[split + "_eligible_unique"] = (
            len(cohort) if split != "validation" else len(used_pairs)
        )
        rows.extend(cohort[:250])
        counts[split + "_selected"] = len(cohort[:250])
    write_archive(folder / "documents.jsonl.gz", rows)
    (folder / "cohorts.json").write_text(json.dumps(counts, indent=2) + "\n")


def main():
    import pyarrow.parquet as pq

    if hashlib.sha256(PARQUET.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected validation set")
    with KG.open("rb") as f:
        graph = pickle.load(f)
    seen = set()
    counts = Counter()
    audit = []
    for row in pq.read_table(PARQUET).to_pylist():
        edges = tuple(sorted({tuple(s.strip() for s in e.split(" | ")) for e in row["input"]}))
        if edges in seen:
            continue
        seen.add(edges)
        adjacency = defaultdict(set)
        for h, _, t in edges:
            if h != t:
                adjacency[h].add(t)
                adjacency[t].add(h)
        if not any(len(adjacency[h]) >= 3 and len(adjacency[t]) >= 3 for h, _, t in edges):
            continue
        counts["two_junctions"] += 1
        facts = pair_facts(graph, adjacency, Counter())
        supported = [sorted(facts[h, t] + facts[t, h]) for h, _, t in edges]
        if not all(supported):
            continue
        counts["all_pairs_adjacent"] += 1
        missing = [i for i, e in enumerate(edges) if e not in supported[i]]
        if not missing:
            counts["all_direct_exact"] += 1
            continue
        audit.append(
            dict(
                id=row["webnlg_id"],
                text=row["target"],
                edges=edges,
                different=[dict(edge=edges[i], available=supported[i]) for i in missing],
            )
        )
    (OUT / "webnlg-audit.json").write_text(
        json.dumps(dict(counts=counts, cases=audit), indent=2, ensure_ascii=False) + "\n"
    )
    for r in audit:
        print(
            r["id"],
            [
                (e["edge"][1], [(f[1], f[0] == e["edge"][0]) for f in e["available"]])
                for e in r["different"]
            ],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("audit", "prepare"))
    if cli.parse_args().step == "audit":
        main()
    else:
        materialize()
