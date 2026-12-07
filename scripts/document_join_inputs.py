"""Freeze disjoint document graphs for the path-join experiment."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from document_subgraph_inputs import OUT as PREVIOUS
from document_subgraph_inputs import assemble, components, read_articles, write_archive
from document_subgraph_score import archive
from document_subgraph_webnlg import CHECKSUM, PARQUET, hidden_pair
from opiec_missing_inputs import digest

OUT = Path("docs/benchmarks/document-path-join")


def validation(seen_pairs, old_web):
    import pyarrow.parquet as pq

    if hashlib.sha256(PARQUET.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected validation data")
    seen_graphs = {
        tuple(sorted((d["surfaces"][h], p, d["surfaces"][t]) for h, p, t in d["edges"]))
        for d in old_web
    }
    cohort = []
    for row in sorted(pq.read_table(PARQUET).to_pylist(), key=lambda r: digest(r["gem_id"])):
        edges = tuple(sorted({tuple(s.strip() for s in e.split(" | ")) for e in row["input"]}))
        if edges in seen_graphs:
            continue
        seen_graphs.add(edges)
        adj = defaultdict(set)
        for h, _, t in edges:
            adj[h].add(t)
            adj[t].add(h)
        if not (4 <= len(adj) <= 7 and 3 <= len(edges) <= 10) or len(list(components(adj))) != 1:
            continue
        if any(h == t or min(len(adj[h]), len(adj[t])) >= 3 for h, _, t in edges):
            continue
        pair = hidden_pair(adj)
        if pair is None or pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        nodes = [*pair, *sorted(set(adj) - set(pair))]
        cohort.append(
            dict(
                article=row["gem_id"],
                split="validation",
                source_id=row["webnlg_id"],
                edges=[[nodes.index(h), p, nodes.index(t)] for h, p, t in edges],
                anchors=nodes[2:],
                gold=nodes[:2],
                surfaces=nodes,
                text=row["target"],
            )
        )
    return cohort


def main():
    old_web = list(archive(PREVIOUS / "webnlg", "documents").values())
    old = list(archive(PREVIOUS, "documents").values()) + old_web
    seen = {tuple(sorted(d["gold"])) for d in old}
    web = validation(seen, old_web)
    rows = web[:200]
    grouped, counts = read_articles({197, 229})
    counts["validation_eligible"] = len(web)
    counts["validation_selected"] = len(rows)
    for bucket in (197, 229):
        cohort = []
        for aid in sorted((a for a in grouped if a % 251 == bucket), key=lambda a: digest(str(a))):
            d, status = assemble(aid, grouped[aid])
            counts[f"{bucket}_{status}"] += 1
            if d:
                pair = tuple(sorted(d["gold"]))
                if pair in seen:
                    continue
                seen.add(pair)
                cohort.append(dict(split=str(bucket), **d))
        rows.extend(cohort[:200])
        counts[f"{bucket}_selected"] = len(cohort[:200])
    write_archive(OUT / "documents.jsonl.gz", rows)
    (OUT / "cohorts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    main()
