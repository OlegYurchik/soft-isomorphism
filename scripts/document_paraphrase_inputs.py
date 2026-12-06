"""Freeze disjoint identities and phrases before any model sees the queries."""

import gzip
import json
from pathlib import Path

from document_branch_inputs import OUT as PREVIOUS
from document_subgraph_inputs import write_archive
from document_subgraph_webnlg import PARQUET
from opiec_missing_inputs import digest

OUT = Path("docs/benchmarks/document-paraphrase")


def archive(path):
    with gzip.open(path, "rt") as src:
        return list(map(json.loads, src))


def selected():
    corpus = archive(PREVIOUS / "literal-census.jsonl.gz")
    seven = [r for r in corpus if r["confirmed"]]
    occupied = {v for r in seven for v in r["gold"]}
    rows = [
        dict(
            group="seven",
            source=min(r["sources"])[1],
            **{k: r[k] for k in ("edges", "anchors", "gold")},
        )
        for r in seven
    ]
    assert ["test", "web_nlg_en-test-298"] in seven[0]["sources"]
    rows[0]["source"] = "web_nlg_en-test-298"
    for split in ("test", "validation"):
        pool = sorted(
            (r for r in corpus if r["feasible"] and any(s == split for s, _ in r["sources"])),
            key=lambda r: digest(json.dumps([r["gold"], r["anchors"], r["edges"]])),
        )
        n = 0
        for r in pool:
            if occupied.intersection(r["gold"]):
                continue
            occupied.update(r["gold"])
            source = min(uid for s, uid in r["sources"] if s == split)
            rows.append(
                dict(group=split, source=source, **{k: r[k] for k in ("edges", "anchors", "gold")})
            )
            n += 1
            if n == 32:
                break
    for i, r in enumerate(rows):
        r["id"] = f"W{i:03}"
    return rows


def texts():
    import pyarrow.parquet as pq

    out = {}
    for split in ("test", "validation"):
        for r in pq.read_table(PARQUET.with_name("webnlg-" + split + ".parquet")).to_pylist():
            out[r["gem_id"]] = r["target"] or next(iter(r["references"]), "")
    return out


def main():
    rows = selected()
    wording = texts()
    annotations = json.loads((OUT / "annotations.json").read_text())
    assert {r["id"] for r in rows} == set(annotations)
    for r in rows:
        a = annotations[r["id"]]
        assert a["source"] == r["source"] and a["text_hash"] == digest(wording[r["source"]])
        assert (len(a["phrases"]) == 4) != bool(a.get("exclude"))
        r.update(a)
    for d in archive(PREVIOUS / "queries.jsonl.gz"):
        if d["size"] != 5 or d["split"] not in ("227", "239"):
            continue
        edges = d["edges"][:4]
        assert {n for h, _, t in edges for n in (h, t)} == set(range(5))
        rows.append(
            dict(
                id=f"O{d['article']}",
                group="opiec-" + d["split"],
                source=d["article"],
                gold=d["gold"],
                anchors=d["anchors"][:3],
                edges=edges,
                phrases=[p for _, p, _ in edges],
                source_ids=d["source_ids"][:4],
            )
        )
    write_archive(OUT / "queries.jsonl.gz", rows)


if __name__ == "__main__":
    main()
