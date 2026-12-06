"""Sample two-sided subgraphs by source topology before inspecting the knowledge base."""

import gzip
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from document_edge_inputs import OUT as EDGE_OUT
from document_edge_inputs import key
from document_join_search import documents
from document_subgraph_inputs import assemble, read_articles, write_archive
from document_subgraph_webnlg import CHECKSUM, PARQUET
from opiec_missing_inputs import digest

OUT = Path("docs/benchmarks/document-branch-overlap")
BUCKETS = (227, 239)


def shapes(edges, fixed_center=False, widths=((1, 1), (2, 2))):
    """Enumerate a centre edge and branches with distinct outer nodes."""
    for ci, (h, _, t) in enumerate(edges):
        if h == t or (fixed_center and {h, t} != {0, 1}):
            continue
        left, right = sorted((h, t))
        sides = []
        for v in (left, right):
            spokes = []
            for i, (a, _, b) in enumerate(edges):
                if a == b or v not in (a, b):
                    continue
                other = b if v == a else a
                if other not in (left, right):
                    spokes.append((i, other))
            sides.append(spokes)
        for n_left, n_right in widths:
            for a in combinations(sides[0], n_left):
                for b in combinations(sides[1], n_right):
                    branch = (*a, *b) if n_left >= n_right else (*b, *a)
                    anchors = [n for _, n in branch]
                    if len(set(anchors)) == len(branch):
                        middle = [left, right] if n_left >= n_right else [right, left]
                        yield 1 + len(branch), [ci, *(i for i, _ in branch)], [*middle, *anchors]


def choose(doc, fixed_center, widths=((1, 1), (2, 2)), exclude_pairs=frozenset()):
    chosen = {}
    edges = doc["edges"]
    for size, ids, order in shapes(edges, fixed_center, widths):
        if tuple(sorted(doc["nodes"][i] for i in order[:2])) in exclude_pairs:
            continue
        rank = digest(json.dumps([doc["article"], ids]))
        if size in chosen and rank >= chosen[size][0]:
            continue
        names = [doc["nodes"][i] for i in order]
        query = [[order.index(edges[i][0]), edges[i][1], order.index(edges[i][2])] for i in ids]
        row = dict(
            article=doc["article"],
            split=doc["split"],
            size=size,
            gold=names[:2],
            anchors=names[2:],
            edges=query,
            graph_hash=doc["graph_hash"],
        )
        if fixed_center:
            row["source_ids"] = [doc["source"][i]["id"] for i in ids]
        else:
            row["source_id"] = doc["source_id"]
        chosen[size] = (rank, row)
    return [v for _, v in chosen.values()]


def graph_hash(facts):
    return digest(json.dumps(sorted(facts), ensure_ascii=False))


def web(split, counts):
    import pyarrow.parquet as pq

    path = PARQUET.with_name("webnlg-" + split + ".parquet")
    sha = {
        "validation": CHECKSUM,
        "test": "83d9b577d6b984c0bb5cd2e7a936d2c632ba92d35804d520205de3baaf5ef0c0",
        "train": "52a854fea82c9896e79f65b2ad9b5cf57e6e175986ac75ca3cb0bfd194c605a8",
    }[split]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    seen = set()
    for r in sorted(pq.read_table(path).to_pylist(), key=lambda x: digest(x["gem_id"])):
        counts["rows"] += 1
        if not (r["target"] or any(r["references"])):
            continue
        facts = sorted({tuple(s.strip() for s in e.split(" | ")) for e in r["input"]})
        assert all(len(e) == 3 for e in facts)
        gh = graph_hash(facts)
        if gh in seen:
            continue
        seen.add(gh)
        nodes = sorted({v for h, _, t in facts for v in (h, t)})
        counts["source_graphs"] += 1
        yield dict(
            article=r["gem_id"],
            split=split,
            graph_hash=gh,
            nodes=nodes,
            edges=[[nodes.index(h), p, nodes.index(t)] for h, p, t in facts],
            source_id=r["webnlg_id"],
        )


def natural(grouped, bucket, counts):
    for aid, triples in grouped.items():
        if aid % 251 != bucket:
            continue
        counts["articles_with_retained_extractions"] += 1
        d, status = assemble(aid, triples)
        counts["assembly_" + status] += 1
        if d:
            nodes = d["gold"] + d["anchors"]
            counts["source_graphs"] += 1
            yield dict(
                article=aid,
                split=str(bucket),
                nodes=nodes,
                edges=d["edges"],
                source=d["source"],
                graph_hash=graph_hash(key(nodes, d["edges"])),
            )


def prepare(grouped):
    old = documents()
    with gzip.open(EDGE_OUT / "queries.jsonl.gz", "rt") as f:
        old.extend(map(json.loads, f))
    old_pairs = {tuple(sorted(d["gold"])) for d in old}
    old_graphs = {graph_hash(key(d["gold"] + d["anchors"], d["edges"])) for d in old}
    seen_pairs = {size: set() for size in (3, 5)}
    seen_graphs = {size: set() for size in (3, 5)}
    output, counts = [], {}
    for split in ("test", "validation", *BUCKETS):
        raw = isinstance(split, int)
        stats = counts[str(split)] = Counter()
        docs = natural(grouped, split, stats) if raw else web(split, stats)
        pool = {3: [], 5: []}
        for d in docs:
            for r in choose(d, raw):
                stats[f"shape_{r['size']}"] += 1
                pool[r["size"]].append(r)
        for size, rows in pool.items():
            n = 0
            for r in sorted(rows, key=lambda x: digest(str(x["article"]))):
                pair = tuple(sorted(r["gold"]))
                gh = r["graph_hash"]
                if (
                    pair in seen_pairs[size]
                    or gh in seen_graphs[size]
                    or (raw and pair in old_pairs)
                ):
                    continue
                r["new"] = gh not in old_graphs and pair not in old_pairs
                seen_pairs[size].add(pair)
                seen_graphs[size].add(gh)
                output.append(r)
                n += 1
                if n == (200 if raw else 250):
                    break
            stats[f"selected_{size}"] = n
    write_archive(OUT / "queries.jsonl.gz", output)
    (OUT / "cohorts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(counts)


def followup():
    prior = documents()
    with gzip.open(EDGE_OUT / "queries.jsonl.gz", "rt") as f:
        prior.extend(map(json.loads, f))
    pairs = {tuple(sorted(r["gold"])) for r in prior}
    graphs = {graph_hash(key(r["gold"] + r["anchors"], r["edges"])) for r in prior}
    with gzip.open(OUT / "queries.jsonl.gz", "rt") as f:
        for r in map(json.loads, f):
            pairs.add(tuple(sorted(r["gold"])))
            graphs.add(r["graph_hash"])
    counts = Counter()
    seen = {4: set(), 5: set()}
    selected = []
    for d in web("train", counts):
        if d["graph_hash"] in graphs:
            continue
        counts["unseen_graphs"] += 1
        for r in choose(d, False, ((2, 1), (1, 2), (2, 2)), pairs):
            size = r["size"]
            counts[f"eligible_new_{size}"] += 1
            pair = tuple(sorted(r["gold"]))
            if pair in seen[size] or len(seen[size]) >= 250:
                continue
            seen[size].add(pair)
            selected.append(dict(new=True, **r))
    write_archive(OUT / "followup-queries.jsonl.gz", selected)
    counts.update({f"selected_{s}": len(v) for s, v in seen.items()})
    (OUT / "followup-cohorts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    groups, _ = read_articles(set(BUCKETS))
    prepare(groups)
    followup()
