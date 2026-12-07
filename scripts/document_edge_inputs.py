"""Prepare ordered masked queries from Enriched WebNLG and archived OPIEC graphs."""

import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from document_join_search import documents
from document_subgraph_inputs import components, write_archive

OUT = Path("docs/benchmarks/document-edge-choice")
XML = Path("data/evaluation/webnlg-enriched")


def fragment(edges):
    """First in discourse order among three-edge paths with two different fixed anchors."""
    center = [i for i, (h, _, t) in enumerate(edges) if {h, t} == {0, 1}]
    spokes = [i for i, (h, _, t) in enumerate(edges) if min(h, t) < 2 <= max(h, t)]
    if not center or len(spokes) < 4:
        return None
    choices = []
    for i, j in combinations(spokes, 2):
        a, b = edges[i][::2], edges[j][::2]
        if min(a) != min(b) and max(a) != max(b):
            choices.append(sorted([center[0], i, j]))
    if choices:
        seed = min(choices)
        return seed, [i for i in spokes if i not in seed]
    return None


def web_query(triples):
    order = list(dict.fromkeys(v for h, _, t in triples for v in (h, t)))
    adj = defaultdict(set)
    for h, _, t in triples:
        if h == t:
            return None
        adj[h].add(t)
        adj[t].add(h)
    if len(list(components(adj))) != 1:
        return None
    best = None
    for i, j in combinations(range(len(order)), 2):
        x, y = order[i], order[j]
        if y not in adj[x]:
            continue
        nodes = [x, y, *(u for u in order if u != x and u != y)]
        edges = [[nodes.index(h), p, nodes.index(t)] for h, p, t in triples]
        selected = fragment(edges)
        if selected:
            rank = (-min(len(adj[x]), len(adj[y])), -len(adj[x]) - len(adj[y]), i, j)
            if best is None or rank < best[0]:
                best = (rank, nodes, edges, *selected)
    return best


def key(nodes, edges):
    return tuple(sorted((nodes[h], p, nodes[t]) for h, p, t in edges))


def main():
    old = documents()
    old_pairs = {tuple(sorted(d["gold"])) for d in old}
    old_graphs = {key(d["gold"] + d["anchors"], d["edges"]) for d in old}
    seen_pairs, seen_graphs = set(), set()
    reports, rows = {}, []
    manifest = {}
    for split in ("test", "dev", "train"):
        counts = Counter()
        for path in sorted((XML / split).glob("[567]triples/*.xml")):
            manifest[str(path.relative_to(XML))] = hashlib.sha256(path.read_bytes()).hexdigest()
            for entry in ET.parse(path).iter("entry"):
                counts["source_entries"] += 1
                expected = {e.text.strip() for e in entry.findall("modifiedtripleset/*")}
                lex = None
                for candidate in entry.findall("lex"):
                    seq = [e.text.strip() for e in candidate.findall("sortedtripleset/*/striple")]
                    if (
                        candidate.get("comment") == "good"
                        and candidate.findtext("text")
                        and len(seq) == len(expected)
                        and set(seq) == expected
                    ):
                        lex = candidate
                        break
                if lex is None:
                    continue
                counts["fully_ordered"] += 1
                triples = [tuple(s.strip() for s in e.split(" | ")) for e in seq]
                if not all(len(e) == 3 for e in triples):
                    continue
                result = web_query(triples)
                if result is None:
                    continue
                counts["eligible"] += 1
                _, nodes, edges, seed, clues = result
                pair, graph = tuple(sorted(nodes[:2])), key(nodes, edges)
                if pair in seen_pairs or graph in seen_graphs:
                    continue
                seen_pairs.add(pair)
                seen_graphs.add(graph)
                new = pair not in old_pairs and graph not in old_graphs
                counts["new_to_previous"] += new
                counts["selected"] += 1
                rows.append(
                    dict(
                        article=f"{path.relative_to(XML)}#{entry.get('eid')}/{lex.get('lid')}",
                        split="web-" + split,
                        edges=edges,
                        seed=seed,
                        clues=clues,
                        gold=nodes[:2],
                        anchors=nodes[2:],
                        new=new,
                    )
                )
        reports["web-" + split] = counts
    if len(manifest) != 51:
        raise ValueError("Expected the 51 English XML files with 5–7 triples in v2.0.")
    for d in old:
        if "source" not in d:
            continue
        split = "opiec-" + d["split"]
        counts = reports.setdefault(split, Counter())
        counts["source_entries"] += 1
        ordered = sorted(
            zip(d["edges"], d["source"]),
            key=lambda item: tuple(map(int, item[1]["id"].split("_")[2:])),
        )
        edges, ids = [], []
        for edge, source in ordered:
            if edge not in edges:
                edges.append(edge)
                ids.append(source["id"])
        selected = fragment(edges)
        if selected:
            seed, clues = selected
            counts["selected"] += 1
            rows.append(
                dict(
                    article=d["article"],
                    split=split,
                    gold=d["gold"],
                    anchors=d["anchors"],
                    edges=edges,
                    seed=seed,
                    clues=clues,
                    source_ids=ids,
                    new=False,
                )
            )
    write_archive(OUT / "queries.jsonl.gz", rows)
    (OUT / "inputs.json").write_text(
        json.dumps(dict(cohorts=reports, sha256=manifest), indent=2) + "\n"
    )
    print(reports)


if __name__ == "__main__":
    main()
