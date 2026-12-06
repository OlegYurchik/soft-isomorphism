"""Look for exact four-fact conjunctions anywhere in each previously opened document graph."""

import json
import pickle
from collections import Counter, defaultdict

from document_branch_inputs import OUT, shapes, web
from document_branch_score import criterion
from document_branch_search import arms, search
from document_join_search import Index, Query, verify
from document_subgraph_inputs import write_archive
from factkg_e4_experiment import relation_text
from factkg_h11_type_sample import KG

LIMIT = 131072


def collect():
    sources = defaultdict(list)
    counts = {}
    for split in ("test", "validation"):
        c = counts[split] = Counter()
        for d in web(split, c):
            found = set()
            for _, ids, order in shapes(d["edges"], widths=((2, 1), (1, 2))):
                facts = tuple(
                    (d["nodes"][h], p, d["nodes"][t]) for h, p, t in (d["edges"][i] for i in ids)
                )
                gold = tuple(d["nodes"][i] for i in order[:2])
                found.add((gold, facts))
            c["shape_graphs"] += bool(found)
            c["fragment_occurrences"] += len(found)
            for motif in sorted(found):
                sources[motif].append((split, d["article"]))
    return sources, counts


def main():
    sources, counts = collect()
    print("Distinct concrete fragments", len(sources), flush=True)
    with KG.open("rb") as f:
        graph = pickle.load(f)
    index = Index(graph)
    output = []
    per_doc = defaultdict(set)
    for (gold, facts), docs in sources.items():
        anchors = [t if h in gold else h for h, _, t in facts[1:]]
        nodes = [*gold, *anchors]
        assert len(set(nodes)) == 5
        edges = [[nodes.index(h), p, nodes.index(t)] for h, p, t in facts]
        audit = Query(index, "literal", None, 10**12)
        feasible = bool(verify(audit, gold, anchors, edges))
        variants = {}
        if feasible:
            for name in ("joint", "no_center", "drop_1", "drop_2", "drop_3"):
                variants[name] = search(
                    index, "literal", None, anchors, edges, arms(4)[name], LIMIT
                )
                for hit in variants[name]["hits"]:
                    assert all(t in graph[h][p] for h, p, t in hit["facts"])
            assert (
                variants["joint"]["status"] not in ("unique", "empty")
                or variants["joint"]["hits"][0]["pair"] == gold
            )
            # Convert pair tuples to the archived representation used by the shared evaluator.
            for run in variants.values():
                for h in run["hits"]:
                    h["pair"] = list(h["pair"])
            yes, possible = criterion(
                variants, list(gold), True, ["no_center", "drop_1", "drop_2", "drop_3"]
            )
        else:
            yes = possible = False
        for split, article in docs:
            if feasible:
                per_doc[split, article].add("feasible")
            if yes:
                per_doc[split, article].add("confirmed")
            if possible:
                per_doc[split, article].add("possible")
        output.append(
            dict(
                gold=gold,
                anchors=anchors,
                edges=edges,
                sources=docs,
                feasible=feasible,
                confirmed=yes,
                possible=possible,
                arms=variants,
            )
        )
    for split, c in counts.items():
        for label in ("feasible", "confirmed", "possible"):
            c[label + "_graphs"] = sum(
                label in flags for (s, _), flags in per_doc.items() if s == split
            )
            c[label + "_distinct_fragments"] = sum(
                r[label] and any(s == split for s, _ in r["sources"]) for r in output
            )
    totals = dict(
        distinct_fragments=len(output),
        feasible=sum(r["feasible"] for r in output),
        confirmed=sum(r["confirmed"] for r in output),
        possible=sum(r["possible"] for r in output),
    )
    totals["diagnostic_search_reads"] = sum(
        sum(v["cost"].values()) for r in output for v in r["arms"].values()
    )
    write_archive(OUT / "literal-census.jsonl.gz", output)
    (OUT / "literal-census-summary.json").write_text(
        json.dumps(dict(splits=counts, totals=totals), indent=2) + "\n"
    )
    print(counts, totals, flush=True)


def resolve_from_witnesses():
    """A competing pair observed under several deletions may already have all four facts."""
    import gzip

    with gzip.open(OUT / "literal-census.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    cases = []
    for r in rows:
        if not r["confirmed"]:
            continue
        masks = arms(4)
        alternatives = []
        for name in ("no_center", "drop_1", "drop_2", "drop_3"):
            (missing,) = set(range(4)) - set(masks[name])
            hit = next(h for h in r["arms"][name]["hits"] if h["pair"] != r["gold"])
            alternatives.append(
                dict(
                    missing_edge=missing,
                    pair=hit["pair"],
                    supported_edges=masks[name],
                    facts=hit["facts"],
                )
            )
        cases.append(
            dict(
                sources=r["sources"],
                anchors=r["anchors"],
                edges=r["edges"],
                answer=r["arms"]["joint"]["hits"][0],
                alternatives=alternatives,
            )
        )
    (OUT / "four-edge-cases.json").write_text(
        json.dumps(cases, indent=2, ensure_ascii=False) + "\n"
    )
    ruled_out = []
    for r in rows:
        if not r["possible"] or r["confirmed"]:
            continue
        proofs = defaultdict(dict)
        for name, run in r["arms"].items():
            for hit in run["hits"]:
                pair = tuple(hit["pair"])
                if list(pair) == r["gold"]:
                    continue
                nodes = [*pair, *r["anchors"]]
                for i, fact in zip(arms(4)[name], hit["facts"], strict=True):
                    h, p, t = r["edges"][i]
                    assert [nodes[h], relation_text(p), nodes[t]] == [
                        fact[0],
                        relation_text(fact[1]),
                        fact[2],
                    ]
                    proofs[pair][i] = fact
        for pair, proof in proofs.items():
            if len(proof) == 4:
                ruled_out.append(
                    dict(
                        sources=r["sources"],
                        gold=r["gold"],
                        pair=pair,
                        edges=r["edges"],
                        facts=[proof[i] for i in range(4)],
                    )
                )
                break
    result = dict(
        unresolved_before=sum(r["possible"] and not r["confirmed"] for r in rows),
        ruled_out=ruled_out,
    )
    result["unresolved_after"] = result["unresolved_before"] - len(ruled_out)
    (OUT / "literal-census-resolution.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
    resolve_from_witnesses()
