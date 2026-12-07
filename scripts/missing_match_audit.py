"""Reconstruct the failed cohort and isolate matching constraints on its reference facts."""

import gzip
import json
from collections import defaultdict

from missing_match_inputs import OUT
from source_budget_pilot import TOKENIZER, dataset
from source_budget_search import COMPOSITIONS, Graph, norm, search
from tokenizers import Tokenizer

NAMES, RELATIONS, DIRECTION = 1, 2, 4


def options(graph, query, local, mask):
    """Enumerate physical one/two-hop witnesses using only the supplied reference facts."""
    labels = {n["id"]: n["label"] for n in query["nodes"]}
    domains = {v: graph.domain(s) for v, s in labels.items()}
    adjacency = defaultdict(list)
    for i, (a, r, b, p) in local.items():
        adjacency[a].append((b, r, p, i))
        if mask & DIRECTION:
            adjacency[b].append((a, r, p, i))

    def allowed(v, node):
        return mask & NAMES or labels[v] == "?" or node in domains[v]

    choices = []
    for edge in query["edges"]:
        u, v = edge["source"], edge["target"]
        relation = norm(edge["relation"])
        rules = [(graph.predicates_for(relation),)]
        if relation in COMPOSITIONS and edge["polarity"] == "positive":
            rules.append(COMPOSITIONS[relation])
        offers = set()
        for start in adjacency:
            if not allowed(u, start):
                continue
            for rule in rules:
                paths = [(start, ())]
                for step in rule:
                    paths = [
                        (other, path + (i,))
                        for node, path in paths
                        for other, r, p, i in adjacency.get(node, ())
                        if p == edge["polarity"]
                        and (mask & RELATIONS or r in step)
                        and i not in path
                    ]
                for end, ids in paths:
                    if allowed(v, end) and (u == v) == (start == end):
                        offers.add((start, end, ids))
        choices.append(sorted(offers))
    return choices


def joined(query, choices):
    """Stop at a single complete assignment. Partial feasibility is recorded per query edge."""

    def extend(i, assigned, paths):
        if i == len(choices):
            return paths
        edge = query["edges"][i]
        for a, b, ids in choices[i]:
            extra = {edge["source"]: a, edge["target"]: b}
            if any(k in assigned and assigned[k] != v for k, v in extra.items()):
                continue
            updated = assigned | extra
            if len(set(updated.values())) != len(updated):
                continue
            result = extend(i + 1, updated, paths + [ids])
            if result is not None:
                return result
        return None

    return extend(0, {}, [])


def run():
    paragraphs, queries, splits, gold = dataset()
    graph = Graph(paragraphs.values(), Tokenizer.from_file(str(TOKENIZER)))
    graph.encoder.encode_many(
        {norm(e["relation"]) for r in queries.values() if r["valid"] for e in r["graph"]["edges"]}
    )
    edge_by_source = defaultdict(list)
    for i, sources in enumerate(graph.proofs):
        for s in sources:
            edge_by_source[s].append(i)
    output = []
    for qid in splits["evaluation"]:
        row = queries[qid]
        if not row["valid"]:
            continue
        targets = gold[qid][1]
        if not all(s in graph.texts for s in targets):
            continue
        plan = graph.plan(row["graph"])
        if plan is None:
            continue
        base = search(graph, plan, float("inf"), "post", 64)
        if base["full"]:
            continue
        refs = sorted(graph.texts[t] for t in targets)
        local = {i: graph.edges[i] for s in refs for i in edge_by_source[s]}
        probes = {}
        for mask in range(8):
            choices = options(graph, row["graph"], local, mask)
            probes[str(mask)] = {
                "per_edge": [len(c) for c in choices],
                "witness": joined(row["graph"], choices),
            }
        for mask in range(8):
            if probes[str(mask)]["witness"] is not None:
                for relaxed in (NAMES, RELATIONS, DIRECTION):
                    assert probes[str(mask | relaxed)]["witness"] is not None
        output.append(
            dict(
                qid=qid,
                question=row["question"],
                query=row["graph"],
                base_work=base["work"],
                reference_answers=gold[qid][0],
                sources=[
                    dict(
                        id=s,
                        title=graph.keys[s][0],
                        sentence=graph.keys[s][2],
                        sent_id=graph.keys[s][1],
                    )
                    for s in refs
                ],
                facts=[
                    dict(id=i, edge=e, sources=sorted(set(graph.proofs[i]) & set(refs)))
                    for i, e in sorted(local.items())
                ],
                probes=probes,
            )
        )
    assert len(output) == 114 and len({r["qid"] for r in output}) == 114
    with gzip.open(OUT / "audit.jsonl.gz", "wt") as f:
        for r in output:
            f.write(json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n")
    for mask in range(8):
        probes = [r["probes"][str(mask)] for r in output]
        print(
            mask,
            sum(all(p["per_edge"]) for p in probes),
            sum(p["witness"] is not None for p in probes),
        )
    for item in output[:5]:
        print(
            item["question"],
            [(e["source"], e["relation"], e["target"]) for e in item["query"]["edges"]],
            len(item["facts"]),
        )


if __name__ == "__main__":
    run()
