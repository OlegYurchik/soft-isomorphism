"""Count assignments for a fully specified directed pattern with both names hidden."""

import gzip
import json
import pickle
from collections import Counter, defaultdict

from document_join_search import OUT, documents
from document_subgraph_inputs import write_archive
from factkg_h11_type_sample import KG

MAX_ALTERNATIVES = 100
SPLITS = {"test", "validation", "197", "229"}


def anchor_postings(graph, templates):
    # Rebuild the required incoming lists from the physical outgoing facts. This
    # diagnostic should not depend on completeness of the snapshot's "~" cache.
    needed = defaultdict(set)
    for anchors, edges in templates:
        for h, predicate, t in edges:
            if h < 2 <= t:
                needed[predicate].add(anchors[t - 2])
    incoming = defaultdict(set)
    for subject, props in graph.items():
        for predicate, objects in props.items():
            if predicate in needed:
                for obj in needed[predicate].intersection(objects):
                    incoming[obj, predicate].add(subject)
    return incoming


def count_alternatives(graph, incoming, anchors, edges, gold, cap=MAX_ALTERNATIVES):
    restrictions = [[], []]
    central = []
    for h, predicate, t in edges:
        if h < 2 <= t:
            restrictions[h].append(incoming.get((anchors[t - 2], predicate), ()))
        elif t < 2 <= h:
            restrictions[t].append(graph.get(anchors[h - 2], {}).get(predicate, ()))
        elif h < 2 and t < 2:
            central.append((h, predicate, t))
        elif anchors[t - 2] not in graph.get(anchors[h - 2], {}).get(predicate, ()):
            raise ValueError("Missing evidence between anchors")
    domains = []
    for lists in restrictions:
        first, *others = sorted(lists, key=len)
        values = set(first)
        for group in others:
            values.intersection_update(group)
        domains.append({v for v in values if v not in anchors and not v.startswith('"')})
    if not all(g in pool for g, pool in zip(gold, domains, strict=True)):
        raise ValueError("Reference binding lost during exact enumeration")
    if not all(gold[t] in graph.get(gold[h], {}).get(p, ()) for h, p, t in central):
        raise ValueError("Reference binding lacks a central fact")
    without_central = len(domains[0]) * len(domains[1]) - len(domains[0] & domains[1])
    start, predicate, end = min(central, key=lambda e: (len(domains[e[0]]), e))
    count, witness = 0, None
    for x in sorted(domains[start]):
        targets = domains[end].intersection(graph.get(x, {}).get(predicate, ()))
        for y in sorted(targets):
            pair = (x, y) if start == 0 else (y, x)
            if x == y or pair == tuple(gold):
                continue
            if all(pair[t] in graph.get(pair[h], {}).get(p, ()) for h, p, t in central):
                count += 1
                if witness is None:
                    witness = pair
                if count >= cap:
                    return count, True, witness, without_central
    return count, False, witness, without_central


def score_returned_shapes(graph, docs, rows):
    # Oracle predicates define an offline diagnostic only; the original search is frozen.
    by_id = {r["article"]: r for r in rows}
    totals = defaultdict(Counter)
    examples = []
    with gzip.open(OUT / "runs.jsonl.gz", "rt") as source:
        for run in map(json.loads, source):
            ref = by_id.get(run["article"])
            if ref is None or run["limit"] != 512:
                continue
            doc = docs[run["article"]]
            split, mode, arm = run["split"], run["mode"], run["arm"]
            count = totals[split, mode, arm]
            pair = run["pair"]
            if pair is None:
                count["abstain"] += 1
                continue
            nodes = pair + doc["anchors"]
            facts = [(nodes[h], p, nodes[t]) for h, p, t in ref["roles"]]
            same = all(t in graph.get(h, {}).get(p, ()) for h, p, t in facts)
            if pair == ref["gold"]:
                if not same:
                    raise ValueError("Reference binding lost its own pattern")
                count["reference_pair"] += 1
            elif same:
                count["alternative_same_pattern"] += 1
                if arm == "rare" and mode == "soft":
                    examples.append(dict(article=run["article"], pair=pair, facts=facts))
            else:
                count["different_pattern"] += 1
    return dict(
        rows=[dict(split=s, mode=m, arm=a, **v) for (s, m, a), v in sorted(totals.items())],
        examples=examples,
    )


def main():
    docs = {d["article"]: d for d in documents()}
    eligible = []
    with gzip.open(OUT / "oracle.jsonl.gz", "rt") as source:
        for audit in map(json.loads, source):
            if audit["split"] not in SPLITS or not audit["checks"]["directed"]["complete"]:
                continue
            d = docs[audit["article"]]
            edges = [(e["h"], e["best"][1], e["t"]) for e in audit["edges"]]
            eligible.append((d, edges))
    with KG.open("rb") as source:
        graph = pickle.load(source)
    incoming = anchor_postings(graph, ((d["anchors"], edges) for d, edges in eligible))
    stats = defaultdict(Counter)
    rows = []
    for d, edges in eligible:
        anchors, gold = d["anchors"], d["gold"]
        count, capped, other, without_central = count_alternatives(
            graph, incoming, anchors, edges, gold
        )
        witnesses = []
        for pair in (gold, other):
            if pair:
                nodes = [*pair, *anchors]
                facts = [(nodes[h], p, nodes[t]) for h, p, t in edges]
                if not all(t in graph.get(h, {}).get(p, ()) for h, p, t in facts):
                    raise ValueError("Invalid same-predicate witness")
                witnesses.append(facts)
        c = stats[d["split"]]
        c["physically_complete"] += 1
        c["unique_without_central"] += without_central == 1
        c["unique_only_with_central"] += without_central > 1 and count == 0
        c["unique_under_fixed_predicates"] += count == 0
        c["has_indistinguishable_alternative"] += count > 0
        c["at_least_100_alternatives"] += capped
        rows.append(
            dict(
                article=d["article"],
                split=d["split"],
                roles=edges,
                gold=gold,
                assignments_without_central=without_central,
                alternative=other,
                alternative_count=count,
                capped=capped,
                witnesses=witnesses,
            )
        )
    structural = score_returned_shapes(graph, docs, rows)
    (OUT / "structural-scores.json").write_text(
        json.dumps(structural, indent=2, ensure_ascii=False) + "\n"
    )
    write_archive(OUT / "ambiguity.jsonl.gz", rows)
    (OUT / "ambiguity-summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(dict(stats))


if __name__ == "__main__":
    main()
