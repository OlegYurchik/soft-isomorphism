"""Find a real alternative that bounds every strictly monotone distance-only objective."""

import json
from collections import Counter, defaultdict

from document_paraphrase_inputs import OUT, archive
from document_paraphrase_match import choose, directed_candidates, metric
from factkg_e4_experiment import relation_text


def obstruction(truth, candidates):
    equal = None
    for other in candidates:
        ds = other["distances"]
        if all(x <= y for x, y in zip(ds, truth, strict=True)):
            if ds != truth:
                return "dominated", other
            if equal is None:
                equal = other
    return ("equal", equal) if equal else ("open", None)


def audit(query, facts, distance):
    gold = query["gold"]
    nodes = gold + query["anchors"]
    props = defaultdict(set)
    for a, p, b in facts:
        props[a, b].add(p)
    truth, proof = [], []
    same_pair = []
    position_options = []
    for (h, role, t), phrase in zip(query["edges"], query["phrases"], strict=True):
        a, b = nodes[h], nodes[t]
        options = props[a, b]
        v, p = min(
            (distance(phrase, p), p) for p in options if relation_text(role) == relation_text(p)
        )
        truth.append(v)
        proof.append([a, p, b])
        position_options.append(
            [
                (distance(phrase, p), [a, p, b])
                for p in sorted(options)
                if relation_text(role) != relation_text(p)
            ]
        )
    for i, opts in enumerate(position_options):
        for v, f in opts:
            ds = truth.copy()
            fs = proof.copy()
            ds[i] = v
            fs[i] = f
            same_pair.append(dict(pair=gold, facts=fs, distances=ds))
    edges = [(h, s, t) for (h, _, t), s in zip(query["edges"], query["phrases"], strict=True)]
    rows, _ = directed_candidates(query["anchors"], edges, facts, distance)
    # First try a change to the property on the correct entities, then a different entity pair.
    status, other = obstruction(truth, [*same_pair, *(r for r in rows if r["pair"] != gold)])
    best_gold = next(r for r in rows if r["pair"] == gold)
    pair_status, other_pair = obstruction(
        best_gold["distances"], (r for r in rows if r["pair"] != gold)
    )
    selected = choose(rows, "sum")["hits"]
    exact = bool(
        selected
        and selected[0]["pair"] == gold
        and all(
            relation_text(g[1]) == relation_text(a[1])
            for g, a in zip(proof, selected[0]["facts"], strict=True)
        )
    )
    assert not exact or status == "open" or (status == "equal" and other["pair"] == gold)
    return dict(
        id=query["id"],
        group=query["group"],
        status=status,
        objective_exact=exact,
        truth=dict(pair=gold, distances=truth, facts=proof),
        alternative=other,
        pair_only=dict(
            status=pair_status,
            best_gold=best_gold,
            alternative=other_pair,
            recovered=bool(selected and selected[0]["pair"] == gold),
        ),
    )


def main():
    from factkg_simgrag_paired import Nomic

    rows = {r["id"]: r for r in archive(OUT / "queries.jsonl.gz")}
    pools = [
        p
        for p in archive(OUT / "all-pools.jsonl.gz")
        if not rows[p["id"]]["group"].startswith("opiec")
    ]
    enc = Nomic()
    # Same batching inputs as the full paired run; tiny padding differences can affect literal ties.
    allp = archive(OUT / "all-pools.jsonl.gz")
    strings = {w for r in rows.values() for w in r["anchors"] + r["phrases"]}
    strings.update(p for pool in allp for _, p, _ in pool["facts"])
    enc.encode(strings)
    distance = metric(enc)
    report = [audit(rows[r["id"]], r["facts"], distance) for r in pools]
    original = {r["id"]: r for r in archive(OUT / "all-decisions.jsonl.gz")}
    for r in report:
        h = original[r["id"]]["methods"]["sum"]["hits"]
        assert (
            bool(
                h
                and h[0]["pair"] == r["truth"]["pair"]
                and all(
                    relation_text(a[1]) == relation_text(b[1])
                    for a, b in zip(h[0]["facts"], r["truth"]["facts"], strict=True)
                )
            )
            == r["objective_exact"]
        )
    for g in ("seven", "test", "validation"):
        print(g, Counter((r["status"], r["objective_exact"]) for r in report if r["group"] == g))
    (OUT / "dominance.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
