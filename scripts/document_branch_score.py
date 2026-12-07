"""Recompute contrast certificates, costs and censorship bounds from archived per-arm traces."""

import gzip
import json
from collections import Counter, defaultdict

from document_branch_inputs import OUT
from document_branch_search import arms
from document_subgraph_inputs import write_archive


def read(name):
    with gzip.open(OUT / (name + ".jsonl.gz"), "rt") as f:
        return list(map(json.loads, f))


def decision(run, gold):
    status = run["status"]
    if status == "unique":
        return "correct" if run["hits"][0]["pair"] == gold else "wrong"
    return status


def criterion(variants, gold, feasible, controls):
    joint = variants["joint"]
    confirmed = decision(joint, gold) == "correct" and all(
        variants[c]["status"] == "ambiguous" for c in controls
    )
    could_be_unique = decision(joint, gold) == "correct" or (
        joint["status"] == "limit" and all(h["pair"] == gold for h in joint["hits"])
    )
    possible = (
        feasible
        and could_be_unique
        and all(variants[c]["status"] in ("ambiguous", "limit") for c in controls)
    )
    assert not confirmed or possible
    return confirmed, possible


def checks(run, indices, row, limit):
    cost = sum(run["cost"].values())
    status, hits = run["status"], run["hits"]
    assert cost <= limit and status in ("unique", "empty", "ambiguous", "limit")
    if status == "limit":
        assert cost == limit and len(hits) <= 1
    else:
        assert len(hits) == {"unique": 1, "empty": 0, "ambiguous": 2}[status]
    assert len({tuple(h["pair"]) for h in hits}) == len(hits)
    for h in hits:
        nodes = h["pair"] + row["anchors"]
        assert len(set(nodes)) == len(nodes)
        for i, (a, _, b) in zip(indices, h["facts"], strict=True):
            x, _, y = row["edges"][i]
            assert (a, b) == (nodes[x], nodes[y])


def main():
    queries = read("queries") + read("followup-queries")
    docs = {(d["article"], d["size"]): d for d in queries}
    assert len(queries) == len(docs)
    runs = read("decisions") + read("followup-decisions")
    keys = {
        (d["article"], d["size"], m)
        for d in queries
        for m in (("soft",) if isinstance(d["article"], int) else ("literal", "soft"))
    }

    def key(r):
        return r["article"], r["size"], r["mode"]

    assert {key(r) for r in runs} == keys and len(runs) == len(keys)
    extended = {key(r): r["arms"] for r in read("extended")}
    aggregate = defaultdict(Counter)
    cost_counts = defaultdict(Counter)
    examples = []
    for r in runs:
        d = docs[r["article"], r["size"]]
        gold = d["gold"]
        base = r["arms"]
        hi = extended.get(key(r), {})
        feasible = all(r["gold_edges"])
        indices = arms(r["size"])
        assert set(indices) == set(base)
        assert set(hi) == {m for m, x in base.items() if feasible and x["status"] == "limit"}
        for m, v in base.items():
            checks(v, indices[m], d, 8192)
        for m, v in hi.items():
            checks(v, indices[m], d, 131072)
            assert v["hits"][: len(base[m]["hits"])] == base[m]["hits"]
        ctrls = {
            "both": ["left", "right"],
            "center": ["left", "right", "no_center"],
            "each": (
                ["left", "right", "no_center"]
                if d["size"] == 3
                else ["no_center", *(f"drop_{i}" for i in range(1, d["size"]))]
            ),
        }
        refined = {**base, **hi}
        flags = {}
        for tier, variants in (("primary", base), ("extended", refined)):
            flags[tier] = {
                name: criterion(variants, gold, feasible, controls)
                for name, controls in ctrls.items()
            }
        for name in ctrls:
            a, b = flags["primary"][name]
            c, e = flags["extended"][name]
            assert a <= c <= e <= b
        if flags["extended"]["both"][0] or flags["extended"]["each"][0]:
            alternatives = {
                name: next(h for h in run["hits"] if h["pair"] != gold)
                for name, run in refined.items()
                if run["status"] == "ambiguous"
            }
            examples.append(
                dict(
                    article=d["article"],
                    size=d["size"],
                    mode=r["mode"],
                    new=d["new"],
                    split=d["split"],
                    anchors=d["anchors"],
                    edges=d["edges"],
                    unique=refined["joint"]["hits"][0],
                    alternatives=alternatives,
                    primary={k: v[0] for k, v in flags["primary"].items()},
                    extended={k: v[0] for k, v in flags["extended"].items()},
                )
            )
        group = f"{r['split']}/{r['size']}/{r['mode']}"
        for g in [group, group + "/new"] if d["new"] else [group]:
            counts = aggregate[g]
            counts["n"] += 1
            counts["feasible"] += feasible
            counts["extended_runs"] += len(hi)
            counts["extended_reads"] += sum(sum(v["cost"].values()) for v in hi.values())
            for tier, criteria in flags.items():
                for label, (known, possible) in criteria.items():
                    counts[f"{tier}_{label}"] += known
                    counts[f"{tier}_{label}_possible"] += possible
            for m, run in base.items():
                c = cost_counts[g, m]
                c[decision(run, gold)] += 1
                c["reads"] += sum(run["cost"].values())
    summary = {}
    for group, counts in sorted(aggregate.items()):
        group_arms = {}
        for (g, m), v in cost_counts.items():
            if g == group:
                group_arms[m] = {
                    name: v[name]
                    for name in ("correct", "wrong", "empty", "limit", "ambiguous", "reads")
                }
                group_arms[m]["mean_reads"] = round(v["reads"] / counts["n"], 2)
        summary[group] = dict(counts=counts, arms=group_arms)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_archive(OUT / "contrasts.jsonl.gz", examples)
    for g, v in summary.items():
        if g.endswith("/new"):
            continue
        c = v["counts"]
        print(
            g,
            c["n"],
            c["feasible"],
            [
                (c[f"{t}_{k}"], c[f"{t}_{k}_possible"])
                for t in ("primary", "extended")
                for k in ("both", "center", "each")
            ],
            {
                k: [v["arms"][k][f] for f in ("correct", "wrong", "mean_reads")]
                for k in ("left", "right", "joint")
            },
        )


if __name__ == "__main__":
    main()
