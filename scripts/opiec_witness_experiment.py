"""Measure natural coverage and compare graph correspondences against external human labels."""

import gzip
import hashlib
import json
import math
import pickle
import re
import sqlite3
import time
from collections import Counter, defaultdict
from functools import lru_cache

from factkg_e1_pilot import direct_id_variants, link_candidates
from factkg_h11_type_sample import KG
from opiec_witness_extract import OUT, RAW, dsa_text
from opiec_witness_match import METHODS, choose, match, support, two


def published():
    cases = {}
    uid = None
    for line in dsa_text().splitlines():
        if line.startswith("#") and "ID:Wiki_" in line and re.match(r"#\d+", line):
            uid = re.search(r"ID:(Wiki_\d+_\d+_\d+)", line)[1]
            if uid in cases:
                raise ValueError(f"Duplicate DSA case {uid}")
            cases[uid] = {}
        elif line.startswith("<"):
            a, p, b = re.findall(r"<http://dbpedia.org/(?:resource|ontology)/([^>]+)>", line)
            cases[uid][a, p, b] = int(line.split("\t")[-1].split()[0])
    if len(cases) != 100 or not all(cases.values()):
        raise ValueError("Incomplete human annotation file")
    return cases


def write_jsonl(name, rows):
    with (OUT / name).open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_articles():
    articles = defaultdict(set)
    ids = set(published())
    targets = {}
    selected = defaultdict(set)
    with gzip.open(RAW / "sample.jsonl.gz", "rt") as f:
        for line in f:
            aid, uid, row = json.loads(line)
            article = articles[aid]
            if uid in ids:
                selected[uid].add(tuple(row) if row else None)
            if row:
                article.add(tuple(row[:3]))
    for uid, rows in selected.items():
        nonempty = rows - {None}
        if len(nonempty) > 1:
            raise ValueError(f"Ambiguous source identifier: {uid}")
        targets[uid] = next(iter(nonempty), None)
    return articles, targets


def natural(article, blocked, props):
    counts = Counter()
    groups = defaultdict(set)
    for h, r, t in article:
        groups[r].add((h, t))
    examples = []
    for h, r, t in sorted(article):
        counts["edges_before_exclusion"] += 1
        if tuple(sorted((h, t))) in blocked:
            counts["excluded_pairs_edges"] += 1
            continue
        counts["edges"] += 1
        if len(groups[r]) == 1:
            counts["singleton_label"] += 1
        if len(groups[r]) < 3:
            continue
        counts["label_has_three_pairs"] += 1
        others = {(x, y) for x, y in groups[r] if x not in (h, t) and y not in (h, t)}
        if not two(others):
            continue
        counts["two_disjoint"] += 1
        w = support(article, r, {h, t}, props)
        if w and two(set().union(*w.values())):
            counts["two_pairs_with_any_property"] += 1
        possible = {p for p, pairs in w.items() if two(pairs)}
        if not possible:
            continue
        counts["common_property_bound"] += 1
        observed = props(h, t)
        if possible & observed:
            counts["bound_with_gold_edge"] += 1
        result = choose(w, "witness")
        if result:
            counts["winner_with_gold_anchors"] += 1
            p = result[0]
            if p in observed:
                counts["winner_with_gold_edge"] += 1
            examples.append(
                dict(
                    target=[h, r, t],
                    property=p,
                    target_has_property=p in observed,
                    supports=sorted(w[p]),
                    competing=sorted(set(w) - {p}),
                )
            )
    return counts, examples


def candidate_lookup(db, kg):
    @lru_cache(maxsize=3000)
    def candidates(label):
        ids = direct_id_variants(label, kg) + link_candidates(db, label)
        return list(dict.fromkeys(i for i in ids if i in kg))[:5]

    return candidates


def masked_inputs(article, source, candidates):
    h, r, t, hs, ts = source
    hide = {h: "@subject", t: "@object"}
    masked = sorted((hide.get(a, a), s, hide.get(b, b)) for a, s, b in article)
    return (
        masked,
        ("@subject", r, "@object"),
        {"@subject": candidates(hs), "@object": candidates(ts)},
    )


def evaluate(articles, targets, kg):
    def pairs(a, b):
        return frozenset(p for p, tails in kg.get(a, {}).items() if b in tails)

    props = lru_cache(maxsize=131072)(pairs)
    dsa = published()
    dsa_articles = {int(uid.split("_")[1]) for uid in dsa}
    dev = {
        tuple(sorted((a, b)))
        for aid, edges in articles.items()
        if aid not in dsa_articles and aid % 251 == 31
        for a, _, b in edges
    }
    by_article, samples = [], []
    summary = {}
    for split, bucket in (("development", 31), ("holdout", 157)):
        total = Counter()
        for aid, article in sorted(articles.items()):
            if aid in dsa_articles or aid % 251 != bucket:
                continue
            counts, examples = natural(article, dev if split == "holdout" else set(), props)
            total["articles_in_extract"] += 1
            total["articles_with_edges"] += bool(counts["edges"])
            for name in ("two_disjoint", "common_property_bound", "winner_with_gold_edge"):
                total["articles_" + name] += bool(counts[name])
            total.update(counts)
            by_article.append(dict(article=aid, split=split, **counts))
            samples.extend(dict(article=aid, split=split, **e) for e in examples)
        total["required_for_one_percent"] = math.ceil(total["edges"] / 100)
        summary[split] = total
    write_jsonl("articles.jsonl", by_article)
    write_jsonl("witnesses.jsonl", samples)
    rows = []
    with sqlite3.connect("file:data/factkg/index/entities-fts.sqlite?mode=ro", uri=True) as db:
        candidates = candidate_lookup(db, kg)

        for uid, human in sorted(dsa.items()):
            source = targets.get(uid)
            row = dict(id=uid, source_present=uid in targets, eligible=bool(source), methods={})
            rows.append(row)
            if not source:
                continue
            aid = int(uid.split("_")[1])
            h, r, t, hs, ts = source
            hc, tc = candidates(hs), candidates(ts)
            gold_pairs = {frozenset((x, y)) for x, _, y in human}
            if len(gold_pairs) != 1:
                raise ValueError(f"Inconsistent DSA endpoints {uid}")
            expected = gold_pairs.pop()
            row.update(
                target=source[:3],
                surface=[hs, ts],
                candidates=[hc, tc],
                gold_in_candidates=h in hc and t in tc,
                source_agrees_with_dsa=set((h, t)) == expected,
            )
            # Convert document clusters to opaque variables before calling any matcher.
            args = masked_inputs(articles[aid], source, candidates)
            for method in METHODS:
                tick = time.process_time()
                out, assignments, reads = match(
                    *args,
                    props,
                    method,
                )
                cpu = time.process_time() - tick
                v = dict(reads=reads, assignments=assignments, cpu_seconds=cpu)
                row["methods"][method] = v
                if out:
                    fact, confidence = out
                    if {fact[0], fact[2]} != expected:
                        outcome = "wrong_endpoints"
                    elif fact not in human:
                        outcome = "unjudged"
                    else:
                        outcome = "equivalent" if human[fact] == 1 else "not_equivalent"
                    v.update(triple=fact, confidence=confidence, outcome=outcome)
    write_jsonl("dsa.jsonl", rows)
    dcounts = dict(
        all_ids=len(rows),
        source_present=sum(r["source_present"] for r in rows),
        eligible=sum(r["eligible"] for r in rows),
        source_agrees_with_dsa=sum(bool(r.get("source_agrees_with_dsa")) for r in rows),
        gold_in_candidates=sum(bool(r.get("gold_in_candidates")) for r in rows),
    )
    for method in METHODS:
        counts = Counter()
        for row in rows:
            v = row["methods"].get(method, {})
            counts[v.get("outcome", "abstain")] += 1
            counts["reads"] += v.get("reads", 0)
            counts["assignments"] += v.get("assignments", 0)
            counts["cpu_seconds"] += v.get("cpu_seconds", 0)
        dcounts[method] = counts
    # Apply the fixed working point even when only some controls can reach it.
    quota = math.ceil(dcounts["eligible"] / 100)
    point = {}
    for method in METHODS:
        answered = [r for r in rows if "triple" in r["methods"].get(method, {})]
        ranked = sorted(
            answered,
            key=lambda r: (
                -r["methods"][method]["confidence"],
                hashlib.sha256(r["id"].encode()).hexdigest(),
            ),
        )
        point[method] = {
            "available": len(answered),
            "required": quota,
            "reached": len(answered) >= quota,
            "at_quota": [
                {"id": r["id"], "outcome": r["methods"][method]["outcome"]} for r in ranked[:quota]
            ]
            if len(answered) >= quota
            else [],
        }
    dcounts["one_percent"] = point
    summary["dsa"] = dcounts
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    docs, target_rows = load_articles()
    print("Selected articles:", len(docs), flush=True)
    with KG.open("rb") as stream:
        graph = pickle.load(stream)
    evaluate(docs, target_rows, graph)
