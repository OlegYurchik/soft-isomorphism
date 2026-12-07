"""Paired graph search on grounded triples, with or without early evidence budgeting."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

from factkg_e4_experiment import OnnxRelationEncoder

# Only directed compositions with an explicit interpretation are admitted.
COMPOSITIONS = {
    "country of birth": (
        ("birth place", "place of birth", "born in"),
        ("country", "located in country"),
    ),
    "birth country": (
        ("birth place", "place of birth", "born in"),
        ("country", "located in country"),
    ),
    "country of death": (("place of death", "died in"), ("country", "located in country")),
    "located in": (("located in", "geographically located in"), ("located in", "country")),
    "part of": (("part of", "is part of"), ("part of", "is part of")),
}


def norm(label):
    return " ".join(re.sub(r"[^\w]+", " ", label.replace("_", " ").casefold()).split())


def grams(label):
    return {label[i : i + 3] for i in range(len(label) - 2)} or {label}


class Graph:
    def __init__(self, paragraphs, tokenizer):
        self.tokenizer = tokenizer
        self.texts = {}
        facts = defaultdict(set)
        for doc in paragraphs:
            for fact in doc["triples"]:
                i = fact["sent_id"]
                key = (doc["title"], i, doc["sentences"][i].strip())
                self.texts[key] = None
                edge = (
                    norm(fact["source"]),
                    norm(fact["relation"]),
                    norm(fact["target"]),
                    fact["polarity"],
                )
                if edge[0] and edge[1] and edge[2] and edge[0] != edge[2]:
                    facts[edge].add(key)
        self.keys = sorted(self.texts)
        self.texts = {key: i for i, key in enumerate(self.keys)}
        self.blocks = [f"{i} | {title} | {s}\n" for i, (title, _, s) in enumerate(self.keys)]
        self.costs = [
            len(x.ids) for x in tokenizer.encode_batch(self.blocks, add_special_tokens=False)
        ]
        self.edges = sorted(facts)
        self.proofs = []
        self.neighbors = defaultdict(list)
        self.predicate_sources = defaultdict(set)
        nodes = set()
        for i, edge in enumerate(self.edges):
            a, r, b, p = edge
            nodes.update((a, b))
            self.neighbors[a, False].append((b, r, p, i))
            self.neighbors[b, True].append((a, r, p, i))
            ids = sorted(self.texts[s] for s in facts[edge])
            self.proofs.append(ids)
            self.predicate_sources[r, p].update(ids)
        self.source_bits = {}
        self.source_min = {}
        for rp, ids in self.predicate_sources.items():
            bits = bytearray(len(self.keys) // 8 + 1)
            for i in ids:
                bits[i // 8] |= 1 << (i % 8)
            self.source_bits[rp] = int.from_bytes(bits, "little")
            self.source_min[rp] = min(self.costs[i] for i in ids)
        self.postings = defaultdict(set)
        self.nodes = nodes
        for node in nodes:
            for gram in grams(node):
                self.postings[gram].add(node)
        self.predicates = sorted({r for r, _ in self.predicate_sources})
        self.encoder = OnnxRelationEncoder()
        self.encoder.encode_many(set(self.predicates))
        self.vector = self.encoder.np.stack([self.encoder.cache[r] for r in self.predicates])

    @lru_cache(maxsize=16384)
    def domain(self, label):
        if label == "?":
            return {}
        label = norm(label)
        if label in self.nodes:
            return {label: 0}
        g = grams(label)
        overlap = Counter(node for gram in g for node in self.postings.get(gram, ()))
        scores = [(n / (len(g) + len(grams(node)) - n), node) for node, n in overlap.items()]
        return {
            node: round(1000 * (1 - score))
            for score, node in sorted(scores, reverse=True)[:4]
            if score >= 0.53
        }

    @lru_cache(maxsize=8192)
    def predicates_for(self, label, top_k=8):
        self.encoder.encode_many({label})
        sims = self.vector @ self.encoder.cache[label]
        ids = (
            self.encoder.np.flatnonzero(sims >= 0.58)
            if top_k is None
            else sims.argsort()[-top_k:][::-1]
        )
        return {
            self.predicates[i]: max(0, round(1000 * (1 - float(sims[i]))))
            for i in ids
            if sims[i] >= 0.58
        }

    def plan(self, graph, *, soft_labels=False, local_relations=False):
        if not graph or not graph["edges"]:
            return None
        labels = {n["id"]: n["label"] for n in graph["nodes"]}
        domains = {n: self.domain(s) for n, s in labels.items()}
        required = {e[k] for e in graph["edges"] for k in ("source", "target")}
        if not soft_labels and any(labels[n] != "?" and not domains[n] for n in required):
            return None
        seeds = [n for n in required if domains[n]]
        if not seeds:
            return None
        anchor = min(
            seeds,
            key=lambda n: (
                sum(len(self.neighbors.get((v, d), ())) for v in domains[n] for d in (False, True)),
                n,
            ),
        )
        soft_names = {
            n: grams(norm(labels[n]))
            for n in required - {anchor}
            if soft_labels and labels[n] != "?"
        }
        pending = list(graph["edges"])
        bound = {anchor}
        steps = []
        while pending:
            usable = [e for e in pending if e["source"] in bound or e["target"] in bound]
            if not usable:
                return None
            edge = min(
                usable,
                key=lambda e: (
                    -sum(n in bound for n in (e["source"], e["target"])),
                    e["relation"],
                    e["source"],
                    e["target"],
                ),
            )
            pending.remove(edge)
            a, b = edge["source"], edge["target"]
            backwards = a not in bound
            if backwards:
                a, b = b, a
            rel = norm(edge["relation"])
            rules = [(self.predicates_for(rel, None if local_relations else 8),)]
            composition = COMPOSITIONS.get(rel)
            if composition and edge["polarity"] == "positive":
                seq = tuple({r: 0 for r in choices} for choices in composition)
                rules.append(seq[::-1] if backwards else seq)
            steps.append((a, b, backwards, rules, edge["polarity"]))
            bound.add(b)
        return anchor, domains, steps, soft_names

    @lru_cache(maxsize=50000)
    def context_cost(self, ids):
        return len(
            self.tokenizer.encode(
                "".join(self.blocks[i] for i in ids), add_special_tokens=False
            ).ids
        )


def search(g, plan, budget, kind, k=64):
    # Equal fixed resource ceilings. Structural search reserves its source budget for packing.
    work = Counter()
    empty = {"sources": [], "cost": 0, "work": {}, "full": False}
    if not plan:
        return empty
    anchor, domains, steps, soft_names = plan
    rows = {}
    best = None
    structural_limit = math.inf

    def charge(key, limit):
        if work[key] >= limit:
            work[key + "_cap"] = 1
            return False
        work[key] += 1
        return True

    # A predicate-index entry contains a bitset of sources and its minimum block cost.
    lower = []
    if kind == "joint":
        for _, _, _, rules, pol in steps:
            options, minimum = 0, math.inf
            for rel in {r for rule in rules for r in rule[0]}:
                if not charge("sources", 1024):
                    return {**empty, "work": dict(work)}
                options |= g.source_bits.get((rel, pol), 0)
                minimum = min(minimum, g.source_min.get((rel, pol), math.inf))
                work["bound_keys"] += 1
            lower.append((options, minimum))

    def finish(edits, witness, paid):
        nonlocal best
        cost = g.context_cost(paid)
        candidate = (edits, cost, witness, paid)
        if cost != sum(g.costs[i] for i in paid):
            raise ValueError("Non-additive tokenization at a block boundary")
        if cost <= budget and (best is None or candidate < best):
            best = candidate

    def evidence(edges, offset=0, paid=frozenset()):
        if offset == len(edges):
            yield tuple(sorted(paid))
            return
        for source in g.proofs[edges[offset]]:
            if not charge("sources", 1024):
                return
            yield from evidence(edges, offset + 1, paid | {source})

    def paths(node, backwards, rule, pol):
        for other, rel, sign, idx in g.neighbors.get((node, backwards), ()):
            if not charge("edges", 3072):
                return
            if sign != pol or rel not in rule[0]:
                continue
            if len(rule) == 1:
                yield other, rule[0][rel], (idx,)
            else:
                for end, delta, tail in paths(other, backwards, rule[1:], pol):
                    if end != node:
                        yield end, rule[0][rel] + delta + 160, (idx,) + tail

    def visit(i, binding, edits, witness, paid):
        nonlocal structural_limit
        if kind == "post" and edits > structural_limit:
            return
        if kind != "post" and best is not None and edits > best[0]:
            return
        if kind == "joint":
            used = sum(1 << j for j in paid)
            seen = 0
            extra = 0
            for options, minimum in sorted(lower[i:], key=lambda row: -row[1]):
                if not options & (used | seen):
                    extra += minimum
                    seen |= options
            if sum(g.costs[j] for j in paid) + extra > budget:
                work["pruned"] += 1
                return
        if i == len(steps):
            if kind == "post":
                rows[witness] = min(edits, rows.get(witness, math.inf))
                if len(rows) > k:
                    worst = max(rows, key=lambda w: (rows[w], w))
                    del rows[worst]
                if len(rows) == k:
                    structural_limit = max(rows.values())
            else:
                finish(edits, witness, paid)
            return
        a, b, rev, rules, pol = steps[i]
        for rule in rules:
            for other, delta, path in paths(binding[a], rev, rule, pol):
                if b in binding and binding[b] != other:
                    continue
                if b not in binding and (
                    other in binding.values()
                    or b not in soft_names
                    and domains[b]
                    and other not in domains[b]
                ):
                    continue
                fee = domains[b].get(other, 0) if b not in binding else 0
                if b not in binding and b in soft_names:
                    candidate = grams(other)
                    fee = round(
                        1000 * (1 - len(soft_names[b] & candidate) / len(soft_names[b] | candidate))
                    )
                next_binding = {**binding, b: other}
                physical = witness + (path,)
                if kind == "post":
                    visit(i + 1, next_binding, edits + delta + fee, physical, ())
                else:
                    for part in evidence(path):
                        union = tuple(sorted(set(paid).union(part)))
                        if g.context_cost(union) <= budget:
                            visit(i + 1, next_binding, edits + delta + fee, physical, union)

    for node, delta in domains[anchor].items():
        visit(0, {anchor: node}, delta, (), ())
    if kind == "post":
        for witness, edits in sorted(rows.items(), key=lambda x: (x[1], x[0]))[:k]:
            for paid in evidence([edge for p in witness for edge in p]):
                finish(edits, witness, paid)
    return dict(
        sources=list(best[3]) if best else [],
        cost=best[1] if best else 0,
        full=best is not None,
        work=dict(work),
        witness=best[2] if best else [],
    )
