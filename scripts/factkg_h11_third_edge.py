"""Find three explicit values around one KG vertex. No label or gold anchor is a search input."""

import itertools
import re
from collections import defaultdict

from factkg_e4_experiment import relation_text
from factkg_h11_shared_vertex import exact_anchors, query_stars, surface

ARMS = ("single", "uniform35", "uniform20", "complete", "names", "words", "context")
STOP = set(
    "i a an the is are was were do did does can could he she it in on at for "
    "this that there who what which well yes no and but as of by its i'm".split()
)
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def neighbors(kg, ids, outbound=None):
    return {
        c
        for anchor in ids
        for p, values in kg.get(anchor, {}).items()
        if outbound is None or p.startswith("~") == outbound
        for c in values
        if c and not c.startswith('"') and c != anchor
    }


def physical(centre, anchor, predicate):
    if predicate.startswith("~"):
        return (centre, predicate[1:], anchor)
    return (anchor, predicate, centre)


def links(kg, centre, ids, outbound=None):
    # Looking out from the candidate centre usually visits far fewer triples.
    anchors = set(ids)
    for p, values in kg.get(centre, {}).items():
        if outbound is not None and (not p.startswith("~")) != outbound:
            continue
        for a in values:
            if a in anchors and a != centre:
                yield (a, p[1:], centre) if p.startswith("~") else (centre, p, a)


def distinct(facts, centre):
    values = [t[0] if t[2] == centre else t[2] for t in facts]
    return len({surface(a.strip('"')) for a in values}) == len(facts)


def pick(best, arm, key, facts):
    if arm not in best or key < best[arm][0]:
        best[arm] = (key, facts)


def star_graph(graph, claim, ids, kg):
    labels = {n["id"]: n["label"] for n in graph["nodes"]}
    for focus, others in query_stars(graph):
        if len(others) != 3:
            continue
        slots = []
        for other in sorted(others):
            edges = [
                e
                for e in graph["edges"]
                if {e["source"], e["target"]} == {focus, other} and e.get("polarity") != "negative"
            ]
            if len(edges) != 1:
                break
            e = edges[0]
            candidates = exact_anchors(labels[other], claim, ids.get(other, []), kg)
            if not candidates:
                break
            slots.append((candidates, e["source"] == focus, e["relation"]))
        if len(slots) == 3:
            yield slots


def query_search(kg, encoder, stars):
    best = {}
    seeds = []
    for slots in stars:
        sets = [neighbors(kg, anchors, out) for anchors, out, _ in slots]
        together = set.union(*(left & right for left, right in itertools.combinations(sets, 2)))
        for centre in sorted(together):
            hits = []
            for group, (anchors, out, phrase) in zip(sets, slots, strict=True):
                if centre not in group:
                    continue
                choices = [
                    (encoder.similarity(phrase, t[1]), t) for t in links(kg, centre, anchors, out)
                ]
                if choices:
                    hits.append(min(choices, key=lambda x: (-x[0], x[1])))
            hits.sort(key=lambda h: (-h[0], h[1]))
            scores = [h[0] for h in hits]
            facts = tuple(h[1] for h in hits)
            if len(hits) < 2 or not distinct(facts, centre):
                continue
            eligible = len(hits) == 3 and scores[-1] >= 0.20
            if scores[1] >= 0.35:
                seeds.append(((-sum(scores[:2]), facts[:2], facts), facts if eligible else ()))
            if eligible:
                key = (-sum(scores), facts)
                pick(best, "uniform20", key, facts)
                if scores[1] >= 0.35:
                    pick(best, "complete", key, facts)
                if scores[2] >= 0.35:
                    pick(best, "uniform35", key, facts)
    # The unextended winner is chosen by its first two edges only. The last tie is deterministic.
    if seeds:
        best["single"] = min(seeds, key=lambda s: s[0])
    return {a: best[a][1] if a in best else () for a in ARMS[:4]}


def spans(claim):
    words = WORD.findall(claim)
    for start in range(len(words)):
        for end in range(start + 1, min(start + 10, len(words)) + 1):
            part = words[start:end]
            if not any(
                w.casefold() not in STOP and (w[0].isupper() or any(ch.isdigit() for ch in w))
                for w in part
            ):
                continue
            yield start, end, " ".join(part).casefold()


def lexicon(kg, texts):
    wanted = {name for q in texts for _, _, name in spans(q)}
    ids = defaultdict(list)
    for a in kg:
        name = " ".join(WORD.findall(a.strip('"'))).casefold()
        if name in wanted:
            ids[name].append(a)
    return {
        name: sorted(values, key=lambda a: (a.startswith('"'), a))[:6]
        for name, values in ids.items()
    }


def mentions(claim, index):
    items = [(i, j, n, index[n]) for i, j, n in spans(claim) if n in index]
    return sorted(items, key=lambda m: (-(m[1] - m[0]), -len(m[2]), m[0], m[2]))[:12]


def text_search(kg, encoder, claim, items):
    candidates = []
    for triple in itertools.combinations(sorted(items), 3):
        if any(a[1] > b[0] for a, b in zip(triple, triple[1:])) or len({s[2] for s in triple}) != 3:
            continue
        length = (-sum(j - i for i, j, _, _ in triple), -sum(len(n) for _, _, n, _ in triple))
        candidates.append((length, triple))
    best = {}
    best_length = None
    neighbourhood = {}
    words = set(WORD.findall(claim.casefold())) - STOP
    for length, triple in sorted(candidates):
        if best_length is not None and length > best_length:
            break
        for _, _, _, ids in triple:
            key = tuple(ids)
            if key not in neighbourhood:
                neighbourhood[key] = neighbors(kg, ids)
        overlap = set.intersection(*(neighbourhood[tuple(s[3])] for s in triple))
        for centre in sorted(overlap):
            edge_sets = [sorted(set(links(kg, centre, ids))) for _, _, _, ids in triple]
            if not all(edge_sets):
                continue
            for arm in ARMS[4:]:
                score = 0.0
                facts = []
                for edges in edge_sets:
                    choices = []
                    for edge in edges:
                        pred = relation_text(edge[1])
                        rank = (
                            0.0
                            if arm == "names"
                            else len(words.intersection(pred.split()))
                            if arm == "words"
                            else encoder.similarity(claim, pred)
                        )
                        choices.append((-rank, edge))
                    cost, fact = min(choices)
                    score += cost
                    facts.append(fact)
                if distinct(facts, centre):
                    best_length = length
                    pick(best, arm, (score, tuple(facts)), tuple(facts))
    return {a: best[a][1] if a in best else () for a in ARMS[4:]}
