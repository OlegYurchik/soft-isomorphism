"""Deterministic graph matching and controlled variants for the OPIEC experiment."""

import re
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product

METHODS = ("lexical", "votes", "witness", "overlap_allowed", "shared_allowed")


def two(pairs, disjoint=True):
    """Two distinct oriented pairs; repeated endpoints cannot add independent support."""
    if len(pairs) < 2:
        return False
    if not disjoint:
        return True
    return any(a != c and a != d and b != c and b != d for (a, b), (c, d) in combinations(pairs, 2))


def support(edges, relation, excluded, props):
    result = defaultdict(set)
    for a, r, b in edges:
        if r == relation and a not in excluded and b not in excluded:
            for p in props(a, b):
                result[p].add((a, b))
    return result


def choose(witnesses, method):
    if not witnesses:
        return None
    if method == "votes":
        most = max(map(len, witnesses.values()))
        best = [p for p, pairs in witnesses.items() if len(pairs) == most]
        return (best[0], float(most)) if len(best) == 1 else None
    disjoint = method != "overlap_allowed"
    winners = []
    for p, pairs in witnesses.items():
        if not two(pairs, disjoint):
            continue
        if method == "shared_allowed":
            # Use raw supports for both sides of each contest, retaining the two-vote veto.
            ok = all(not two(other, disjoint) for q, other in witnesses.items() if q != p)
        else:
            ok = all(
                two(pairs - other, disjoint) and not two(other - pairs, disjoint)
                for q, other in witnesses.items()
                if q != p
            )
        if ok:
            winners.append((p, float(len(pairs))))
    return winners[0] if len(winners) == 1 else None


@lru_cache(maxsize=16384)
def fragments(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text.lstrip("~")).casefold()
    words = ["^" + w + "$" for w in re.findall(r"\w+", text)]
    return {w[i : i + 3] for w in words for i in range(len(w) - 2)}


def similarity(a, b):
    x, y = fragments(a), fragments(b)
    return len(x & y) / max(1, len(x | y))


def directed(a, p, b):
    return (b, p[1:], a) if p.startswith("~") else (a, p, b)


def match(article, target, candidates, props, method):
    """Hold out both entity clusters; enumerate their assignments in the entire incident graph."""
    a, _, b = target
    hidden = {a, b}
    assignments = [
        dict(zip((a, b), xy, strict=True))
        for xy in product(candidates[a], candidates[b])
        if xy[0] != xy[1]
    ]
    # Distinct known vertices must retain distinct images.
    anchors = {v for h, _, t in article for v in (h, t)} - hidden
    assignments = [m for m in assignments if not set(m.values()) & anchors]
    if not assignments:
        return None, 0, 0
    incident = [e for e in article if hidden & {e[0], e[2]}]
    excluded = hidden | set(candidates[a]) | set(candidates[b])
    records = []
    reads = 0
    for h, r, t in incident:
        images = {(m.get(h, h), m.get(t, t)) for m in assignments}
        available = {xy: props(*xy) for xy in images}
        reads += len(images)
        if method == "lexical":
            values = {p: similarity(r, p) for opts in available.values() for p in opts}
            high = max(values.values(), default=0)
            allowed = {p for p, v in values.items() if v == high and high > 0}
        else:
            forbidden = excluded | {h, t}
            reads += sum(
                s == r and x not in forbidden and y not in forbidden for x, s, y in article
            )
            result = choose(support(article, r, forbidden, props), method)
            allowed = {result[0]} if result else set()
            high = result[1] if result else 0
        facts = {
            xy: {directed(xy[0], p, xy[1]) for p in opts & allowed}
            for xy, opts in available.items()
        }
        records.append(((h, r, t), facts, high))
    best_score = -1
    same = set()
    confidence = 0
    for m in assignments:
        found = []
        score = 0
        for e, facts, weight in records:
            h, _, t = e
            hits = facts[m.get(h, h), m.get(t, t)]
            score += bool(hits)
            if e == target:
                found = list(hits) if hits else [None]
                confidence = weight
        if score > best_score:
            best_score = score
            same = set(found)
        elif score == best_score:
            same.update(found)
    if len(same) == 1 and None not in same:
        return (same.pop(), confidence), len(assignments), reads
    return None, len(assignments), reads
