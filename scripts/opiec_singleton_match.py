"""Score directed OPIEC triples using optional role-specific neighborhood weights."""

import math
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product

from opiec_witness_match import similarity

from soft_isomorphism.matching import label_distance

ARMS = ("base", "raw", "degree", "rnm", "f_only", "r_only", "fr")
role_similarity = lru_cache(maxsize=262144)(similarity)
name_distance = lru_cache(maxsize=262144)(label_distance)


def make_inputs(edges, target, surfaces, candidates):
    h, relation, t = target
    hidden = {h: 0, t: 1}
    occupied = {n for a, _, b in edges for n in (a, b)} - hidden.keys()
    lists = [[v for v in group if v not in occupied] for group in candidates]
    assignments = [(x, y) for x, y in product(*lists) if x != y]
    viable = [sorted({pair[i] for pair in assignments}) for i in (0, 1)]
    # Only the two opaque roles (indices 0/1) can change identity; all anchors are fixed.
    context = []
    counts = Counter()
    for a, r, b in edges:
        counts[b, r, False] += 1
        counts[a, r, True] += 1
    for a, r, b in edges:
        if a in hidden and b not in hidden:
            context.append((hidden[a], b, r, False, counts[b, r, False]))
        elif b in hidden and a not in hidden:
            context.append((hidden[b], a, r, True, counts[a, r, True]))
    return dict(
        relation=relation,
        surfaces=surfaces,
        choices=viable,
        assignments=assignments,
        context=context,
    )


class GraphIndex:
    """One exact index for all arms, restricted to nodes and pair lookups they can request."""

    def __init__(self, graph, inputs):
        pairs = defaultdict(set)
        for doc in inputs:
            for x, y in doc["assignments"]:
                pairs[x].add(y)
                pairs[y].add(x)
            for i, z, _, _, _ in doc["context"]:
                for x in doc["choices"][i]:
                    pairs[x].add(z)
                    pairs[z].add(x)
        self.edges = {}
        self.degrees = {}
        self.hist = {}
        self.source_visits = 0
        for node, wanted in pairs.items():
            neighbor = defaultdict(list)
            degree = Counter()
            for p, values in graph.get(node, {}).items():
                self.source_visits += len(values)
                # The snapshot uses sets/lists of distinct objects. Deduplicate explicitly.
                for v in set(values):
                    if v != node and not v.startswith('"'):
                        neighbor[v].append(p)
                        degree[p] += 1
            self.degrees[node] = degree
            self.hist[node] = Counter(tuple(sorted(props)) for props in neighbor.values())
            for v in wanted:
                self.edges[node, v] = tuple(sorted(neighbor.get(v, ())))


def observed(index, x, z, role, reverse, cost):
    cost["pair_lookups"] += 1
    signed = index.edges[x, z]
    cost["property_entries"] += len(signed)
    values = [
        (role_similarity(role, p.lstrip("~")), p) for p in signed if p.startswith("~") == reverse
    ]
    high = max((v for v, _ in values), default=0.0)
    return high, [p for v, p in values if v == high and high > 0]


def context_weights(doc, index, arm, cost):
    slots = defaultdict(dict)
    for i, z, r, rev, d_doc in doc["context"]:
        choices = doc["choices"][i]
        matches = {x: observed(index, x, z, r, rev, cost) for x in choices}
        for x, (s, props) in matches.items():
            value = 0.0
            if s:
                f = 1
                mult = 1
                if arm in ("f_only", "fr"):
                    f = sum(v >= s for v, _ in matches.values())
                if arm in ("r_only", "fr", "degree"):
                    forbidden = [y for y in doc["choices"][1 - i] if y != x]
                    cost["pair_lookups"] += len(forbidden)
                    blocked = [index.edges[x, y] for y in forbidden]
                    if arm == "degree":
                        cost["degree_lookups"] += len(props)
                        mult = min(
                            index.degrees[x][p] - sum(p in ps for ps in blocked) for p in props
                        )
                    else:
                        hist = index.hist[x]
                        good = {
                            p
                            for p in index.degrees[x]
                            if p.startswith("~") == rev and role_similarity(r, p.lstrip("~")) >= s
                        }
                        cost["property_entries"] += len(index.degrees[x])
                        cost["signature_entries"] += len(hist)
                        mult = sum(n for sig, n in hist.items() if not good.isdisjoint(sig))
                        mult -= sum(not good.isdisjoint(ps) for ps in blocked)
                if arm == "rnm":
                    opposite = [p[1:] if rev else "~" + p for p in props]
                    cost["degree_lookups"] += len(opposite)
                    value = s / (d_doc * min(index.degrees[z][p] for p in opposite))
                else:
                    if mult < 1:
                        raise ValueError(
                            "The fixed anchor must be included in the replacement count"
                        )
                    value = s / math.sqrt(f * mult)
            current = slots[i, z]
            current[x] = max(current.get(x, 0), value)
    return slots


def score(doc, index, arm):
    cost = Counter()
    options = []
    a, b = doc["surfaces"]
    for x, y in doc["assignments"]:
        cost["assignments"] += 1
        s, props = observed(index, x, y, doc["relation"], False, cost)
        if props:
            base = (2 - name_distance(a, x) - name_distance(b, y) + s) / 3
            options.extend(((x, p, y), base) for p in props)
    if not options:
        return {}, cost
    ctx = context_weights(doc, index, arm, cost) if arm != "base" else {}
    scores = {}
    for triple, base in options:
        x, _, y = triple
        bonus = sum(weights[(x, y)[i]] for (i, _), weights in ctx.items()) / len(ctx) if ctx else 0
        scores[triple] = round(base + 0.5 * bonus, 12)
    return scores, cost
