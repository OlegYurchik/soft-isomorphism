"""Small exhaustive reference for matching a query and selecting its source passages."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import inf
from pathlib import Path


@dataclass(frozen=True)
class Condition:
    start: str
    end: str
    # Each allowed sequence of directed predicates has an explicit edit cost.
    rules: tuple[tuple[tuple[str, ...], int], ...]


class EvidenceGraph:
    def __init__(self, facts, costs):
        self.outgoing = defaultdict(list)
        self.sources = defaultdict(set)
        self.costs = costs
        for start, predicate, end, source in facts:
            self.outgoing[start, predicate].append((end, source))
            self.sources[predicate].add(source)

    def paths(self, start, predicates):
        if not predicates:
            yield start, (), frozenset()
            return
        first, *rest = predicates
        for next_node, source in self.outgoing.get((start, first), ()):
            for end, tail, sources in self.paths(next_node, rest):
                yield end, ((start, first, next_node),) + tail, sources | {source}


def remaining_cost_bound(domains, paid, costs):
    """Disjoint source domains each require at least one separate new passage."""
    groups = []
    for domain in domains:
        if not domain:
            return inf
        if domain.isdisjoint(paid):
            groups.append((min(costs[source] for source in domain), domain))
    used = set()
    bound = 0
    for minimum, domain in sorted(groups, key=lambda group: -group[0]):
        if domain.isdisjoint(used):
            bound += minimum
            used.update(domain)
    return bound


def matches(graph, query, anchors, budget=inf):
    """The demo takes connected patterns ordered so each start variable is bound."""
    domains = [
        set().union(*(graph.sources.get(path[0], set()) for path, _ in condition.rules))
        for condition in query
    ]

    def extend(index, binding, sources, witness, edits):
        spent = sum(graph.costs[source] for source in sources)
        if spent + remaining_cost_bound(domains[index:], sources, graph.costs) > budget:
            return
        if index == len(query):
            yield edits, spent, witness, tuple(sorted(sources))
            return
        condition = query[index]
        for predicates, penalty in condition.rules:
            for end, path, added in graph.paths(binding[condition.start], predicates):
                if condition.end in binding:
                    if binding[condition.end] != end:
                        continue
                elif end in binding.values():
                    continue
                assigned = {**binding, condition.end: end}
                yield from extend(
                    index + 1, assigned, sources | added, witness + (path,), edits + penalty
                )

    return extend(0, anchors, frozenset(), (), 0)


def pack_after_search(exhaustive, top_k, budget):
    # Keep K distinct physical matches, then allow an optimal choice of sources for each.
    structural_order = sorted((edits, witness) for edits, _, witness, _ in exhaustive)
    retained = set(list(dict.fromkeys(structural_order))[:top_k])
    return min(
        (row for row in exhaustive if (row[0], row[2]) in retained and row[1] <= budget),
        default=None,
    )


def audit_sources(cache):
    with cache.open() as file:
        paragraphs = {row["digest"]: row for row in map(json.loads, file)}
    by_sentence = defaultdict(set)
    for digest, row in paragraphs.items():
        for fact in row["triples"]:
            start, relation, end = (
                fact[key].strip().casefold() for key in ("source", "relation", "target")
            )
            if fact["polarity"] == "positive" and start != end:
                by_sentence[digest, fact["sent_id"]].add((start, relation, end))
    two_steps = 0
    for edges in by_sentence.values():
        for (start, _, end), (other_start, _, other_end) in combinations(edges, 2):
            if len({start, end, other_start, other_end}) == 3 and (
                end == other_start or other_end == start
            ):
                two_steps += 1
                break
    print(f"{len(paragraphs)} distinct paragraphs, {len(by_sentence)} sentences with facts")
    print(f"{two_steps} of these sentences contain a directed path through three entities")


def run_demo():
    # Fictional facts and fixed illustrative passage lengths, independent of any tokenizer.
    graph = EvidenceGraph(
        [
            ("Orbit", "director", "Anna", "film"),
            ("Anna", "birthCountry", "Lira", "bio"),
            ("Orbit", "filmDirector", "Anna", "interview"),
            ("Anna", "birthPlace", "Miren", "interview"),
            ("Miren", "country", "Lira", "gazetteer"),
        ],
        {"film": 34, "bio": 32, "interview": 28, "gazetteer": 16},
    )
    query = [
        Condition("film", "person", ((("director",), 0), (("filmDirector",), 1))),
        Condition("person", "answer", ((("birthCountry",), 0), (("birthPlace", "country"), 1))),
    ]
    anchors = {"film": "Orbit"}
    exhaustive = list(matches(graph, query, anchors))
    for budget in range(81):
        expected = min((row for row in exhaustive if row[1] <= budget), default=None)
        assert min(matches(graph, query, anchors, budget), default=None) == expected

    for budget in (43, 50, 66):
        print(f"Budget {budget}")
        joint = min(matches(graph, query, anchors, budget), default=None)
        for label, result in (
            ("structural top-1 + optimal packing", pack_after_search(exhaustive, 1, budget)),
            (
                "all structural matches + optimal packing",
                pack_after_search(exhaustive, len(exhaustive), budget),
            ),
            ("joint search", joint),
        ):
            summary = (
                "incomplete"
                if result is None
                else f"complete, cost {result[1]}, sources {result[3]}"
            )
            print(f"  {label}: {summary}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-cache", type=Path, help="Count source reuse in a HotpotQA cache")
    args = parser.parse_args()
    if args.audit_cache:
        audit_sources(args.audit_cache)
    else:
        run_demo()
