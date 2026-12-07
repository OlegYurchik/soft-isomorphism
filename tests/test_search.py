from soft_isomorphism.matching import Edge, Node, Triple
from soft_isomorphism.search import (
    _coupled_lower_bound,
    _lower_bound,
    beam_search,
    exhaustive_search,
)


def sample():
    query = [Node("a", "Alice"), Node("b", "Book")]
    kg_nodes = {"A": Node("A", "Alice"), "B": Node("B", "Book"), "C": Node("C", "Carol")}
    kg_edges = [Triple("A", "author", "B"), Triple("C", "author", "B")]
    candidates = {"a": ["A", "C"], "b": ["B"]}
    return query, [Edge("a", "author", "b")], kg_nodes, kg_edges, candidates


def test_beam_matches_exhaustive_on_small_graph():
    args = sample()
    exact = exhaustive_search(*args)
    beam = beam_search(*args)
    assert exact.matches[0].mapping == {"a": "A", "b": "B"}
    assert beam.matches[0].mapping == exact.matches[0].mapping
    assert beam.matches[0].total_cost == 0
    assert beam.optimal_within_candidates


def test_beam_never_claims_optimum_after_pruning():
    outcome = beam_search(*sample(), beam_width=1)
    assert outcome.matches
    assert not outcome.optimal_within_candidates


def test_budget_exhaustion_is_visible():
    outcome = beam_search(*sample(), max_expansions=1)
    assert outcome.stop_reason == "budget_exhausted"
    assert not outcome.matches


def test_direction_matters_for_search():
    query, edges, kg_nodes, _, candidates = sample()
    reverse = [Triple("B", "author", "A")]
    result = exhaustive_search(query, edges, kg_nodes, reverse, candidates)
    assert result.matches[0].total_cost > 0


def test_coupled_bound_matches_exhaustive_result():
    query = [Node("a", "Alice"), Node("b", "Book"), Node("c", "Carol")]
    kg_nodes = {
        "A": Node("A", "Alice"),
        "B": Node("B", "Book"),
        "C": Node("C", "Carol"),
        "X": Node("X", "Xavier"),
        "Y": Node("Y", "Yvonne"),
    }
    kg_edges = [
        Triple("A", "left", "B"),
        Triple("A", "right", "C"),
        Triple("X", "left", "B"),
        Triple("Y", "right", "C"),
    ]
    edges = [Edge("a", "left", "b"), Edge("a", "right", "c")]
    candidates = {"a": ["A", "X", "Y"], "b": ["B"], "c": ["C"]}
    exact = exhaustive_search(query, edges, kg_nodes, kg_edges, candidates)
    coupled = beam_search(
        query, edges, kg_nodes, kg_edges, candidates, beam_width=3, bound_strategy="coupled"
    )
    assert coupled.matches[0].mapping == exact.matches[0].mapping
    assert coupled.matches[0].total_cost == exact.matches[0].total_cost


def test_coupled_bound_keeps_one_candidate_for_two_unfinished_edges():
    query = [Node("a", "A"), Node("x", "?"), Node("b", "B")]
    kg_nodes = {name: Node(name, name) for name in ("A", "B", "X1", "X2")}
    edges = [Edge("a", "r", "x"), Edge("b", "s", "x")]
    kg_edges = [Triple("A", "r", "X1"), Triple("B", "s", "X2")]
    candidates = {"a": ["A"], "x": ["X1", "X2"], "b": ["B"]}
    partial = {"a": "A", "b": "B"}
    by_pair = {(triple.source, triple.target): [triple.relation] for triple in kg_edges}
    independent = _lower_bound(query, edges, kg_nodes, by_pair, partial)
    coupled = _coupled_lower_bound(query, edges, kg_nodes, kg_edges, candidates, partial)
    assert coupled > independent
