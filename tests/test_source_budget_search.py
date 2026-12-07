import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from source_budget_search import Graph, search  # noqa: E402


def test_local_relations_keep_ninth_predicate_but_preserve_similarity_threshold():
    np = pytest.importorskip("numpy")
    graph = object.__new__(Graph)
    graph.predicates = [f"predicate-{i}" for i in range(10)]
    similarities = [0.98, 0.93, 0.89, 0.81, 0.75, 0.70, 0.64, 0.61, 0.58, 0.57]
    graph.vector = np.array(similarities)[:, None]
    graph.encoder = SimpleNamespace(
        np=np, cache={"relation": np.array([1.0])}, encode_many=lambda _: None
    )
    strict = graph.predicates_for("relation")
    local = graph.predicates_for("relation", None)
    assert set(strict) == set(graph.predicates[:8])
    assert local == {**strict, "predicate-8": 420}


def test_shared_passage_and_longer_path_survive_partial_cost_bound():
    # The second source also supports the more expensive first structural edge.
    costs = [34, 28, 16, 32]
    graph = SimpleNamespace(
        neighbors={
            ("film", False): [("anna", "director", "+", 0), ("anna", "filmmaker", "+", 1)],
            ("anna", False): [("lira", "birth country", "+", 2), ("miren", "birthplace", "+", 3)],
            ("miren", False): [("lira", "country", "+", 4)],
        },
        proofs=[[0], [1], [3], [1], [2]],
        costs=costs,
        source_bits={
            ("director", "+"): 1,
            ("filmmaker", "+"): 2,
            ("birth country", "+"): 8,
            ("birthplace", "+"): 2,
            ("country", "+"): 4,
        },
        source_min={
            ("director", "+"): 34,
            ("filmmaker", "+"): 28,
            ("birth country", "+"): 32,
            ("birthplace", "+"): 28,
            ("country", "+"): 16,
        },
        context_cost=lambda ids: sum(costs[i] for i in ids),
    )
    plan = (
        "f",
        {"f": {"film": 0}, "p": {}, "a": {}},
        [
            ("f", "p", False, [({"director": 0, "filmmaker": 10},)], "+"),
            ("p", "a", False, [({"birth country": 0},), ({"birthplace": 0}, {"country": 0})], "+"),
        ],
        {},
    )
    for budget in range(71):
        reference = search(graph, plan, budget, "post", 64)
        for method in ("joint", "no_bound"):
            result = search(graph, plan, budget, method)
            assert result["sources"] == reference["sources"]
            assert result["full"] == reference["full"]
    assert not search(graph, plan, 50, "post", 1)["full"]
    assert search(graph, plan, 50, "joint")["sources"] == [1, 2]
    assert search(graph, plan, 66, "joint")["sources"] == [0, 3]
