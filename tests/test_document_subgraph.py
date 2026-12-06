import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from document_subgraph_inputs import assemble, masked_role  # noqa: E402
from document_subgraph_search import search  # noqa: E402


def test_surface_graph_has_shared_vertices_provenance_and_anonymous_edges():
    rows = [
        ("Wiki_1_0_1", ["A", "knows", "X", "one", "Topic X"], "first sentence"),
        ("Wiki_1_1_1", ["X", "connects Topic X to", "Y", "topic X", "Topic Y"], "second sentence"),
        ("Wiki_1_2_1", ["Y", "leads", "B", "Topic Y", "four"], "third sentence"),
    ]
    doc, status = assemble(1, rows)
    assert status == "eligible" and doc["gold"] == ["X", "Y"]
    assert doc["anchors"] == ["B", "A"]
    assert len(doc["source"]) == len(doc["edges"]) == 3
    assert [0, "connects entity to", 1] in doc["edges"]
    assert (
        masked_role("exercises in New York City", ["york", "new york city"])
        == "exercises in entity"
    )
    repeated = [*rows, ("Wiki_1_3_1", ["Z", "knows", "X", "one", "Topic X"], "different person")]
    assert assemble(1, repeated)[1] == "ambiguous_surface"


def test_joint_match_uses_a_physical_fact_between_hidden_vertices():
    kg = {
        "L": {"p": {"A", "B"}},
        "R": {"~q": {"C", "D"}},
        "C": {"q": {"R"}},
        "D": {"q": {"R"}},
        "A": {"r": {"C"}},
        "B": {"s": {"D"}},
    }
    edges = [[2, "p", 0], [0, "r", 1], [1, "q", 3]]

    def equal(x, y):
        return 1_000_000 if x == y else 0

    runs, pools, _ = search(kg, ["L", "R"], edges, equal, include_exact=True)
    assert set(pools[0]) == {"A", "B"} and set(pools[1]) == {"C", "D"}
    assert runs["single"]["pair"] is None and runs["branches"]["pair"] is None
    assert runs["topology"]["pair"] is None
    assert runs["joint"]["pair"] == runs["literal"]["pair"] == ("A", "C")
    assert set(runs["joint"]["evidence"].values()) == {
        ("L", "p", "A"),
        ("A", "r", "C"),
        ("C", "q", "R"),
    }
    assert (
        search(kg, ["L", "R"], [[2, "p", 0], [1, "r", 0], [1, "q", 3]], equal)[0]["joint"]["pair"]
        is None
    )


def test_known_anchors_are_not_reused_as_hidden_entities():
    graph = {"L": {"p": {"R", "A"}}, "R": {"~q": {"L", "A"}}}
    runs, _, _ = search(
        graph, ["L", "R"], [[2, "p", 0], [0, "edge", 1], [1, "q", 3]], lambda x, y: 1_000_000
    )
    assert all(r["pair"] is None for r in runs.values())
