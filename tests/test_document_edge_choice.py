import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from document_edge_choice import base_pool, refine, run, select  # noqa: E402
from document_edge_conjunction import intersect  # noqa: E402
from document_edge_inputs import fragment  # noqa: E402
from document_join_search import Index, Query  # noqa: E402


def snapshot(facts):
    graph = {}
    for h, p, t in facts:
        graph.setdefault(h, {}).setdefault(p, set()).add(t)
        graph.setdefault(t, {}).setdefault("~" + p, set()).add(h)
    return Index(graph)


def query(index, cap=1000):
    return Query(index, "literal", None, cap)


def test_selectivity_uses_candidate_multiplicities_without_probing_any_candidate():
    pool = [("a", "x"), ("a", "y"), ("a", "z"), ("b", "w")]
    index = snapshot([("L", "p", "a"), ("R", "q", "x"), ("R", "q", "other")])
    anchors, edges = ["L", "R"], [[2, "p", 0], [3, "q", 1]]
    plan = query(index)
    assert select(plan, anchors, edges, [0, 1], pool, "rare") == 0
    assert select(plan, anchors, edges, [0, 1], pool, "bound") == 1
    assert set(plan.cost) == {"header"}
    assert refine(query(index), anchors, edges, [0, 1], pool, "bound") == (1, [("a", "x")])
    assert refine(query(index, cap=1), anchors, edges, [0, 1], pool, "bound")[1] is None


def test_unfinished_enumeration_is_never_used_as_a_singleton():
    index = snapshot([("L", "p", "a"), ("a", "c", "b"), ("b", "q", "R")])
    assert base_pool(query(index, cap=1), ["L", "R"], [[2, "p", 0], [0, "c", 1], [1, "q", 3]]) == (
        [],
        "read_limit",
    )


def test_ordered_fragment_and_predictions_are_independent_of_gold():
    edges = [[2, "p", 0], [1, "q", 3], [0, "c", 1], [2, "r", 0], [3, "s", 1]]
    assert fragment(edges) == ([0, 1, 2], [3, 4])
    assert fragment(edges[:-1]) is None
    facts = [
        ("L", "p", "a"),
        ("L", "p", "b"),
        ("a", "c", "x"),
        ("b", "c", "y"),
        ("x", "q", "R"),
        ("y", "q", "R"),
        ("L", "r", "a"),
        ("R", "s", "y"),
    ]
    index = snapshot(facts)
    args = dict(
        anchors=["L", "R"],
        edges=edges,
        seed=[0, 1, 2],
        clues=[3, 4],
        article="example",
        split="test",
        new=True,
    )
    records = [run(index, None, dict(gold=g, **args), "literal") for g in (["a", "x"], ["b", "y"])]
    for method in records[0]["methods"]:
        a, b = [rec["methods"][method] for rec in records]
        assert (a["pair"], a["chosen"], a["cost"]) == (b["pair"], b["chosen"], b["cost"])
    first = records[0]["methods"]["first"]
    assert first["decision"] == "correct" and first["whole_document"] is False
    assert records[1]["methods"]["first"]["decision"] == "wrong"


def test_two_nonunique_clues_can_isolate_a_pair_and_a_later_clue_can_remove_it():
    pool = [("a", "x"), ("a", "y"), ("b", "x")]
    index = snapshot([("L", "p", "a"), ("R", "q", "x"), ("R", "other", "y")])
    anchors = ["L", "R"]
    edges = [[2, "p", 0], [3, "q", 1], [3, "other", 1]]
    assert intersect(query(index), anchors, edges, [1], pool)[1] == [2]
    assert intersect(query(index), anchors, edges, [0, 1], pool) == ([("a", "x")], [2, 1])
    assert intersect(query(index), anchors, edges, [0, 1, 2], pool) == ([], [2, 1, 0])
    assert intersect(query(index, cap=1), anchors, edges, [0, 1], pool)[0] is None
