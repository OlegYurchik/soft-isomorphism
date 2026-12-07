import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from hotpotqa_two_object_pilot import anchor_pair, choose, reserve  # noqa: E402


def test_two_roles_need_same_relation_and_unambiguous_articles():
    titles = ["A (band)", "B"]
    graph = {
        "nodes": [{"id": name, "label": name} for name in ("a", "b", "?")],
        "edges": [
            {"source": n, "target": "?", "relation": "country", "polarity": "positive"}
            for n in ("a", "b")
        ],
    }
    question = "Are A and B from the same country?"
    assert anchor_pair(question, graph, titles, titles) == (
        [("a", "A (band)"), ("b", "B")],
        ["country"],
    )
    assert anchor_pair(question, graph, titles + ["A (film)"], titles) is None
    assert anchor_pair(question, graph, titles, ["B"]) is None
    graph["edges"][1]["relation"] = "year"
    assert anchor_pair(question, graph, titles, titles) is None


def test_joint_choice_keeps_slots_for_distinct_objects():
    ranked = [("A", 3), ("A", 0), ("B", 2)]
    assert choose(ranked, False) == ranked[:2]
    selected = choose(ranked, True)
    assert selected == [("A", 3), ("B", 2)]
    old = [{"title": "A", "sent_id": i} for i in range(5)]
    assert reserve(old, selected) == [("A", 0), ("A", 1), ("A", 2), ("A", 3), ("B", 2)]
    assert reserve(old, [("A", 3), ("A", 0)]) == [("A", i) for i in range(5)]
    assert choose(ranked[:2], True) == ranked[:2]
