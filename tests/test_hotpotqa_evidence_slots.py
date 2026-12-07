import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from hotpotqa_evidence_slots import literal_pair, opening_and_semantic  # noqa: E402


def test_literal_pair_uses_two_unambiguous_non_overlapping_names():
    question = "Which is newer, Black or Blue?"
    assert literal_pair(question, ["Black (band)", "Blue"]) == [
        ("black", "Black (band)"),
        ("blue", "Blue"),
    ]
    assert literal_pair(question, ["Black (band)", "Black (song)", "Blue"]) == []
    assert literal_pair("Is New York City larger?", ["New York", "New York City"]) == []


def test_opening_and_semantic_preserves_budget_when_first_sentence_is_already_best():
    previous = [{"title": "C", "sent_id": i} for i in range(5)]
    ranked = [("B", 2), ("A", 0), ("B", 0), ("A", 3), ("B", 1)]
    assert opening_and_semantic(ranked, previous) == [
        ("C", 0),
        ("B", 2),
        ("A", 0),
        ("B", 0),
        ("A", 3),
    ]
    assert opening_and_semantic([("A", 0)], previous) == [
        ("C", 0),
        ("C", 1),
        ("C", 2),
        ("C", 3),
        ("A", 0),
    ]
