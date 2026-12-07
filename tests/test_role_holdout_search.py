import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from factkg_role_holdout_search import path_options, probes, substitute  # noqa: E402


def test_role_confusion_and_weakest_edge_select_different_branches():
    class Encoder:
        def encode_many(self, texts):
            pass

        def similarity(self, role, prop):
            scores = {
                ("r1", "p1"): 0.8,
                ("r1", "p2"): 0.85,
                ("r2", "p2"): 0.85,
                ("r2", "p1"): 0.7,
                ("r3", "p3"): 0.2,
            }
            return scores.get((role, prop), 0)

    spokes = [
        ("a", "A", "r1", ("c", "p1", "a")),
        ("b", "B", "r2", ("c", "p2", "b")),
        ("d", "D", "r3", ("d", "p3", "c")),
    ]
    _, choices = probes((-3, 0, "c", "centre", spokes), Encoder(), "fixed")
    assert choices["role"] == [0]
    assert choices["weak"] == [2]


def test_budget_counts_rejected_edges_and_returned_facts_retain_direction():
    old = ("c", "city", "a")
    other = ("c", "faculty", "250")
    first = ("c", "state", "k")
    second = ("a", "part_of", "k")
    adj = {"c": [old, other, first], "a": [old, second]}
    reserved = {"c", "a", "250"}
    assert path_options("c", "a", reserved, 4, adj) == ([], 4)
    options, reads = path_options("c", "a", reserved, 6, adj)
    assert reads == 5
    ((_, left, right),) = options
    assert (left, right) == (first, second)
    roles = [("a", "A", "located", old), ("250", "staff", "has", other)]
    assert substitute([old, other], roles, old, left, right) == [other, first, second]
