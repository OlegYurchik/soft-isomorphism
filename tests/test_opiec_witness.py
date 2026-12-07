import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from opiec_witness_match import choose, match, two  # noqa: E402


def test_repeated_star_and_shared_evidence_cannot_separate_roles():
    pairs = {("A", "B"), ("A", "C")}
    assert not two(pairs)
    assert choose({"director": pairs}, "witness") is None
    assert choose({"director": pairs}, "overlap_allowed")[0] == "director"
    both = {("A", "B"), ("C", "D")}
    assert choose({"director": both, "writer": both}, "witness") is None
    votes = {"director": both | {("E", "F"), ("G", "H")}, "writer": both}
    assert choose(votes, "witness")[0] == "director"
    assert choose(votes, "shared_allowed") is None


def test_witnesses_recover_an_inverse_directed_fact_and_abstain_on_tied_entities():
    graph = [("A", "wrote", "B"), ("C", "wrote", "D"), ("@s", "wrote", "@t")]
    physical = {
        ("B", "author", "A"),
        ("D", "author", "C"),
        ("Film", "author", "Alex"),
        ("Film", "director", "Alex2"),
    }

    def props(a, b):
        return {p if h == a else "~" + p for h, p, t in physical if {h, t} == {a, b}}

    candidates = {"@s": ["Alex", "Alex2"], "@t": ["Film"]}

    def output():
        return match(graph, graph[-1], candidates, props, "witness")[0]

    assert output()[0] == ("Film", "author", "Alex")
    physical.add(("Film", "author", "Alex2"))
    assert output() is None
    physical.remove(("Film", "author", "Alex2"))
    # 'A' is in the candidate list. Its pair is ineligible as a witness,
    # even when the candidate 'A' is pruned from the set of joint assignments.
    candidates["@s"].append("A")
    assert output() is None


def test_a_document_node_cannot_have_a_different_image_on_each_incident_edge():
    article = [
        ("@s", "carried", "@t"),
        ("@s", "visits", "P"),
        ("A", "carried", "B"),
        ("C", "carried", "D"),
        ("J", "visits", "K"),
        ("L", "visits", "M"),
    ]
    facts = {
        ("A", "X", "B"),
        ("C", "X", "D"),
        ("S1", "X", "T"),
        ("S2", "X", "T"),
        ("J", "Y", "K"),
        ("L", "Y", "M"),
        ("S2", "Y", "P"),
    }

    def props(a, b):
        return {p for x, p, y in facts if (x, y) == (a, b)}

    c = {"@s": ["S1", "S2"], "@t": ["T"]}
    out, n, _ = match(article, article[0], c, props, "witness")
    assert n == 2 and out[0] == ("S2", "X", "T")


def test_coverage_bound_uses_any_possible_winner_before_extra_exclusions():
    from opiec_witness_experiment import natural

    graph = {("t1", "r", "t2"), ("a", "r", "b"), ("c", "r", "d"), ("e", "r", "f"), ("g", "r", "h")}
    # Both directions can win after removing witnesses for their rival. Not seeing
    # a unique winner with all anchors is not an upper bound on emit-able labels.
    facts = {
        ("t1", "t2"): {"X"},
        ("a", "b"): {"X"},
        ("c", "d"): {"X"},
        ("e", "f"): {"Y"},
        ("g", "h"): {"Y"},
    }
    blocked = {tuple(sorted((a, b))) for a, _, b in graph if a != "t1"}
    counts, examples = natural(graph, blocked, lambda a, b: facts[a, b])
    assert counts["edges"] == counts["two_disjoint"] == counts["common_property_bound"] == 1
    assert counts["winner_with_gold_anchors"] == 0
    assert examples == []
