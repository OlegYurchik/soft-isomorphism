import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from document_join_search import ARMS, Index, Query, search  # noqa: E402


def snapshot(facts):
    graph = {}
    for h, p, t in facts:
        graph.setdefault(h, {}).setdefault(p, set()).add(t)
        graph.setdefault(t, {}).setdefault("~" + p, set()).add(h)
    return Index(graph)


def score(a, b):
    return 1000000 if a == b else 0


def test_selective_start_recovers_pair_across_a_large_posting_at_same_budget():
    index = snapshot(
        [("L", "p", str(i)) for i in range(500)] + [("R", "q", "right"), ("499", "r", "right")]
    )
    edges = [[2, "p", 0], [0, "r", 1], [3, "q", 1]]
    runs = {arm: search(index, ["L", "R"], edges, score, "literal", arm, 128) for arm in ARMS}
    assert runs["rare"][0]["pair"] == ("499", "right") and not runs["rare"][0]["stopped"]
    assert all(
        runs[a][0]["pair"] is None for a in ("first", "materialized", "legacy_pool", "pool32")
    )
    assert all(sum(out["cost"].values()) <= 128 for out, _ in runs.values())


def test_complete_enumerations_agree_and_never_promote_tied_pairs():
    index = snapshot(
        [
            ("L", "p", "A"),
            ("L", "p", "B"),
            ("A", "r", "C"),
            ("B", "r", "D"),
            ("C", "q", "R"),
            ("D", "q", "R"),
        ]
    )
    edges = [[2, "p", 0], [0, "r", 1], [1, "q", 3]]
    for arm in ARMS:
        run, pairs = search(index, ["L", "R"], edges, score, "soft", arm, 1000)
        assert pairs == {("A", "C"), ("B", "D")}
        assert run["pair"] is None and not run["stopped"] and run["full_candidates"] == 2
        run, pairs = search(
            index, ["L", "R"], edges + [[2, "missing", 3]], score, "soft", arm, 1000
        )
        assert len(pairs) == 2 and run["full_candidates"] == 0


def test_reverse_property_yields_only_original_facts_and_probe_cache_is_local():
    index = snapshot([("x", "p", "L"), ("y", "r", "x"), ("R", "q", "y")])
    q = Query(index, "literal", score, 40)
    assert q.match("L", True, "p", "x")[1] == ("x", "p", "L")
    left = q.remaining
    assert q.match("L", True, "p", "x") and q.remaining == left
    assert q.match("L", False, "p", "x") is None
    run, _ = search(
        index, ["L", "R"], [[0, "p", 2], [1, "r", 0], [3, "q", 1]], score, "literal", "rare", 128
    )
    assert run["evidence"] == [("x", "p", "L"), ("y", "r", "x"), ("R", "q", "y")]


def test_ambiguity_audit_separates_unique_matches_from_indistinguishable_bindings():
    from document_join_ambiguity import anchor_postings, count_alternatives

    # Only physical outgoing facts are present, including an anchor-only constraint.
    graph = {
        "L": {"p": ["a", "b"], "other": ["R"]},
        "a": {"r": ["c"]},
        "b": {"r": ["d"]},
        "c": {"q": ["R"]},
        "d": {"q": ["R"]},
    }
    edges = [(2, "p", 0), (0, "r", 1), (1, "q", 3), (2, "other", 3)]
    anchors = ["L", "R"]
    incoming = anchor_postings(graph, [(anchors, edges)])
    assert count_alternatives(graph, incoming, anchors, edges, ["a", "c"]) == (
        1,
        False,
        ("b", "d"),
        4,
    )
    assert count_alternatives(graph, incoming, anchors, edges, ["a", "c"], cap=1) == (
        1,
        True,
        ("b", "d"),
        4,
    )
    graph["b"].clear()
    assert count_alternatives(graph, incoming, anchors, edges, ["a", "c"]) == (0, False, None, 4)
