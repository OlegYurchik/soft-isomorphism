import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from document_paraphrase_bound import audit, obstruction  # noqa: E402
from document_paraphrase_inputs import OUT, archive  # noqa: E402
from document_paraphrase_match import choose, directed_candidates  # noqa: E402
from document_paraphrase_pools import project, tables, topology  # noqa: E402
from document_paraphrase_score import assess  # noqa: E402


def test_regret_can_change_the_winner_and_keeps_real_ties():
    # The middle row minimizes the worst excess above position-specific lower bounds.
    rows = [
        dict(pair=[i, "y"], distances=d)
        for i, d in enumerate(
            ([0.75, 0.0, 0.0, 0.0], [0.61, 0.10, 0.10, 0.10], [0.60, 0.40, 0.10, 0.10])
        )
    ]
    assert choose(rows, "sum")["hits"] == rows[:1]
    assert choose(rows, "regret")["hits"] == rows[1:2]
    tied = [rows[0], dict(pair=[3, "z"], distances=rows[0]["distances"])]
    assert choose(tied, "regret")["status"] == choose(tied, "sum")["status"] == "tie"


def test_undirected_generator_and_directed_matcher_keep_actual_fact_orientation():
    edges = [[1, "middle", 0], [2, "one", 0], [0, "two", 3], [4, "three", 1]]
    anchors = ["L", "M", "R"]
    facts = [
        ("y", "middle", "x"),
        ("L", "one", "x"),
        ("x", "two", "M"),
        ("R", "three", "y"),
        ("x", "middle", "z"),
        ("R", "three", "z"),
    ]
    graph = {}
    for s, p, t in facts:
        graph.setdefault(s, {}).setdefault(p, []).append(t)
        graph.setdefault(t, {}).setdefault("~" + p, []).append(s)
    cost = Counter()
    neighbors = tables(graph, cost)
    pairs = topology(anchors, edges, neighbors, cost)
    assert set(pairs) == {("x", "y"), ("x", "z")}
    assert pairs == topology(anchors, edges, neighbors, cost, cap=64)
    assert topology(anchors, edges, neighbors, cost, cap=1) == pairs[:1]
    collected = project(pairs, anchors, edges, neighbors)
    assert set(collected) == set(facts)
    rows, _ = directed_candidates(anchors, edges, collected, lambda a, b: float(a != b))
    assert len(rows) == 1 and rows[0]["pair"] == ["x", "y"]
    query = dict(group="test", gold=["x", "y"], edges=edges, anchors=anchors)
    assert assess(rows[0], query) == "full"
    bad = dict(rows[0], facts=[["x", "middle", "y"], *rows[0]["facts"][1:]])
    assert assess(bad, query) == "gold_other_evidence"


def test_obstruction_requires_all_coordinates_and_prefers_a_strict_witness():
    gold = [1, 2, 1, 1]
    tradeoff = dict(distances=[3, 0, 0, 0])
    equal = dict(distances=gold.copy())
    better = dict(distances=[1, 1, 1, 1])
    assert obstruction(gold, [tradeoff]) == ("open", None)
    assert obstruction(gold, [tradeoff, equal]) == ("equal", equal)
    assert obstruction(gold, [tradeoff, equal, better]) == ("dominated", better)


def test_alternative_property_can_dominate_on_the_correct_entities():
    edges = [[0, "relation", 1], [0, "first", 2], [0, "second", 3], [1, "third", 4]]
    query = dict(
        id="toy",
        group="test",
        edges=edges,
        phrases=["near", "first", "second", "third"],
        gold=["x", "y"],
        anchors=["a", "b", "c"],
    )
    nodes = query["gold"] + query["anchors"]
    facts = [[nodes[h], p, nodes[t]] for h, p, t in edges]

    def distance(phrase, prop):
        return float(phrase != prop)

    unique = audit(query, facts, distance)
    assert unique["status"] == "open" and unique["objective_exact"]
    result = audit(query, [*facts, ["x", "near", "y"]], distance)
    assert result["status"] == "dominated" and not result["objective_exact"]
    assert result["alternative"]["facts"][0] == ["x", "near", "y"]
    assert result["pair_only"]["status"] == "open" and result["pair_only"]["recovered"]


def test_frozen_evaluation_groups_have_disjoint_hidden_entities():
    queries = archive(OUT / "queries.jsonl.gz")
    seven = {n for q in queries if q["group"] == "seven" for n in q["gold"]}
    new = [q for q in queries if q["group"] in ("test", "validation")]
    assert Counter(q["group"] for q in new if not q.get("exclude")) == {
        "test": 15,
        "validation": 19,
    }
    names = [name for q in new for name in q["gold"]]
    assert len(set(names)) == len(names)
    assert seven.isdisjoint(names)
