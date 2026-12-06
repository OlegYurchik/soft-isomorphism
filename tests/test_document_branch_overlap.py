import sys
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from document_branch_cost import materialized  # noqa: E402
from document_branch_inputs import choose, shapes  # noqa: E402
from document_branch_score import criterion  # noqa: E402
from document_branch_search import arms, search  # noqa: E402
from document_join_search import Index  # noqa: E402

EDGES = [[1, "center", 0], [2, "p", 0], [0, "q", 3], [4, "r", 1], [1, "s", 5]]
ANCHORS = ["A", "B", "C", "D"]


def fixture():
    facts = set()
    for missing in range(-1, 5):
        nodes = [f"x{missing}", f"y{missing}", *ANCHORS]
        facts.update((nodes[h], p, nodes[t]) for i, (h, p, t) in enumerate(EDGES) if i != missing)
    adj = {}
    for h, p, t in facts:
        adj.setdefault(h, {}).setdefault(p, set()).add(t)
        adj.setdefault(t, {}).setdefault("~" + p, set()).add(h)
    return facts, Index(adj)


def test_two_forks_match_brute_force_for_every_mask_and_orientation():
    facts, index = fixture()
    for reverse in (False, True):
        edges = [
            [1 - h if h < 2 and reverse else h, p, 1 - t if t < 2 and reverse else t]
            for h, p, t in EDGES
        ]
        for name, ids in arms(5).items():
            candidates = set()
            for a, b in permutations(sorted(set(index.graph) - set(ANCHORS)), 2):
                nodes = [a, b, *ANCHORS]
                if all((nodes[h], p, nodes[t]) in facts for h, p, t in (edges[i] for i in ids)):
                    candidates.add((a, b))
            result = search(index, "literal", None, ANCHORS, edges, ids)
            hits = {hit["pair"] for hit in result["hits"]}
            assert hits <= candidates and len(hits) == min(len(candidates), 2)
            assert all(f in facts for hit in result["hits"] for f in hit["facts"])
            assert result["status"] == ("unique" if name == "joint" else "ambiguous")


def test_budget_does_not_promote_a_partial_singleton_and_soft_facts_remain_physical():
    _, index = fixture()
    edges = [e.copy() for e in EDGES]
    edges[0][1] = "central phrase"
    ids = arms(5)["left"]

    def score(a, b):
        return 800_000 if a == b or (a, b) == ("central phrase", "center") else 0

    full = search(index, "soft", score, ANCHORS, edges, ids)
    assert full["status"] == "ambiguous" and full["hits"][0]["facts"][0][1] == "center"
    for cap in range(sum(full["cost"].values())):
        partial = search(index, "soft", score, ANCHORS, edges, ids, limit=cap)
        assert partial["status"] == "limit"
        assert sum(partial["cost"].values()) == cap
    assert any(
        len(search(index, "soft", score, ANCHORS, edges, ids, limit=cap)["hits"]) == 1
        for cap in range(sum(full["cost"].values()))
    )


def test_five_facts_require_four_distinct_outer_anchors():
    assert sum(size == 5 for size, _, _ in shapes(EDGES, True)) == 1
    same = [*EDGES[:-1], [1, "s", 3]]
    assert all(size == 3 for size, _, _ in shapes(same, True))


def test_four_edge_mask_puts_two_spokes_on_left_even_when_source_center_is_reversed():
    edges = [[0, "rel", 1], [1, "p", 2], [1, "q", 3], [0, "r", 4]]
    doc = dict(
        edges=edges,
        nodes=["A", "B", "C", "D", "E"],
        article="id",
        split="test",
        graph_hash="hash",
        source_id="source",
    )
    (row,) = choose(doc, False, ((2, 1), (1, 2)))
    assert row["gold"] == ["B", "A"]
    assert row["edges"] == [[1, "rel", 0], [0, "p", 2], [0, "q", 3], [1, "r", 4]]
    assert arms(4)["right"] == [0, 3]
    assert choose(doc, False, ((2, 1), (1, 2)), {("A", "B")}) == []


def test_censored_witness_can_rule_out_joint_uniqueness_but_never_confirm_it():
    gold = ["A", "B"]
    variants = dict(joint=dict(status="limit", hits=[]), left=dict(status="ambiguous", hits=[]))
    assert criterion(variants, gold, True, ["left"]) == (False, True)
    variants["joint"]["hits"] = [dict(pair=["C", "D"])]
    assert criterion(variants, gold, True, ["left"]) == (False, False)
    variants["joint"] = dict(status="unique", hits=[dict(pair=gold)])
    variants["left"] = dict(status="limit", hits=[])
    assert criterion(variants, gold, True, ["left"]) == (False, True)


def test_materialized_four_edges_preserve_direction_and_physical_witnesses():
    facts, index = fixture()
    edges = EDGES[:4]
    ids = [0, 1, 2, 3]
    for rev in (False, True):
        pattern = [
            [1 - h if h < 2 and rev else h, p, 1 - t if t < 2 and rev else t] for h, p, t in edges
        ]
        result = search(
            index, "literal", None, ANCHORS[:3], pattern, ids, enumerate_pairs=materialized
        )
        assert result["status"] == "ambiguous"
        for hit in result["hits"]:
            nodes = [*hit["pair"], *ANCHORS[:3]]
            assert hit["facts"] == [(nodes[h], p, nodes[t]) for h, p, t in pattern]
            assert all(fact in facts for fact in hit["facts"])
        assert (
            search(
                index,
                "literal",
                None,
                ANCHORS[:3],
                pattern,
                ids,
                limit=1,
                enumerate_pairs=materialized,
            )["status"]
            == "limit"
        )
