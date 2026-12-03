import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from factkg_h7_soft_matching import directed_arcs, indices  # noqa: E402
from hotpotqa_granularity_pilot import (  # noqa: E402
    connected_groups,
    contraction,
    representations,
    retrieve,
)


def fact(source, relation, target, sent_id):
    return dict(source=source, relation=relation, target=target, title="Film", sent_id=sent_id)


def test_edits_preserve_exact_sentence_references_and_identity_contraction():
    rows = [fact("Film", "producer", "Ann", 0), fact("Ann", "born in", "Town", 1)]
    worlds = representations({"nodes": [{"label": "Film"}]}, rows)
    assert set(worlds) == {"original", "split", "reified", "roles"}
    assert contraction(worlds["split"][0]) == rows
    for edited, _ in worlds.values():
        sources = {(r["title"], r["sent_id"]) for r in edited if "title" in r}
        assert sources == {("Film", 0), ("Film", 1)}
    for name in ("reified", "roles"):
        changed = [r for r in worlds[name][0] if r["sent_id"] == 0]
        assert len(changed) == (2 if name == "reified" else 3)
        assert all(r["title"] == "Film" for r in changed)


def test_merge_requires_surface_variants_in_a_shared_paragraph():
    rows = [fact("A.B.", "directed", "Film", 0), fact("AB", "born in", "Town", 1)]
    graph = {"nodes": []}
    merged, edit = representations(graph, rows)["merge"]
    assert edit["pair"] == ["AB", "A.B."]
    assert merged[0]["source"] == merged[1]["source"]
    assert "merge" not in representations(graph, [rows[0], {**rows[1], "title": "Elsewhere"}])


def test_groups_are_connected_and_have_spanning_evidence():
    rows = [fact("A", "r", "B", 0), fact("C", "s", "B", 1), fact("D", "t", "E", 2)]
    outgoing, _, _ = indices(directed_arcs(rows))
    trees = connected_groups(["A"], outgoing)
    assert set(trees) == {("A", "B"), ("A", "B", "C")}
    assert [a["evidence"]["sent_id"] for a in trees["A", "B", "C"]] == [0, 1]


def test_joint_search_can_choose_group_and_emit_only_grounded_facts():
    class RelationEncoder:
        def encode_many(self, texts):
            pass

        def similarity(self, query, path):
            return float(
                any(r in query and r in path for r in ("relation: produced", "relation: lives"))
            )

    graph = {
        "nodes": [
            {"id": "a", "label": "movie"},
            {"id": "b", "label": "?"},
            {"id": "c", "label": "town"},
        ],
        "edges": [
            {"source": "a", "relation": "produced", "target": "b"},
            {"source": "b", "relation": "lives", "target": "c"},
        ],
    }
    rows = [
        fact("movie", "produced", "person", 0),
        {"source": "person", "relation": "same entity as", "target": "person also"},
        fact("person also", "lives", "town", 2),
    ]
    evidence, stats = retrieve(graph, rows, "groups", RelationEncoder())
    assert stats["chosen_groups"] == 1
    assert evidence == [rows[0], rows[2]]
