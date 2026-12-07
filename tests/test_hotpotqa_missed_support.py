import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from hotpotqa_missed_support import fourth_title, missed_stage, title_links  # noqa: E402


def test_miss_is_classified_at_first_unavailable_stage():
    fid = ("Article", 2)
    selected = {"Article": {"valid": True}}
    present = {fid: ["some relation"]}
    assert missed_stage(fid, False, {}, {}, set(), set(), set()) == "invalid_query"
    assert missed_stage(fid, True, {}, {}, set(), set(), set()) == "unselected_title"
    assert missed_stage(fid, True, selected, {}, set(), set(), set()) == "no_triple"
    assert (
        missed_stage(fid, True, selected, present, set(), set(), set()) == "outside_candidate_paths"
    )
    assert missed_stage(fid, True, selected, present, {fid}, {fid}, set()) == "alternative_mapping"
    assert missed_stage(fid, True, selected, present, {fid}, {fid}, {fid}) == "evidence_budget"


def test_soft_bridge_requires_a_unique_title_and_excludes_exact_names():
    labels = {"Wimbledon", "311", "ER (TV series)"}
    titles = ["Wimbledon (film)", "Wimbledon (novel)", "311 (band)", "ER (TV series)"]
    assert title_links(titles, [], labels) == {"311 (band)": ["311"]}


def test_fourth_title_cannot_use_an_edge_from_the_document_it_would_replace():
    titles = ["A", "B", "C", "D"]
    paragraphs = {t: ["text"] for t in [*titles, "Wimbledon (film)"]}
    ranks = {(t, 0): i for i, t in enumerate(paragraphs, 1)}
    edge = {"source": "Actor", "target": "Wimbledon", "title": "D"}
    assert fourth_title(paragraphs, titles, set(), [edge], ranks) == titles
    expected = ["A", "B", "C", "Wimbledon (film)"]
    assert fourth_title(paragraphs, titles, set(), [{**edge, "title": "B"}], ranks) == expected
