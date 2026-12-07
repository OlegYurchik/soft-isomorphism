import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from factkg_h9_edge_path import soft_search  # noqa: E402
from factkg_h11_cost_gate import accept, calibrate  # noqa: E402
from factkg_h11_literal_anchors import literal_anchors  # noqa: E402


def test_cost_calibration_uses_only_correct_fallbacks_and_includes_ties():
    def row(b1, fallback, gold, cost):
        return dict(b1=b1, fallback=fallback, gold=gold, cost=cost)

    sample = [
        row("TRUE", "UNKNOWN", "TRUE", 0.9),
        row("UNKNOWN", "FALSE", "FALSE", 0.3),
        row("UNKNOWN", "FALSE", "TRUE", 0.8),
        row("UNKNOWN", "UNKNOWN", "TRUE", None),
    ]
    threshold, majority = calibrate(sample)
    assert threshold == 0.3 and majority == "TRUE"
    assert accept(None, threshold) and accept(0.3, threshold) and not accept(0.8, threshold)


def test_pin_requires_unique_literal_candidate_and_keeps_it_during_search():
    graph = {"nodes": [{"id": "a", "label": "New York"}, {"id": "b", "label": "City"}], "edges": []}
    domain = {"a": ["New_York", "York"], "b": ["CITY", '"City"']}
    row = dict(text="The city is New York.", graph=graph, candidate_ids=domain)
    pins = literal_anchors(row)
    assert pins == {"a": "New_York"}
    matches = soft_search(graph, domain, {}, lambda a, b: 0.0, fixed_images=pins)
    assert matches and all(m["mapping"]["a"] == "New_York" for m in matches)
