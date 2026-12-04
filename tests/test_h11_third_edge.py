import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from factkg_h11_third_edge import lexicon, mentions, query_search, text_search  # noqa: E402
from factkg_h11_third_eval import exact_witness  # noqa: E402


class Encoder:
    def similarity(self, phrase, prop):
        return {"role": 0.8, "place": 0.75, "weak": 0.3}.get(prop, 0.1)


def test_late_third_edge_disambiguates_without_relaxing_the_first_two():
    kg = {
        "A": {"role": ["X"], "place": ["Y"]},
        "B": {"role": ["X"], "place": ["Y"], "weak": ["Z"]},
        "X": {"~role": ["A", "B"]},
        "Y": {"~place": ["A", "B"]},
        "Z": {"~weak": ["B"]},
    }
    stars = [[([v], True, v) for v in "XYZ"]]
    result = query_search(kg, Encoder(), stars)
    assert not result["single"] and not result["uniform35"]
    assert result["complete"] == result["uniform20"]
    spec = {"X": "~role", "Y": "~place", "Z": "~weak"}
    assert exact_witness(result["complete"], spec, ["B"])
    assert not exact_witness(result["complete"], spec, ["A"])


def test_text_control_cannot_count_overlapping_names_as_distinct_mentions():
    q = "Somebody was born in North York and played for Ajax."
    kg = {
        "A": {"role": ["North_York", "York", "Ajax"]},
        **{v: {"~role": ["A"]} for v in ("North_York", "York", "Ajax")},
    }
    grounded = mentions(q, lexicon(kg, [q]))
    assert len(grounded) == 3
    assert not any(text_search(kg, Encoder(), q, grounded).values())
