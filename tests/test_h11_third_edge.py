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


def test_equivalent_surface_forms_keep_decimal_and_date_meanings():
    from factkg_h11_third_names import canonical

    assert canonical("3,990") == canonical('"3990.0"')
    assert canonical("3.990") != canonical("3,990")
    assert canonical("25th of August 1987") == canonical('"1987-08-25"')
    assert canonical("U.S._Città_di_Palermo") == canonical("US Citta di Palermo")
    assert canonical("F.C") == canonical("FC")


def test_local_context_excludes_the_anchor_and_stops_at_sentence_boundaries():
    from factkg_h11_third_local import context_for

    assert (
        context_for("Born in Moscow. Played for Torpedo Moscow.", "Torpedo_Moscow") == "played for"
    )
    assert context_for("Another claim.", "Uppsala") == "Another claim."
