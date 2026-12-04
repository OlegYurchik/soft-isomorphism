import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from factkg_h11_role_evidence import ARMS, base_facts, extend  # noqa: E402


class Encoder:
    def encode_many(self, texts):
        pass

    def similarity(self, text, fact):
        return float("label" in fact)


def test_fourth_fact_comes_from_found_subject_and_preserves_original_evidence():
    kg = {"P": {"label": ["Parliament"], "office": ["Member"], "~office": ["Other"]}}
    base = [("P", "birthPlace", "A"), ("P", "team", "B"), ("P", "year", "C")]
    arms = extend(kg, Encoder(), "A person in Parliament", "member of parliament", "P", base)
    assert arms["base"] == base
    assert arms["role_properties"] == [*base, ("P", "office", "Member")]
    assert arms["role"] == arms["claim"] == [*base, ("P", "label", "Parliament")]
    assert all(arms[a][:3] == base for a in ARMS)


def test_existing_role_edge_is_not_repeated_and_no_centre_remains_an_abstention():
    kg = {"P": {"office": ["Member"], "label": ["Parliament"]}}
    base = [("P", "office", "Member")]
    arms = extend(kg, Encoder(), "Claim", "president", "P", base)
    assert arms["role_properties"] == arms["role"] == [*base, ("P", "label", "Parliament")]
    assert base_facts({}, Encoder(), "claim", ["A", "B", "C"]) == (None, [])
    assert all(
        not facts for facts in extend({}, Encoder(), "claim", "president", None, []).values()
    )
