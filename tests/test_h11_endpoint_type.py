import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from factkg_h11_endpoint_type import accept_weak, variants  # noqa: E402
from factkg_h11_type_probe import people_at  # noqa: E402


def test_endpoint_relaxation_requires_agreement_and_correct_orientation():
    kg = {"Tokyo": {"populationTotal": ["100"]}, "Moon_Disc": {"artist": ["Tokyo"]}}
    assert accept_weak("born on", "October 17th, 1933", '"1933-10-17"', "birthDate", True, kg)
    assert accept_weak("born in", "Tokyo", "Tokyo", "placeOfBirth", True, kg)
    assert accept_weak("with", "57", '"57.0"', "floorCount", True, kg)
    assert not accept_weak("born in", "Tokyo", "Tokyo", "birthDate", True, kg)
    assert not accept_weak("played with", "Tokyo", "Tokyo", "placeOfBirth", True, kg)
    assert not accept_weak("born in", "Moon Disc", "Moon_Disc", "birthPlace", True, kg)
    assert not accept_weak("born in", "Tokyo", "Tokyo", "birthPlace", False, kg)


def test_matched_lower_threshold_control_keeps_the_same_edge_budget():
    class Encoder:
        def encode_many(self, relations):
            pass

        def similarity(self, a, b):
            return 0.45

    kg = {
        '"1933-10-17"': {"~birthDate": ["B"], "~address": ["A"]},
        "Tokyo": {"~birthPlace": ["B", "A"], "populationTotal": ["100"]},
    }
    graph = dict(
        nodes=[
            dict(id="f", label="person"),
            dict(id="d", label="1933-10-17"),
            dict(id="p", label="Tokyo"),
        ],
        edges=[
            dict(source="f", target="d", relation="born on"),
            dict(source="f", target="p", relation="born in"),
        ],
    )
    pool = dict(text="A person born on 1933-10-17 in Tokyo.", graph=graph, candidate_ids={})
    old = [dict(source="Z", relation="a", target="Y"), dict(source="Z", relation="b", target="Y")]
    arms = variants(pool, old, kg, Encoder())
    assert arms["strict"]["match"]["evidence"] == old
    assert {h["centre"] for h in arms["typed"]["supports"]} == {"B"}
    assert {h["centre"] for h in arms["loose"]["supports"]} == {"A"}
    assert all(len(a["match"]["evidence"]) == 2 for a in arms.values())


def test_crossed_pair_exclusion_includes_alias_predicates():
    kg = {'"1933-10-17"': {"~birthDate": ["B"]}, "Tokyo": {"~placeOfBirth": ["B"]}, "Osaka": {}}
    assert people_at(kg, "birth", '"1933-10-17"', "Tokyo") == {"B"}
    assert not people_at(kg, "birth", '"1933-10-17"', "Osaka")
