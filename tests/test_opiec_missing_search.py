import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from opiec_missing_capital import entails  # noqa: E402
from opiec_missing_evaluate import verdict  # noqa: E402
from opiec_missing_search import build_index, complete, location_seed  # noqa: E402


def test_context_selects_the_condition_missing_from_the_seed():
    graph = {"X": {"type": {"Village"}, "isPartOf": {"Y"}, "~country": {"Z"}}}
    index, _ = build_index(graph, {"X"})
    kind = ("X", "type", "Village")
    place = ("X", "isPartOf", "Y")
    assert complete(kind, "X", "Y", "village", index["X"], "residual")[0] == [kind, place]
    assert complete(kind, "X", "Y", "village", index["X"], "type_first")[0] == []
    for mode in ("type_first", "residual"):
        assert complete(place, "X", "Y", "village", index["X"], mode)[0] == [place, kind]
        assert complete(place, "X", "Y", "town", index["X"], mode)[0] == []
    assert verdict({"gold": ["Z", "Y"]}, {"kind": "village"}, [place, kind]) == "unsupported"


def test_read_budget_and_ambiguous_endpoint_pairs():
    graph = {"X": {"type": set("ABCDE"), "settlementType": {'"Village"'}}}
    index, _ = build_index(graph, {"X"})
    evidence, cost = complete(("X", "country", "Y"), "X", "Y", "village", index["X"], "residual")
    assert not evidence and cost["values_read"] == 4 and cost["property_probes"] == 1
    memberships = {
        h: {"country": {"XYZ"}, "isPartOf": set(), "subdivisionName": set(), "location": set()}
        for h in ["ZZa", "ZZb"]
    }
    assert location_seed(("X", "XYZ"), (["ZZa", "ZZb"], ["XYZ"]), memberships)[0] is None


def test_capital_rule_preserves_strength_and_argument_order():
    head_city = ("Sweden", "capital", "Stockholm")
    country = ("Stockholm", "country", "Sweden")
    assert entails(head_city, "Stockholm", "Sweden", "located")
    assert entails(head_city, "Stockholm", "Sweden", "capital")
    assert not entails(country, "Stockholm", "Sweden", "capital")
    assert not entails(head_city, "Sweden", "Stockholm", "located")
