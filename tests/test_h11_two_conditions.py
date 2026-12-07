import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from factkg_h11_two_conditions import candidates, routes, split_text  # noqa: E402


def test_two_hop_traversal_preserves_physical_direction_and_inverts_the_return_path():
    kg = {"Book": {"publisher": ["Press"]}, "Country": {"~location": ["Press"]}}
    assert list(candidates(kg, ("Book", "Country"))) == [
        (
            (("Book", "publisher", "Press"), ("Press", "location", "Country")),
            ("publisher", "location"),
        )
    ]
    evidence = {"Book": [["publisher", "location"]], "Country": [["~location", "~publisher"]]}
    assert routes({"Evidence": evidence}, ("Book", "Country")) == [("publisher", "location")]
    evidence["Country"] = [["location", "publisher"]]
    assert not routes({"Evidence": evidence}, ("Book", "Country"))


def test_clause_assignment_tracks_anchor_order_even_if_the_graph_ids_are_sorted_differently():
    claim = "It was published by Harcourt and preceded Wizards at War."
    parts = ("It was published by Harcourt", "and preceded Wizards at War.")
    assert split_text(claim, ("Harcourt_(publisher)", "Wizards_at_War")) == (parts, (0, 1))
    assert split_text(claim, ("Wizards_at_War", "Harcourt_(publisher)")) == (parts, (1, 0))
