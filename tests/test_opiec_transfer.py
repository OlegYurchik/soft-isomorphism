import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from opiec_transfer_rules import compile_rules, lookup, schema_edges  # noqa: E402
from opiec_transfer_run import between_pairs, induce, select  # noqa: E402


def test_signed_implication_never_turns_a_shared_parent_into_entailment():
    edges = schema_edges(
        [
            ("dbo:bandMember", "rdfs:subPropertyOf", "dul:hasMember"),
            ("dul:hasMember", "owl:inverseOf", "dul:isMemberOf"),
            ("dbo:bandMember", "rdfs:subPropertyOf", "dbo:associated"),
            ("dbo:guest", "rdfs:subPropertyOf", "dbo:associated"),
        ]
    )
    member = lookup("dul:isMemberOf", edges, "directed")
    assert len(member["~bandMember"]) == 2
    assert "bandMember" not in member and "guest" not in member
    assert "~bandMember" not in lookup("dul:isMemberOf", edges, "directed", limit=1)
    assert "~bandMember" not in lookup("dul:isMemberOf", edges, "equivalent")
    modes = compile_rules({"member": ("membership", "dbo:bandMember", [])}, edges)["member"]
    assert "associated" in modes["symmetric"] and "associated" not in modes["directed"]
    assert "guest" not in modes["symmetric"]


def test_inverse_search_preserves_the_physical_fact_and_direct_match_priority():
    graph = {"band": {"lineup": ["person"], "member": ["person"]}, "person": {"~member": ["band"]}}
    index, counts = between_pairs(graph, {("person", "band")})
    assert counts["outgoing_entries"] == 2
    proof = select(
        index["person", "band"], {"~member": (), "~lineup": (("x", "sub", "y"),)}, {"~member": ()}
    )
    assert proof["fact"] == ("band", "member", "person")
    assert not select(index["person", "band"], {"member": ()}, {"member": ()})


def test_empirical_rules_require_distinct_articles_pairs_and_specificity():
    pairs = [("a", str(i)) for i in range(5)]
    index = {pair: [("p", (*pair, "physical"))] for pair in pairs}
    data = [{"gold": pair, "article": i, "goal": "part"} for i, pair in enumerate(pairs[:3])]

    def learned(rows):
        arms = {name: {"direct": {}} for name in ("part", "other")}
        return induce(rows, index, arms)

    assert len(learned(data)) == 1
    assert not learned([dict(r, article=1) for r in data])
    assert not learned([dict(r, gold=pairs[0]) for r in data])
    assert not learned(data + [{"gold": pairs[3], "article": 4, "goal": "other"}])


def test_membership_filters_separate_schema_direction_from_lexical_direction():
    from opiec_transfer_membership import membership_rules

    rules = {
        "direct": {"memberOf": ()},
        "directed": {"~formerBandMember": (), "associatedBand": (), "memberWithin": ()},
    }
    props = {
        "~formerBandMember",
        "bandMember",
        "associatedBand",
        "memberWithin",
        "~guestMember",
        "memberOfStaff",
        "~membership",
    }
    membership_rules(rules, props)
    assert set(rules["anchored"]) == {"memberOf", "~formerBandMember", "memberWithin"}
    assert set(rules["lexical"]) == {
        "memberOf",
        "memberOfStaff",
        "~formerBandMember",
        "~guestMember",
    }
