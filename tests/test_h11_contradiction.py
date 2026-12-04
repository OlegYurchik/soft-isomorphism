import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from factkg_h11_contradiction import checked_reply, messages, panel, right_tail  # noqa: E402


def triple(source, relation, target):
    return dict(source=source, relation=relation, target=target)


def test_refutation_requires_one_identity_and_the_claimed_neighbour():
    claim = "Harbour Light is a film directed by Jill Reed and released in 1980."
    facts = [
        triple("Harbour_Light_(film)", "releaseDate", '"1972"'),
        triple("Harbour_Light_(film)", "director", "Jill_Reed"),
        triple("Harbour_Light_(ship)", "builder", "Jill_Reed"),
    ]
    reply = dict(
        decision="REFUTE",
        conflict=1,
        side="source",
        reason="incompatible_value",
        property_quote="released",
        identity="named",
        name_quote="Harbour Light",
        link=2,
        other_quote="Jill Reed",
        type_status="supported",
        type_quote="film",
        type_fact=2,
    )
    assert checked_reply("grounded", reply, claim, facts)[0]
    for patch in [
        dict(link=3),
        dict(type_fact=3),
        dict(other_quote="1980"),
        dict(conflict=0),
        dict(type_fact=True),
        dict(property_quote="age"),
        dict(link=1),
    ]:
        assert not checked_reply("grounded", dict(reply, **patch), claim, facts)[0]


def test_another_instance_cannot_refute_existence_but_a_matching_identifier_can():
    claim = "A book with ISBN 1234 has 300 pages."
    facts = [triple("Some_Book", "numberOfPages", '"210"'), triple("Some_Book", "isbn", '"1234"')]
    reply = dict(
        decision="REFUTE",
        conflict=1,
        side="source",
        reason="incompatible_value",
        property_quote="pages",
        identity="key",
        link=2,
        other_quote="1234",
        type_status="supported",
        type_quote="book",
        type_fact=2,
    )
    assert checked_reply("grounded", reply, claim, facts)[0]
    assert not checked_reply(
        "grounded", reply, claim, [facts[0], triple("Some_Book", "isbn", '"9876"')]
    )[0]


def test_single_fact_exception_requires_explicit_negation_and_two_named_ends():
    claim = "Terry did not coach Sol."
    facts = [triple("Terry", "coach", "Sol")]
    reply = dict(
        decision="REFUTE",
        conflict=1,
        side="source",
        reason="explicit_negation",
        property_quote="coach",
        identity="named",
        name_quote="Terry",
        link=1,
        other_quote="Sol",
        type_status="unspecified",
    )
    assert checked_reply("grounded", reply, claim, facts)[0]
    assert not checked_reply("grounded", reply, claim.replace("not", ""), facts)[0]
    assert checked_reply("grounded", None, claim, facts) == (True, "format_error_keep_baseline")


def test_panel_is_bounded_connected_deterministic_and_blind_to_gold():
    ev = [triple("A", "role", "B")]
    candidates = [
        triple("Z", "type", "Actor"),
        triple("A", "type", "Athlete"),
        ev[0],
        triple("A", "playsFor", "East_Team"),
        *[triple("A", "other", str(i)) for i in range(6)],
    ]
    facts = panel("A from East Team", ev, candidates)
    assert facts[:3] == [ev[0], candidates[1], candidates[3]]
    assert len(facts) == 5 and candidates[0] not in facts
    assert facts == panel("A from East Team", ev, list(reversed(candidates)))
    row = dict(claim="A from East Team", facts=facts)
    assert (
        messages("plain", dict(row, gold="TRUE"))[1]
        == messages("grounded", dict(row, gold="FALSE"))[1]
    )
    assert right_tail(6, 2, 2, 2) == 1 / 15
    assert right_tail(0, 0, 0, 0) == 1


def test_rival_needs_a_unique_typed_alternative_and_matching_directed_relation():
    from factkg_h11_rival import analyse

    claim = "The song Harbour Light was written by Jill Reed."
    alternate = triple("Harbour_Light_(song)", "writer", "Jill_Reed")
    old = triple("Harbour_Light_(ship)", "builder", "Harbour_Yard")
    match = dict(mapping={"s": "Harbour_Light_(ship)", "w": "Jill_Reed"}, evidence=[old])
    graph = dict(
        nodes=[dict(id="s", label="harbour light"), dict(id="w", label="jill reed")],
        edges=[dict(source="s", target="w", relation="written by")],
    )
    pool = dict(text=claim, graph=graph, pool_triples=[alternate, old])
    assert analyse(pool, match, lambda *_: 0.6)["witnesses"]
    low = analyse(pool, match, lambda *_: 0.59)
    assert low["named_neighbour"] and not low["witnesses"]
    backwards = dict(
        pool, pool_triples=[old, triple("Jill_Reed", "writer", "Harbour_Light_(song)")]
    )
    assert not analyse(backwards, match, lambda *_: 1)["witnesses"]
    ambiguous = dict(
        pool,
        pool_triples=[
            *pool["pool_triples"],
            triple("Harbour_Light_(other_song)", "writer", "Jill_Reed"),
        ],
    )
    assert not analyse(ambiguous, match, lambda *_: 1)["witnesses"]
