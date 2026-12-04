import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from hotpotqa_role_matching import disjoint_count, parse_pair  # noqa: E402

MENTIONS = [(0, 3, "new", "New"), (0, 8, "new york", "New York"), (12, 17, "paris", "Paris")]


def test_nested_titles_do_not_supply_a_third_object():
    assert disjoint_count(MENTIONS) == 2
    assert disjoint_count([*MENTIONS, (17, 22, "texas", "Texas")]) == 3
    assert not parse_pair("direct", '{"pair":[2,1]}', MENTIONS)
    assert not parse_pair("direct", '{"pair":[true,3]}', MENTIONS)
    assert not parse_pair("direct", '{"pair":[2,2]}', MENTIONS)


def test_role_edges_are_complete_unique_and_order_independent():
    edges = [{"id": 3, "role": "target"}, {"id": 2, "role": "target"}, {"id": 1, "role": "other"}]
    expected = [("new york", "New York"), ("paris", "Paris")]
    assert parse_pair("roles", json.dumps({"edges": edges}), MENTIONS) == expected
    assert parse_pair("direct", '{"pair":[3,2]}', MENTIONS) == expected
    for invalid in [edges[:2], [*edges[:2], edges[1]], [*edges[:2], {"id": 1, "role": "target"}]]:
        assert not parse_pair("roles", json.dumps({"edges": invalid}), MENTIONS)
