import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("numpy")
pytest.importorskip("tokenizers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from text_graph_path import pack  # noqa: E402


def index(costs):
    return SimpleNamespace(costs=costs, context_cost=lambda ids: sum(costs[i] for i in ids))


def test_connected_pair_can_win_but_only_one_edge_bonus_is_paid():
    data = index([85] * 5)
    scores = dict(enumerate([0.95, 0.80, 0.71, 0.70, 0.94]))
    assert pack(data, scores) == [0, 1, 4]
    # The first edge wins jointly. A second edge sharing its source cannot pay another bonus.
    assert pack(data, scores, [(2, 1), (1, 3)]) == [0, 1, 2]


def test_an_over_budget_pair_cannot_displace_a_feasible_singleton():
    data = index([140, 130, 100])
    assert pack(data, {0: 0.8, 1: 0.77, 2: 0.84}, [(0, 1)]) == [0, 2]
