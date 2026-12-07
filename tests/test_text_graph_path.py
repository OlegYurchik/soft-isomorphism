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


def test_provider_budget_guard_trims_identical_inputs_identically(tmp_path, monkeypatch):
    import text_graph_path_reader as reader

    monkeypatch.setattr(reader, "output_dir", lambda group: tmp_path)
    tokenizer = SimpleNamespace(encode=lambda block, **_: SimpleNamespace(ids=block.split()))
    monkeypatch.setattr(reader, "Tokenizer", SimpleNamespace(from_file=lambda _: tokenizer))
    blocks = ["one two three four five", "six seven eight nine ten eleven twelve"]
    question = "Which source?"
    original = reader.cache_key(question, blocks)
    trimmed = reader.cache_key(question, blocks[1:])
    predictions = {
        original: {"usage": {"prompt_tokens": 270}},
        trimmed: {"usage": {"prompt_tokens": 261}},
    }
    arms = {name: {"selected": [0, 1]} for name in ("text", "path")}
    plan = {
        "sources": dict(zip(("0", "1"), blocks, strict=True)),
        "rows": [dict(qid="q", question=question, arms=arms)],
    }
    reader.metered_contexts("primary", plan, predictions, {"q": {"usage": {"prompt_tokens": 10}}})
    for arm in arms.values():
        assert arm == {"selected": [1], "superseded": [original]}


def test_confirmation_preserves_all_pairs_and_shared_index_sensitivity():
    from text_graph_path_confirmation import compare

    gain = compare([(1, 0, 199)] * 6)
    assert (gain["wins"], gain["losses"], gain["ties"]) == (6, 0, 1194)
    assert gain["difference_pp"] == 0.5
    assert gain["exact_p"] == gain["group_sign_flip_p"] == 2 / 64
    clustered = compare([(6, 0, 194)] + [(0, 0, 200)] * 5)
    assert clustered["exact_p"] == gain["exact_p"]
    assert clustered["group_sign_flip_p"] == 1
