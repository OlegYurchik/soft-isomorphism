import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("numpy")
pytest.importorskip("tokenizers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_transfer_expands_a_short_external_pool_only_when_requested():
    from text_graph_path import SentenceIndex

    index = SimpleNamespace(
        links=[["remote"], [], [], []],
        by_title={"remote": [2, 3]},
        keys=[("entry", 0, "remote"), ("other", 0, "q"), ("remote", 0, "a"), ("remote", 1, "b")],
    )
    scores = Counter({0: 10, 1: 9, 3: 4})
    base, candidates, edges = SentenceIndex.candidates(index, [0, 1], scores)
    assert (base, candidates, edges) == ([0, 1], [0, 1], [])
    base, candidates, edges = SentenceIndex.candidates(
        index, [0, 1], scores, expand_short_pools=True
    )
    assert candidates == [0, 1, 2, 3]
    assert edges == [(0, 2), (0, 3)]


def test_transfer_preserves_empty_external_result():
    from four_retrievers import transfer

    index = SimpleNamespace(bm=SimpleNamespace(scores=lambda _: Counter()))
    result = transfer(index, None, "where?", [], witness=True)
    assert result["selected"] == result["expanded"] == result["pair"] == []


def test_family_adjustment_is_monotone_in_sorted_pvalues():
    from four_retrievers_score import holm

    assert holm(dict(a=0.01, b=0.012, c=0.2, d=0.7)) == dict(a=0.04, b=0.04, c=0.4, d=0.7)


def test_confirmation_corpus_preserves_source_ids_across_archive_parts(tmp_path, monkeypatch):
    import four_retrievers as experiment

    monkeypatch.setattr(experiment, "OUT", tmp_path)
    (tmp_path / "confirmation").mkdir()
    sources = [["Title", i, f"Sentence {i}"] for i in range(4001)]
    experiment.archive("confirmation/sources", sources)
    assert experiment.load("confirmation/sources") == sources
    assert experiment.load("confirmation/sources-04000") == sources[-1:]
