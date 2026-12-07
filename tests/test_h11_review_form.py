import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from factkg_h11_review_form import Review  # noqa: E402
from factkg_h11_semantic_proof import human_score, inputs  # noqa: E402


def test_independent_cards_merge_and_stale_edits_do_not_overwrite(tmp_path):
    review = Review(tmp_path / "answers.tsv")
    initial = review.load()
    versions = [review.version(review.card(initial, n)) for n in (1, 2)]
    answers = [("U", "ambiguous"), ("I", "missing link")]
    with pytest.raises(ValueError):
        review.save(1, versions[0], [answers[0], ("S", " ")])
    assert not review.path.exists()
    review.save(1, versions[0], answers)
    review.save(2, versions[1], answers)
    with pytest.raises(ValueError, match="изменились"):
        review.save(1, versions[0], answers[::-1])
    saved = Review(review.path).load()
    assert review.next(saved) == 3
    assert [r["label"] for r in review.card(saved, 1)] == ["U", "I"]
    pool, links, local = inputs()
    assert human_score(review.path, pool, links, local)["words"] == {
        "required": 44,
        "remaining": 40,
    }
