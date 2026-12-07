import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from hotpotqa_bridge_matching import plan, similarities  # noqa: E402

from soft_isomorphism.hotpotqa import HotpotInput, Sentence, bm25_sentences  # noqa: E402


def test_exact_and_partial_mentions_keep_distinct_titles():
    s = Sentence("Root", 0, "Café North plays guitar in Paris.")
    scores = similarities(
        [s], ["Café North (musician)", "North Star", "Paris (film)", "Paris (song)"]
    )
    assert scores[s, "Café North (musician)"] == 1
    assert 0 < scores[s, "North Star"] < 1
    assert scores[s, "Paris (film)"] == scores[s, "Paris (song)"] == 0


def test_bridge_search_uses_same_title_and_preserves_real_bm25_control():
    names = ["Example Root", "Hidden City", "Decoy Land", "A", "B", "C", "D"]
    texts = [
        "Lives in Hidden City.",
        "Has a red flag.",
        "Also has a red flag.",
        "Flag",
        "Flag",
        "Flag",
        "Flag",
    ]
    sentences = tuple(Sentence(t, 0, v) for t, v in zip(names, texts, strict=True))
    e = HotpotInput("q", "What flag does the hometown of Example Root have?", sentences)
    values = [1.0, 0.2, 0.4, 0.35, 0.35, 0.35, 0.34]
    arms = plan(e, values, values)["arms"]

    def ids(arm):
        return [r["title"] for r in arms[arm]]

    assert ids("bm25") == [s.title for s, _ in bm25_sentences(e, 5)]
    assert "Hidden City" in ids("joint")
    assert "Hidden City" not in ids("independent")
