import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from hotpotqa_conditional_matching import longest_pair, plan, text_pair  # noqa: E402
from hotpotqa_graph_aware_extract import grouped_paragraphs  # noqa: E402

from soft_isomorphism.hotpotqa import HotpotInput, Sentence  # noqa: E402


class EqualEncoder:
    def encode_many(self, texts):
        pass

    def similarity(self, left, right):
        return 0.0


def test_strong_control_ranks_articles_with_titles_and_reuses_identical_fallback():
    ex = HotpotInput(
        "id",
        "Compare Zinc to the faster metal.",
        (
            Sentence("Zinc", 0, "One."),
            Sentence("Zinc", 1, "Two."),
            Sentence("A", 0, "The faster metal."),
            Sentence("A", 1, "Iron."),
            Sentence("B", 0, "Three."),
            Sentence("B", 1, "Four."),
        ),
    )
    pair, mask = text_pair(ex, grouped_paragraphs(ex))
    assert set(pair) == {"Zinc", "A"}
    assert mask == ["zinc"]
    result = plan(ex, {"valid": False, "graph": {"nodes": [], "edges": []}}, EqualEncoder())
    assert result["arms"]["anchors_only"] == result["arms"]["graph"] == result["arms"]["text"]
    assert len(result["arms"]["graph"]) == 5


def test_article_bm25_ties_by_title_and_overlapping_names_are_retained_in_question():
    ex = HotpotInput(
        "id",
        "Is New York City older?",
        (Sentence("New York", 0, "A city"), Sentence("New York City", 0, "A city")),
    )
    assert text_pair(ex, grouped_paragraphs(ex))[1] == []
    tied = HotpotInput("id2", "xyz", (Sentence("Z", 0, "text"), Sentence("A", 0, "text")))
    assert text_pair(tied, grouped_paragraphs(tied)) == (["A", "Z"], [])


def test_longest_control_requires_a_unique_pair_of_disjoint_spans():
    mentions = [(0, 3, "new", "New"), (0, 8, "new york", "New York"), (12, 16, "york", "York")]
    assert longest_pair(mentions) == [("new york", "New York"), ("york", "York")]
    tied = [(0, 1, "a", "A"), (2, 3, "b", "B"), (4, 5, "c", "C")]
    assert longest_pair(tied) == []
