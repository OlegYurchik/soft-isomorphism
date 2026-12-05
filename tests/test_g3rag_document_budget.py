import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from hotpotqa_g3rag_comparison import FIVE, TWO, select  # noqa: E402


def test_link_must_fit_the_original_pair_and_have_one_best_endpoint():
    docs = [
        "Root\nBorn in North City.",
        "Decoy\nUnrelated.",
        "North City\nA capital.",
        "An Island\nUnrelated.",
        "Another Island\nUnrelated.",
    ]
    q = "Where was Root born?"

    def equal_lengths(ranks):
        return len(ranks)

    assert select(q, docs, equal_lengths)["link2"] == (0, 2)
    expensive = select(q, docs, lambda ranks: 100 if ranks == (0, 2) else len(ranks))
    assert expensive["link2"] == TWO and expensive["adaptive"] == FIVE
    docs[0] += " Visited Another Island."
    tied = select(q, docs, equal_lengths)
    assert tied["link2"] == TWO and tied["adaptive"] == FIVE
