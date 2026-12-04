import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from hotpotqa_relation_holdout import predicate_witness, shared_relations  # noqa: E402


class ExactEncoder:
    def encode_many(self, texts):
        pass

    def similarity(self, left, right):
        return float(left == right)


def test_common_property_keeps_polarity_orientation_and_shared_neighbor():
    graph = {
        "nodes": [{"id": n, "label": n} for n in ("a", "b", "?", "other")],
        "edges": [
            {"source": "?", "target": name, "relation": "published", "polarity": "positive"}
            for name in ("a", "b")
        ]
        + [
            {"source": name, "target": end, "relation": "edited", "polarity": "positive"}
            for name, end in (("a", "?"), ("b", "other"))
        ],
    }
    assert shared_relations(graph, [("a", "A"), ("b", "B")]) == [
        ("inverse of published", "positive")
    ]


def test_witness_ties_resolve_by_sentence_and_ignore_other_subjects_or_polarities():
    triple = dict(source="a", target="x", relation="published", polarity="positive", sent_id=2)
    triples = [
        triple,
        dict(triple, sent_id=1),
        dict(triple, polarity="negative", sent_id=0),
        dict(triple, source="unrelated", sent_id=0),
    ]
    found = predicate_witness(
        "a",
        "A",
        triples,
        [("published", "positive")],
        "target",
        ["target", "target", "text"],
        ExactEncoder(),
    )
    assert (found["sent_id"], found["candidate_sentences"]) == (1, [1, 2])
    assert (
        predicate_witness(
            "b",
            "B",
            triples,
            [("published", "positive")],
            "target",
            ["target", "target", "text"],
            ExactEncoder(),
        )
        is None
    )


def test_reader_retries_connection_reset_and_keeps_same_input(monkeypatch):
    import hotpotqa_relation_holdout as holdout

    calls = []

    def interrupted(*args):
        calls.append(args)
        if len(calls) == 1:
            raise ConnectionResetError("upstream connection closed")
        return "answer", {}, 0

    monkeypatch.setattr(holdout, "read_evidence", interrupted)
    monkeypatch.setattr(holdout.time, "sleep", lambda _: None)
    assert holdout.read_with_retry(None, "test", "question", []) == ("answer", {}, 0)
    assert len(calls) == 2 and calls[0] == calls[1]
