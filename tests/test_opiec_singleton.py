import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from opiec_singleton_match import GraphIndex, context_weights, make_inputs, score  # noqa: E402
from opiec_singleton_run import prediction  # noqa: E402


def indexed(triples, article, target, choices):
    graph = defaultdict(lambda: defaultdict(set))
    for h, p, t in triples:
        graph[h][p].add(t)
        graph[t]["~" + p].add(h)
    doc = make_inputs(article, target, ["Film", "Award"], choices)
    return doc, GraphIndex(graph, [doc])


def test_replacement_counts_preserve_direction_and_exclude_target_images_and_literals():
    target = ("hidden film", "award", "hidden prize")
    doc, index = indexed(
        [
            ("North", "award", "Prize"),
            ("North_2", "award", "Prize"),
            ("North", "producer", "Ira"),
            ("North_2", "producer", "Ira"),
            ("North_2", "producer", "Bob"),
            ("North_2", "producer", '"literal"'),
            ("North_2", "producer", "Prize"),
            ("Other", "producer", "North_2"),
        ],
        [target, ("hidden film", "producer", "Ira")],
        target,
        [["North", "North_2"], ["Prize"]],
    )

    def values(arm):
        return context_weights(doc, index, arm, Counter())[0, "Ira"]

    assert values("raw") == {"North": 1, "North_2": 1}
    assert math.isclose(values("fr")["North_2"], 1 / 2)
    assert math.isclose(values("fr")["North"], 1 / math.sqrt(2))
    assert math.isclose(values("r_only")["North_2"], 1 / math.sqrt(2))
    assert values("rnm") == {"North": 0.5, "North_2": 0.5}
    assert prediction(score(doc, index, "fr")[0])[0][:2] == ("North", "award")


def test_inverse_context_and_shared_match_has_one_neighbor_per_entity():
    target = ("X", "award", "Y")
    doc, index = indexed(
        [
            ("A", "award", "B"),
            ("K", "write", "A"),
            ("L", "write", "A"),
            ("K", "writer", "A"),
            ("A", "write", "M"),
        ],
        [target, ("K", "write", "X")],
        target,
        [["A"], ["B"]],
    )
    assert math.isclose(context_weights(doc, index, "fr", Counter())[0, "K"]["A"], 1 / math.sqrt(2))
    assert prediction({("A", "p", "B"): 1, ("A", "q", "B"): 1}) is None


def test_parallel_target_edges_do_not_leak_into_context():
    t = ("person", "role", "work")
    doc, index = indexed([("A", "role", "B")], [t, ("work", "author", "person")], t, [["A"], ["B"]])
    assert doc["context"] == []
    assert score(doc, index, "base")[0] == score(doc, index, "fr")[0]
