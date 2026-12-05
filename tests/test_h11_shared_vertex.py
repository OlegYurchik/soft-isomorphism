import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from factkg_h11_shared_vertex import exact_anchors, rerank  # noqa: E402


class Scores:
    def encode_many(self, relations):
        pass

    def similarity(self, a, b):
        if a == b:
            return 1.0
        return {("birth place", "born in"): 0.8, ("retired", "retirement date"): 0.75}.get(
            (a, b), 0.1
        )


def example():
    return (
        {
            "text": "An astronaut was born in Tokyo and retired on August 2nd, 1990.",
            "candidate_ids": {"a": ["Tokyo"], "b": []},
            "graph": {
                "nodes": [
                    dict(id="f", label="astronaut"),
                    dict(id="a", label="tokyo"),
                    dict(id="b", label="1990-08-02"),
                ],
                "edges": [
                    dict(source="f", target="a", relation="birth place"),
                    dict(source="f", target="b", relation="retired"),
                ],
            },
        },
        [
            dict(source="Old", relation="type", target="Insect"),
            dict(source="Old", relation="family", target="Moth"),
        ],
        {
            "Tokyo": {"~birthPlace": ["First"], "~bornIn": ["Both"]},
            '"1990-08-02"': {"~retired": ["Second"], "~retirementDate": ["Both"]},
        },
    )


def test_two_supports_must_identify_the_same_object_at_fixed_budget():
    pool, old, kg = example()
    arms, trace = rerank(pool, old, kg, Scores())
    assert trace["shared_candidate"]
    assert {s["centre"] for s in arms["shared"]["supports"]} == {"Both"}
    assert {s["centre"] for s in arms["independent"]["supports"]} == {"First", "Second"}
    for r in arms.values():
        assert len(r["match"]["evidence"]) == len(old)


def test_direction_polarity_and_budget_can_each_block_a_shared_match():
    pool, old, kg = example()
    arms, trace = rerank(pool, old[:1], kg, Scores())
    assert trace["shared_pair_without_budget"] and not trace["shared_candidate"]
    assert arms["shared"]["match"]["evidence"] == old[:1]
    pool["graph"]["edges"][0]["polarity"] = "negative"
    assert not rerank(pool, old, kg, Scores())[1]["two_query_neighbours"]
    pool["graph"]["edges"][0].update(source="a", target="f", polarity="positive")
    assert not rerank(pool, old, kg, Scores())[1]["shared_candidate"]


def test_repeated_values_and_unmentioned_dates_are_not_two_independent_supports():
    pool, old, kg = example()
    assert not exact_anchors("1991-08-02", pool["text"], [], {'"1991-08-02"': {}})
    pool["graph"]["nodes"][2]["label"] = "tokyo"
    pool["graph"]["edges"][1]["relation"] = "birth place"
    assert not rerank(pool, old, kg, Scores())[1]["two_relations"]


def test_evaluator_checks_annotated_path_direction_and_only_spends_fallback_tokens_once():
    from factkg_h11_shared_score import summarize

    rows = [
        dict(b1="FALSE", gold="FALSE", extract_usage=[6, 2], b1_usage=[8, 1]),
        dict(
            b1="UNKNOWN",
            gold="TRUE",
            extract_usage=[5, 2],
            b1_usage=[7, 1],
            annotation={"Tokyo": [["~birthPlace"]]},
            trace={"shared_candidate": True},
            arms={
                "full": dict(
                    facts=[dict(source="Tokyo", relation="birthPlace", target="Person")],
                    verdict="UNKNOWN",
                    usage=[4, 1],
                ),
                "independent": dict(
                    facts=[dict(source="Person", relation="birthPlace", target="Tokyo")],
                    verdict="TRUE",
                    usage=[3, 1],
                ),
            },
        ),
    ]
    baseline, a = summarize(rows, "full")
    control, b = summarize(rows, "independent_on_shared")
    assert baseline == ["FALSE", "UNKNOWN"] and control == ["FALSE", "TRUE"]
    assert a["paths_covered"] == 0 and b["paths_covered"] == b["paths_total"] == 1
    assert a["total_tokens"] == 37 and b["total_tokens"] == 36
