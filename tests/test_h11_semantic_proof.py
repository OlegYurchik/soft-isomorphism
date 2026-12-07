import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from factkg_h11_semantic_proof import human_score, packet_item, write_review  # noqa: E402


def test_identical_graphs_share_one_rating_across_method_and_edge_order():
    facts = [("person", "birthPlace", "here"), ("person", "deathPlace", "there")]
    as_dicts = [
        dict(zip(("source", "relation", "target"), t, strict=True)) for t in reversed(facts)
    ]
    assert packet_item("a claim", facts) == packet_item("a claim", as_dicts)


def test_partial_review_never_scores_unseen_disagreements(tmp_path):
    a = packet_item("claim", [("p", "birthPlace", "x")])
    b = packet_item("claim", [("p", "deathPlace", "x")])
    pool = {r["key"]: r for r in (a, b)}
    links = {"local": {"id": dict(local_context=a["key"], context=a["key"], words=b["key"])}}
    cohort = [dict(id="id", gold=True)]
    path = tmp_path / "review.tsv"
    write_review(path, [a, b])
    initial = human_score(path, pool, links, cohort)
    assert initial["words"] == {"required": 2, "remaining": 2}
    assert initial["context"]["p"] == 1
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    for r in rows:
        r.update(label="S" if r["key"] == a["key"] else "U", decisive_clause_or_gap="decisive role")

    def save():
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)

    save()
    assert human_score(path, pool, links, cohort)["words"]["wins"] == 1
    rows[0]["evidence"] = json.dumps([])
    save()
    with pytest.raises(ValueError, match="altered"):
        human_score(path, pool, links, cohort)
