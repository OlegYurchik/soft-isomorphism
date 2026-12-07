"""Recheck the two strict four-edge soft certificates with explicit, source-specific readings."""

import gzip
import json
import pickle
from itertools import chain

from document_branch_inputs import OUT
from document_branch_search import arms, search
from document_join_search import Index
from factkg_e4_experiment import relation_text
from factkg_h11_type_sample import KG

READINGS = {
    # Two text clauses say who the player played for; neither says he managed either side.
    "web_nlg_en-train-30862": {
        "club": ("club", "clubs", "team", "teams"),
        "youthclub": ("youthclub", "youthclubs", "youthClub", "youthClubs"),
        "league": ("league",),
    },
    # Keep country, containment and office title as three different meanings.
    "web_nlg_en-train-31689": {
        "country": ("country",),
        "isPartOf": ("isPartOf",),
        "leaderTitle": ("leaderTitle",),
    },
}


def main():
    with gzip.open(OUT / "followup-queries.jsonl.gz", "rt") as f:
        rows = [r for r in map(json.loads, f) if r["article"] in READINGS and r["size"] == 4]
    with gzip.open(OUT / "contrasts.jsonl.gz", "rt") as f:
        expected = {
            r["article"]
            for r in map(json.loads, f)
            if r["split"] == "train"
            and r["size"] == 4
            and r["mode"] == "soft"
            and r["primary"]["each"]
        }
    assert {r["article"] for r in rows} == expected == set(READINGS)
    with KG.open("rb") as f:
        graph = pickle.load(f)
    index = Index(graph)
    output = []
    for r in rows:
        allowed = {
            q: {relation_text(p) for p in props} for q, props in READINGS[r["article"]].items()
        }
        assert set(allowed) == {p for _, p, _ in r["edges"]}

        def score(a, b):
            return 1_000_000 if relation_text(b) in allowed[a] else 0

        variants = {
            k: search(index, "soft", score, r["anchors"], r["edges"], ids)
            for k, ids in arms(4).items()
        }
        assert all(
            t in graph[h][p]
            for arm in variants.values()
            for hit in arm["hits"]
            for h, p, t in hit["facts"]
        )
        assert all(v["status"] != "limit" for v in variants.values())
        strict = (
            variants["joint"]["status"] == "unique"
            and list(variants["joint"]["hits"][0]["pair"]) == r["gold"]
            and all(
                variants[k]["status"] == "ambiguous"
                for k in chain(["no_center"], (f"drop_{i}" for i in range(1, 4)))
            )
        )
        output.append(
            dict(
                article=r["article"],
                allowed=READINGS[r["article"]],
                arms=variants,
                all_four_necessary=strict,
            )
        )
        print(r["article"], strict, {k: v["status"] for k, v in variants.items()})
    (OUT / "meaning-audit.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
