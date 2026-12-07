"""Replay a fixed-pool role-permutation experiment on previously judged FactKG proofs."""

import argparse
import itertools
import json
import pickle
from collections import Counter
from pathlib import Path

from factkg_e1_pilot import read_jsonl
from factkg_e4_experiment import OnnxRelationEncoder, relation_text
from factkg_h11_semantic_proof import OUT as REVIEWS
from factkg_h11_semantic_proof import inputs, tsv
from factkg_h11_third_edge import links
from factkg_h11_third_sample import KG
from factkg_simgrag_certificate import RELATIONS

OUT = Path("docs/benchmarks/factkg-role-assignment")


def score_facts(contexts, facts, encoder):
    if not facts:
        return {"direct": 0.0, "permutation": 0.0, "all_pairs": 0.0}, 0, None
    anchors = sorted(contexts)
    aligned = []
    for anchor in anchors:
        (edge,) = [t for t in facts if anchor in (t[0], t[2])]
        s, p, t = edge
        aligned.append((relation_text(p), s == anchor, t if s == anchor else s))
    if len(anchors) != 3 or len(facts) != 3 or len({centre for _, _, centre in aligned}) != 1:
        raise ValueError("Expected three anchored edges around one graph node")

    matrix = [[encoder.similarity(contexts[a], prop) for prop, _, _ in aligned] for a in anchors]
    n = len(anchors)
    direct = sum(matrix[i][i] for i in range(n)) / n
    alternatives = []
    for i, j in itertools.combinations(range(n), 2):
        p, source, _ = aligned[i]
        q, other_source, _ = aligned[j]
        if source == other_source and p != q and contexts[anchors[i]] != contexts[anchors[j]]:
            change = (matrix[i][j] + matrix[j][i] - matrix[i][i] - matrix[j][j]) / n
            first = min(
                (i, j), key=lambda k: (matrix[k][k] - matrix[k][j if k == i else i], anchors[k])
            )
            alternatives.append((-change, i, j, first))
    # Each alternative has score direct + change; use the highest rival.
    best = min(alternatives) if alternatives else None
    return (
        {
            "direct": direct,
            "permutation": direct + (best[0] if best else 0.0),
            "all_pairs": sum(map(sum, matrix)) / (n * n),
        },
        len(alternatives),
        (aligned[0][2], anchors[best[3]]) if best else None,
    )


def edge_neighbors(kg, entity, allowed):
    return {
        value
        for prop, values in kg.get(entity, {}).items()
        if prop.removeprefix("~") in allowed
        for value in values
        if value and not value.startswith('"')
    }


def inspect_expansions(scored, raw, original, reviews):
    with KG.open("rb") as stream:
        kg = pickle.load(stream)
    allowed = set(pickle.loads(RELATIONS.read_bytes()))
    counts = Counter()
    rows = []
    gap_paths = []
    for case, source in zip(scored, raw, strict=True):
        key = case["selected"]["direct"]
        probe = case["candidates"][key]["probe"]
        missing = case["gold"] and all(not reviewer[key] for reviewer in reviews)
        counts["positive_without_S_from_either_judge"] += missing
        middle = []
        if probe:
            centre, anchor = probe
            middle = sorted(
                (edge_neighbors(kg, centre, allowed) & edge_neighbors(kg, anchor, allowed))
                - set(source["contexts"])
                - {centre}
            )
        if missing and middle:
            for mid in middle:
                choices = itertools.product(
                    sorted(links(kg, centre, [mid])), sorted(links(kg, anchor, [mid]))
                )
                for left, right in choices:
                    if left[1] in allowed and right[1] in allowed:
                        gap_paths.append(
                            dict(id=case["id"], claim=source["text"], path=[left, right])
                        )
        counts["probed"] += bool(probe)
        counts["with_alternate_path"] += bool(middle)
        counts["missing_with_alternate_path"] += bool(missing and middle)
        rows.append(
            dict(
                id=case["id"],
                proof_key=key,
                original_facts=original[key]["facts"],
                probe=probe,
                middle_count=len(middle),
                example_middle=middle[:1],
                positive_unproved_by_both=missing,
            )
        )
    (OUT / "expansion-cases.jsonl").write_text("".join(json.dumps(s) + "\n" for s in rows))
    (OUT / "gap-paths.jsonl").write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in gap_paths)
    )
    return dict(counts)


def main(expansion):
    pool, refs, raw = inputs()
    encoder = OnnxRelationEncoder()
    encoder.encode_many(
        {x for r in raw for x in r["contexts"].values()}
        | {relation_text(p) for item in pool.values() for _, p, _ in item["facts"]}
    )
    scores = []
    for row in raw:
        links = refs["local"][row["id"]]
        candidates = sorted(set(links.values()), key=lambda k: pool[k]["facts"])
        options = {}
        for key in candidates:
            vals, n, probe = score_facts(row["contexts"], pool[key]["facts"], encoder)
            options[key] = {"scores": vals, "swaps": n, "probe": probe}
        winners = {
            arm: max(candidates, key=lambda k: options[k]["scores"][arm])
            for arm in ("direct", "permutation", "all_pairs")
        }
        scores.append(
            {
                "id": row["id"],
                "gold": row["gold"],
                "candidates": options,
                "selected": {**winners, "words": links["words"]},
                "nonempty": any(pool[k]["facts"] for k in candidates),
            }
        )

    result = {
        "n": len(scores),
        "positive": sum(s["gold"] for s in scores),
        "negative": sum(not s["gold"] for s in scores),
        "nonempty": sum(s["nonempty"] for s in scores),
        "multiple_candidates": sum(len(s["candidates"]) > 1 for s in scores),
        "any_swap": sum(any(c["swaps"] for c in s["candidates"].values()) for s in scores),
        "selected_changed": sum(
            s["selected"]["direct"] != s["selected"]["permutation"] for s in scores
        ),
    }
    decisions = []
    for judge, file in [("qwen", "qwen.jsonl"), ("codex", "codex-local.tsv")]:
        reviews = read_jsonl(REVIEWS / file) if file.endswith("jsonl") else tsv(REVIEWS / file)
        passed = {r["key"]: r["label"] == "S" for r in reviews}
        decisions.append(passed)
        counts = Counter()
        for row in scores:
            g = "true" if row["gold"] else "false"
            counts[f"pool_any_S_{g}"] += any(passed[key] for key in row["candidates"])
            base = passed[row["selected"]["direct"]]
            for arm, key in row["selected"].items():
                counts[f"{arm}_S_{g}"] += passed[key]
            changed = passed[row["selected"]["permutation"]]
            counts[f"wins_{g}"] += changed and not base
            counts[f"losses_{g}"] += base and not changed
        result[judge] = dict(sorted(counts.items()))
    result["encoder"] = {
        "model_sha256": encoder.model_sha256,
        "tokenizer_sha256": encoder.tokenizer_sha256,
    }
    if expansion:
        opportunity = inspect_expansions(scores, raw, pool, decisions)
        (OUT / "expansion-summary.json").write_text(json.dumps(opportunity, indent=2) + "\n")
        print(json.dumps(opportunity, indent=2))
    (OUT / "scores.jsonl").write_text("".join(json.dumps(s, sort_keys=True) + "\n" for s in scores))
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--expansion", action="store_true")
    main(cli.parse_args().expansion)
