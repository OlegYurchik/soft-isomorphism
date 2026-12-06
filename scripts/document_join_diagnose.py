"""Upper bounds with disclosed identities, independent of join order, limits and distractors."""

import gzip
import json
import pickle
from collections import Counter, defaultdict
from functools import lru_cache

from document_join_search import OUT, documents
from document_subgraph_inputs import write_archive
from document_subgraph_search import MIN_SCORE, pair_facts
from factkg_e4_experiment import OnnxRelationEncoder
from factkg_h11_type_sample import KG


def quantify(doc, graph, score):
    ids = doc["gold"] + doc["anchors"]
    wanted = defaultdict(set)
    for h, _, t in doc["edges"]:
        wanted[ids[h]].add(ids[t])
        wanted[ids[t]].add(ids[h])
    by_pair = pair_facts(graph, wanted, Counter())
    audit = []
    for h, role, t in doc["edges"]:
        facts = by_pair[ids[h], ids[t]]
        best = max(((score(role, f[1]), f) for f in facts), default=(0, None))
        audit.append(
            dict(
                h=h,
                t=t,
                role=role,
                any_orientation=bool(facts or by_pair[ids[t], ids[h]]),
                directed=bool(facts),
                soft=bool(facts and best[0] >= MIN_SCORE),
                score=best[0],
                best=best[1],
            )
        )
    checks = {}
    for mode in ("any_orientation", "directed", "soft"):
        positive = [e for e in audit if e[mode]]
        left = {
            max(e["h"], e["t"])
            for e in positive
            if min(e["h"], e["t"]) == 0 and max(e["h"], e["t"]) >= 2
        }
        right = {
            max(e["h"], e["t"])
            for e in positive
            if min(e["h"], e["t"]) == 1 and max(e["h"], e["t"]) >= 2
        }
        middle = any(max(e["h"], e["t"]) < 2 for e in positive)
        checks[mode] = dict(
            central=middle,
            two_spokes=bool(left and right and len(left | right) >= 2),
            core=bool(middle and left and right and len(left | right) >= 2),
            complete=len(positive) == len(audit),
        )
    return dict(article=doc["article"], split=doc["split"], edges=audit, checks=checks)


def main():
    docs = documents()
    with KG.open("rb") as f:
        graph = pickle.load(f)
    encoder = OnnxRelationEncoder()
    vocab = {r for d in docs for _, r, _ in d["edges"]}
    for d in docs:
        for node in (*d["anchors"], *d["gold"]):
            vocab.update(graph.get(node, {}))
    encoder.encode_many(vocab)

    @lru_cache(maxsize=400000)
    def score(a, b):
        return round(1_000_000 * encoder.similarity(a, b))

    results = [quantify(d, graph, score) for d in docs]
    summary = defaultdict(Counter)
    for r in results:
        for mode, checks in r["checks"].items():
            for k, v in checks.items():
                summary[r["split"]][mode + "_" + k] += v
    write_archive(OUT / "oracle.jsonl.gz", results)
    (OUT / "oracle-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # Verify the distinction between failure to find the core and its absence.
    evidence_by_id = {r["article"]: r for r in results}
    doc_by_id = {r["article"]: r for r in docs}
    errors = []
    with gzip.open(OUT / "runs.jsonl.gz", "rt") as source:
        for r in map(json.loads, source):
            mode = "soft" if r["mode"] == "soft" else "directed"
            actual = evidence_by_id[r["article"]]
            if r["found"] and not actual["checks"][mode]["core"]:
                raise ValueError(f"Unjustified core {r['article']}")
            if (
                r["split"] not in ("test", "validation")
                or r["mode"] != "soft"
                or r["arm"] != "rare"
                or r["limit"] != 512
            ):
                continue
            doc = doc_by_id[r["article"]]
            if not r["pair"] or r["pair"] == doc["gold"]:
                continue
            wrong_score = sum(
                score(role, p)
                for (_, role, _), (_, p, _) in zip(doc["edges"], r["evidence"], strict=True)
            )
            gold_score = (
                sum(edge["score"] for edge in actual["edges"])
                if actual["checks"]["soft"]["complete"]
                else None
            )
            errors.append(
                dict(
                    article=r["article"],
                    split=r["split"],
                    gold=doc["gold"],
                    selected=r["pair"],
                    selected_evidence=r["evidence"],
                    gold_edges=actual["edges"],
                    stopped=r["stopped"],
                    correct_candidate_seen=r["found"],
                    selected_score=wrong_score,
                    gold_score=gold_score,
                )
            )
    (OUT / "errors.json").write_text(json.dumps(errors, indent=2, ensure_ascii=False) + "\n")
    print(dict(summary))


if __name__ == "__main__":
    main()
