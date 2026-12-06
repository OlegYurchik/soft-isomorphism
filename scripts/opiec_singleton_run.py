"""Run seven fixed graph aligners on complete development and independent cohorts."""

import gzip
import json
import pickle
import time
from collections import Counter
from itertools import combinations

from factkg_e1_pilot import direct_id_variants
from factkg_h11_type_sample import KG
from opiec_singleton_inputs import OUT, WORK, articles
from opiec_singleton_match import (
    ARMS,
    GraphIndex,
    make_inputs,
    name_distance,
    role_similarity,
    score,
)


def setup():
    timing = {}
    tick = time.perf_counter()
    with KG.open("rb") as f:
        graph = pickle.load(f)
    timing["snapshot_load_wall_seconds"] = time.perf_counter() - tick
    fts = {}
    for line in (WORK / "names.jsonl").read_text().splitlines():
        rows, _ = json.loads(line)
        for label, hits in rows:
            if label in fts:
                raise ValueError(f"Duplicate candidate cache entry for {label}")
            fts[label] = hits

    def names(s):
        ids = direct_id_variants(s, graph) + fts[s]
        return list(dict.fromkeys(i for i in ids if not i.startswith('"') and i in graph))[:5]

    cases = []
    tick = time.perf_counter()
    for aid, split, edges, targets in articles():
        for uid, target, surfaces, _ in targets:
            h, _, t = target
            cands = list(map(names, surfaces))
            q = make_inputs(edges, target, surfaces, cands)
            cases.append((split, aid, uid, [h, t], h in cands[0] and t in cands[1], q))
    timing["case_setup_wall_seconds"] = time.perf_counter() - tick
    tick = time.perf_counter()
    index = GraphIndex(graph, (case[-1] for case in cases))
    timing["index_wall_seconds"] = time.perf_counter() - tick
    timing["snapshot_signed_entries_visited"] = index.source_visits
    timing["indexed_entities"] = len(index.hist)
    timing["indexed_ordered_pairs"] = len(index.edges)
    return cases, index, timing


def prediction(scores):
    if not scores:
        return None
    high = max(scores.values())
    top = [triple for triple, value in scores.items() if value == high]
    return [top[0], high] if len(top) == 1 else None


def main():
    cases, index, timing = setup()
    # Make the expensive raw-index preparation reusable for a separate offline replay.
    with (WORK / "prepared.pickle").open("wb") as f:
        pickle.dump((cases, index), f, protocol=5)
    timing["splits"] = {}
    for split in ("dev", "holdout"):
        group = [c for c in cases if c[0] == split]
        rows = [
            dict(
                id=uid,
                article=aid,
                gold=gold,
                both_gold_candidates=present,
                assignments=len(q["assignments"]),
                has_context=bool(q["context"]),
                results={},
            )
            for _, aid, uid, gold, present, q in group
        ]
        scores_base = []
        scores_raw = []
        timing["splits"][split] = {}
        for arm in ARMS:
            role_similarity.cache_clear()
            name_distance.cache_clear()
            tic = time.process_time()
            elapsed = time.perf_counter()
            counts = Counter()
            for i, (*_, doc) in enumerate(group):
                scores, cost = score(doc, index, arm)
                counts.update(cost)
                rows[i]["results"][arm] = prediction(scores)
                if arm == "base":
                    rows[i]["any_candidate_triple"] = bool(scores)
                    scores_base.append(scores)
                elif arm == "raw":
                    scores_raw.append(scores)
                    rows[i]["context_changed_score"] = scores != scores_base[i]
                elif arm == "fr":
                    reference = scores_raw[i]
                    rows[i]["weight_changed_score"] = scores != reference
                    if reference.keys() != scores.keys():
                        raise ValueError("Methods have different possible target triples")
                    pairs = list(combinations(scores, 2))
                    rows[i]["order_change"] = any(
                        (reference[x] > reference[y]) != (scores[x] > scores[y])
                        or (reference[x] < reference[y]) != (scores[x] < scores[y])
                        for x, y in pairs
                    )
                    rows[i]["strict_reversal"] = any(
                        (reference[x] - reference[y]) * (scores[x] - scores[y]) < 0
                        for x, y in pairs
                    )
            counts["cpu_seconds"] = time.process_time() - tic
            counts["wall_seconds"] = time.perf_counter() - elapsed
            timing["splits"][split][arm] = counts
        with gzip.GzipFile(filename=str(OUT / (split + ".jsonl.gz")), mode="wb", mtime=0) as f:
            for row in rows:
                f.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
        print(split, len(rows), "saved", flush=True)
    (OUT / "search-cost.json").write_text(json.dumps(timing, indent=2) + "\n")


if __name__ == "__main__":
    main()
