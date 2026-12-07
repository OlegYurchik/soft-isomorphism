"""Count structural opportunities on the previous OPIEC development articles only."""

import gzip
import json
import pickle
from collections import Counter, defaultdict
from functools import lru_cache

from factkg_h11_type_sample import KG
from opiec_witness_extract import OUT, RAW


def main():
    with (OUT / "articles.jsonl").open() as stream:
        development = {
            r["article"] for line in stream if (r := json.loads(line))["split"] == "development"
        }
    articles = defaultdict(set)
    with gzip.open(RAW / "sample.jsonl.gz", "rt") as stream:
        for line in stream:
            article, _, edge = json.loads(line)
            if article in development and edge:
                articles[article].add(tuple(edge[:3]))

    with KG.open("rb") as stream:
        graph = pickle.load(stream)

    @lru_cache(maxsize=60000)
    def linked(a, b):
        # The snapshot stores outgoing properties and inverse entries.
        return any(b in ends for ends in graph.get(a, {}).values())

    counts = Counter()
    for edges in articles.values():
        degree = Counter(r for _, r, _ in edges)
        neighbors = defaultdict(set)
        for h, _, t in edges:
            neighbors[h].add(t)
            neighbors[t].add(h)
        for h, r, t in edges:
            if degree[r] != 1:
                continue
            counts["singleton"] += 1
            context = {(u, z) for u in (h, t) for z in neighbors[u] - {h, t}}
            if context:
                counts["document_context"] += 1
            if any(linked(u, z) for u, z in context):
                counts["linked_context"] += 1
                if linked(h, t):
                    counts["linked_context_and_target"] += 1
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
