"""Look up surface names once in the same read-only trigram FTS index for all arms."""

import json
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor

from factkg_e1_pilot import link_candidates
from opiec_singleton_inputs import OUT, WORK, articles

INDEX = "file:data/factkg/index/entities-fts.sqlite?mode=ro&immutable=1"


def batch(labels):
    t = time.process_time()
    with sqlite3.connect(INDEX, uri=True) as db:
        db.execute("PRAGMA mmap_size=2147483648")
        rows = [
            (label, link_candidates(db, label, limit=5, entities_only=True)) for label in labels
        ]
    return rows, time.process_time() - t


def main():
    start = time.perf_counter()
    labels = sorted({s for _, _, _, ts in articles() for _, _, ss, _ in ts for s in ss})
    path = WORK / "names.jsonl"
    seen = set()
    cpu = 0.0
    if path.exists():
        for line in path.read_text().splitlines():
            records, seconds = json.loads(line)
            cpu += seconds
            seen.update(s for s, _ in records)
    todo = [s for s in labels if s not in seen]
    print("Surface names:", len(labels), "new:", len(todo), flush=True)
    with path.open("a") as out, ProcessPoolExecutor(8) as pool:
        for i, (rows, seconds) in enumerate(
            pool.map(batch, (todo[j : j + 24] for j in range(0, len(todo), 24)))
        ):
            out.write(json.dumps([rows, seconds], ensure_ascii=False) + "\n")
            out.flush()
            cpu += seconds
            if (i + 1) % 100 == 0:
                print("Completed unique names:", len(seen) + (i + 1) * 24, flush=True)
    costs = dict(
        unique_surfaces=len(labels),
        cpu_seconds=cpu,
        wall_this_invocation=time.perf_counter() - start,
    )
    (OUT / "name-cost.json").write_text(json.dumps(costs, indent=2) + "\n")


if __name__ == "__main__":
    main()
