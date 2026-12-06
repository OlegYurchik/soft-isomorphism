"""Measure identical QA requests once and keep the provider's source-budget calibration."""

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from factkg_e1_pilot import call_model
from hotpotqa_bm25_pilot import api_key
from hotpotqa_graph_pilot import append_jsonl, read_jsonl
from missing_match_inputs import fingerprint, input_records
from source_budget_pilot import SYSTEM, read_one
from text_graph_path_split import OUT, WORK


def read_gzip(path):
    with gzip.open(path, "rt") as file:
        return json.load(file)


def cache_key(question, blocks):
    return fingerprint(question + "\nSources:\n" + "".join(blocks))


def read(group, calibration):
    WORK.mkdir(parents=True, exist_ok=True)
    ids = json.loads((OUT / "split.json").read_text())[group]
    kind = "empty" if calibration else "reader"
    path = WORK / f"{group}-{kind}.jsonl"
    archive = OUT / f"{group}-{kind}.json.gz"
    cache = read_gzip(archive) if archive.exists() else {}
    cache.update({r["key"]: r for r in read_jsonl(path)})
    tasks = {}
    if calibration:
        for i, row in input_records(ids).items():
            tasks[i] = (i, row["question"], None)
    else:
        plan = read_gzip(OUT / f"{group}-retrieval.json.gz")
        for r in plan["rows"]:
            for arm in r["arms"].values():
                blocks = [plan["sources"][str(i)] for i in arm["selected"]]
                if blocks:
                    key = cache_key(r["question"], blocks)
                    tasks[key] = (key, r["question"], blocks)
    required = set(tasks)
    todo = {k: v for k, v in tasks.items() if k not in cache}
    credentials = api_key(argparse.Namespace(kilo_auth_provider="itmo_lab")) if todo else None

    def request(task):
        key, question, blocks = task
        if blocks is not None:
            return read_one(task, key=credentials, record_invalid=True)
        _, usage, _ = call_model(
            "https://api.duckduck.cloud",
            SYSTEM,
            question + "\nSources:\n",
            1,
            model="iairlab/qwen3.8-27b",
            api_key=credentials,
            timeout=90,
        )
        return dict(key=key, usage=usage)

    for _ in range(3):
        if not todo:
            break
        failed = {}
        with ThreadPoolExecutor(6) as pool:
            jobs = {pool.submit(request, todo[k]): k for k in sorted(todo)}
            for future in as_completed(jobs):
                key = jobs[future]
                try:
                    row = future.result()
                except (OSError, ValueError):
                    failed[key] = todo[key]
                    continue
                append_jsonl(path, row)
                cache[key] = row
                if len(cache) % 50 == 0:
                    print(kind, len(cache), len(required), flush=True)
        todo = failed
    if missing := required - cache.keys():
        raise RuntimeError(f"Unfinished {kind} requests: {len(missing)}")
    assert set(cache) == required
    with gzip.open(archive, "wt") as file:
        json.dump(cache, file, sort_keys=True, separators=(",", ":"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=("primary", "replication"))
    cli.add_argument("--calibration", action="store_true")
    args = cli.parse_args()
    read(args.group, args.calibration)
