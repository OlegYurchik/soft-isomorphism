"""Measure identical QA requests once and keep the provider's source-budget calibration."""

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from factkg_e1_pilot import call_model
from hotpotqa_bm25_pilot import api_key
from hotpotqa_graph_pilot import append_jsonl, read_jsonl
from missing_match_inputs import fingerprint, input_records
from source_budget_pilot import SYSTEM, TOKENIZER, read_one
from text_graph_path import BUDGET
from text_graph_path_split import CONFIRM_GROUPS, WORK, output_dir, split_path
from tokenizers import Tokenizer


def read_gzip(path):
    with gzip.open(path, "rt") as file:
        return json.load(file)


def cache_key(question, blocks):
    return fingerprint(question + "\nSources:\n" + "".join(blocks))


def metered_contexts(group, plan, predictions, empty, fetch=False):
    """Apply a method-blind last budget check, preserving billed inputs for replay."""
    path = output_dir(group) / f"{group}-budget.json.gz"
    corrections = read_gzip(path) if path.exists() else {}
    predictions.update(corrections)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    credentials = None
    for row in plan["rows"]:
        for arm in row["arms"].values():
            ids = list(arm["selected"])
            superseded = []
            while ids:
                blocks = [plan["sources"][str(i)] for i in ids]
                key = cache_key(row["question"], blocks)
                if key not in predictions:
                    if not fetch:
                        raise ValueError(f"Missing measured context; run the reader for {group}")
                    if credentials is None:
                        credentials = api_key(argparse.Namespace(kilo_auth_provider="itmo_lab"))
                    pred = read_one(
                        (key, row["question"], blocks), key=credentials, record_invalid=True
                    )
                    predictions[key] = corrections[key] = pred
                    with gzip.open(path, "wt") as file:
                        json.dump(corrections, file, sort_keys=True, separators=(",", ":"))
                excess = (
                    predictions[key]["usage"]["prompt_tokens"]
                    - empty[row["qid"]]["usage"]["prompt_tokens"]
                    - BUDGET
                )
                if excess <= 0:
                    break
                superseded.append(key)
                sizes = {
                    i: len(tokenizer.encode(b, add_special_tokens=False).ids)
                    for i, b in zip(ids, blocks, strict=True)
                }
                sufficient = [i for i in ids if sizes[i] >= excess]
                remove = (
                    min(sufficient, key=lambda i: (sizes[i], i))
                    if sufficient
                    else max(ids, key=lambda i: (sizes[i], -i))
                )
                ids.remove(remove)
            if not ids:
                raise ValueError(f"Cannot fit even one source for {row['qid']}")
            arm.update(selected=ids, superseded=superseded)


def read(group, calibration, workers=6):
    WORK.mkdir(parents=True, exist_ok=True)
    ids = json.loads(split_path(group).read_text())[group]
    kind = "empty" if calibration else "reader"
    path = WORK / f"{group}-{kind}.jsonl"
    archive = output_dir(group) / f"{group}-{kind}.json.gz"
    cache = read_gzip(archive) if archive.exists() else {}
    cache.update({r["key"]: r for r in read_jsonl(path)})
    tasks = {}
    if calibration:
        for i, row in input_records(ids).items():
            tasks[i] = (i, row["question"], None)
    else:
        plan = read_gzip(output_dir(group) / f"{group}-retrieval.json.gz")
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
        with ThreadPoolExecutor(workers) as pool:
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
    if not calibration:
        empty = read_gzip(output_dir(group) / f"{group}-empty.json.gz")
        metered_contexts(group, plan, cache, empty, fetch=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=("primary", "replication", *CONFIRM_GROUPS))
    cli.add_argument("--calibration", action="store_true")
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    read(args.group, args.calibration, args.workers)
