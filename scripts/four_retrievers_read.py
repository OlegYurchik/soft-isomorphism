"""Run one budget-metered, cached QA reader for baseline and modified evidence."""

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from factkg_e1_pilot import call_model
from four_retrievers import IDS, OUT, WORK, archive, load
from hotpotqa_bm25_pilot import api_key
from hotpotqa_graph_pilot import append_jsonl, read_jsonl
from source_budget_inputs import BUNDLE
from source_budget_pilot import SYSTEM, TOKENIZER, read_one
from text_graph_path_reader import cache_key
from tokenizers import Tokenizer

METHODS = ("simgrag-transfer", "g3rag", "mgrag", "ngmrag", "g3-release")
ALL = (*METHODS, "path")
SERVER = "https://api.duckduck.cloud"


def items(name):
    if name.startswith("confirmation/"):
        return load("confirmation/questions"), load("confirmation/sources")
    if name in {"g3-release", "g3-extension"}:
        question_file = "release-questions" if name == "g3-release" else "g3-extension-questions"
        return {k: v["question"] for k, v in load(question_file).items()}, load("release-sources")
    with gzip.open(BUNDLE, "rt") as f:
        queries = json.load(f)["queries"]
    return {i: queries[i]["question"] for i in IDS}, load("sources")


def fill(tasks, cache, log, request):
    missing = {k: v for k, v in tasks.items() if k not in cache}
    credentials = api_key(argparse.Namespace(kilo_auth_provider="itmo_lab")) if missing else None
    for _ in range(3):
        if not missing:
            return
        failed = {}
        with ThreadPoolExecutor(8) as pool:
            jobs = {pool.submit(request, k, v, credentials): k for k, v in missing.items()}
            for future in as_completed(jobs):
                k = jobs[future]
                try:
                    row = future.result()
                except (OSError, ValueError):
                    failed[k] = missing[k]
                    continue
                append_jsonl(log, row)
                cache[k] = row
        missing = failed
    if missing:
        raise RuntimeError(f"Unfinished reader requests: {len(missing)} (rerun to resume)")


def empty_prompt(k, question, auth):
    _, usage, _ = call_model(
        SERVER,
        SYSTEM,
        question + "\nSources:\n",
        1,
        model="iairlab/qwen3.8-27b",
        api_key=auth,
        timeout=90,
    )
    return dict(key=k, usage=usage)


def calibration_file(name):
    if name.startswith("confirmation/"):
        return "confirmation/empty"
    return {"g3-release": "empty-release", "g3-extension": "empty-g3-extension"}.get(
        name, "empty-common"
    )


def calibrate(name):
    q, _ = items(name)
    log = WORK / "new-calibrations.jsonl"
    with gzip.open(OUT.parent / "source-budget" / "empty-usage.jsonl.gz", "rt") as f:
        cache = {r["qid"]: dict(key=r["qid"], usage=r["usage"]) for r in map(json.loads, f)}
    cache.update({r["key"]: r for r in read_jsonl(log)})
    fill(q, cache, log, empty_prompt)
    archive(
        calibration_file(name),
        {k: cache[k]["usage"] for k in q},
    )


def read_group(name):
    questions, keys = items(name)
    blocks = [f"{i} | {t} | {s}\n" for i, (t, _, s) in enumerate(keys)]
    rows = load(name)
    assert {r["qid"] for r in rows} == questions.keys()
    empty = load(calibration_file(name))
    comparisons = ("selected", "control") if name == "path" else ("selected", "expanded", "pair")
    if name == "g3-release":
        comparisons += ("full",)
    if name == "g3-extension":
        comparisons = ("selected", "pair", "full", "full_plus")
    state = {r["qid"]: {a: dict(ids=list(r[a]), discarded=[]) for a in comparisons} for r in rows}
    tok = Tokenizer.from_file(str(TOKENIZER))
    log = WORK / "all-answers.jsonl"
    cache = {r["key"]: r for r in read_jsonl(log)}

    def request(k, task, auth):
        q, bs = task
        return read_one((k, q, bs), key=auth, record_invalid=True)

    while True:
        tasks = {}
        for qid, arms in state.items():
            for record in arms.values():
                ids = record["ids"]
                if ids:
                    selected = [blocks[i] for i in ids]
                    k = cache_key(questions[qid], selected)
                    record["key"] = k
                    tasks[k] = (questions[qid], selected)
                else:
                    record["key"] = None
        fill(tasks, cache, log, request)
        changed = False
        for qid, arms in state.items():
            for arm, record in arms.items():
                k = record["key"]
                if not k or arm in {"full", "full_plus"}:
                    continue
                excess = cache[k]["usage"]["prompt_tokens"] - empty[qid]["prompt_tokens"] - 256
                if excess <= 0:
                    continue
                ids = record["ids"]
                sizes = {i: len(tok.encode(blocks[i], add_special_tokens=False).ids) for i in ids}
                fit = [i for i in ids if sizes[i] >= excess]
                remove = (
                    min(fit, key=lambda i: (sizes[i], i))
                    if fit
                    else max(ids, key=lambda i: (sizes[i], -i))
                )
                record["discarded"].append(k)
                ids.remove(remove)
                changed = True
        if not changed:
            break
    archive(name + "-inputs", state)
    required = {
        k
        for arms in state.values()
        for r in arms.values()
        for k in [r["key"], *r["discarded"]]
        if k
    }
    archive(name + "-answers", {k: cache[k] for k in sorted(required)})
    print(name, len(state), len(required), "unique measured inputs", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=(*ALL, "g3-extension"))
    cli.add_argument("--calibrate", action="store_true")
    args = cli.parse_args()
    if args.calibrate:
        calibrate(args.group)
    else:
        read_group(args.group)
