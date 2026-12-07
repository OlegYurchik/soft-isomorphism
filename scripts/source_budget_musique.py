"""Prepare the fixed transfer sample with the same grounded extractor as HotpotQA."""

import argparse
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from hotpotqa_graph_pilot import append_jsonl, auth_key, digest_paragraph, extract_task, read_jsonl

ROOT = Path("data/evaluation/source-budget")
SOURCE = Path("data/evaluation/g3rag-author/results/Qwen3/musique.jsonl")


def selected():
    rows = read_jsonl(SOURCE)

    def key(row):
        return hashlib.sha256(("source-budget-v1|" + row["query"]).encode()).hexdigest()

    return sorted(rows, key=key)[:40]


def documents(row):
    for doc in row["retrieved_docs"][:3]:
        title, _, body = doc["content"].partition("\n")
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", body.strip()) if s]
        if sentences:
            yield digest_paragraph(title, sentences), title, sentences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    args.server_url, args.model = "https://api.duckduck.cloud", "iairlab/qwen3.8-27b"
    args.kilo_auth_provider = "itmo_lab"
    args.query_max_tokens, args.context_max_tokens, args.request_timeout = 512, 1536, 90
    ROOT.mkdir(exist_ok=True, parents=True)
    tasks = {}
    paths = {kind: ROOT / f"musique-{kind}.jsonl" for kind in ("query", "context")}
    for row in selected():
        qid = hashlib.sha256(row["query"].encode()).hexdigest()
        tasks["query", qid] = ("query", qid, row["query"], None)
        for digest, title, sentences in documents(row):
            tasks["context", digest] = ("context", digest, title, sentences)
    for kind, path in paths.items():
        for row in read_jsonl(path):
            tasks.pop((kind, row.get("id", row.get("digest"))), None)
    key = auth_key(args)
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(extract_task, args, key, task) for task in tasks.values()]
        for n, future in enumerate(as_completed(futures), 1):
            kind, row = future.result()
            append_jsonl(paths[kind], row)
            if n % 20 == 0:
                print(n, "/", len(futures), flush=True)


if __name__ == "__main__":
    main()
