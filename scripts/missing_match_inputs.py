"""Freeze an unseen HotpotQA sample and ground its shared index without answer labels."""

import argparse
import gzip
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq
from hotpotqa_graph_pilot import append_jsonl, auth_key, digest_paragraph, extract_task, read_jsonl
from source_budget_inputs import BUNDLE, FIELDS, PARQUET
from source_budget_musique import SOURCE

from soft_isomorphism.hotpotqa import HotpotInput, Sentence, bm25_sentences

OUT = Path("docs/benchmarks/missing-match")
WORK = Path("data/evaluation/missing-match")


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def inventory():
    excluded = set()
    for path in Path("configs/splits").glob("*.json"):
        excluded.update(re.findall(r'"([0-9a-f]{24})"', path.read_text()))
    old_questions = {
        r["query"].strip().casefold() for r in read_jsonl(SOURCE.with_name("hotpotqa.jsonl"))
    }
    queries = pq.read_table(PARQUET, columns=["id", "question"]).to_pylist()
    available = [
        r
        for r in queries
        if r["id"] not in excluded and r["question"].strip().casefold() not in old_questions
    ]
    ordered = sorted(available, key=lambda r: fingerprint("missing-match-v1|" + r["id"]))
    return [r["id"] for r in ordered[:100]]


def input_records(ids):
    result = {}
    for batch in pq.ParquetFile(PARQUET).iter_batches(
        batch_size=400, columns=["id", "question", "context"]
    ):
        for row in batch.to_pylist():
            if row["id"] in ids:
                result[row["id"]] = row
    return result


def doc_inputs(row):
    ctx = dict(zip(row["context"]["title"], row["context"]["sentences"], strict=True))
    sentences = tuple(Sentence(t, i, s) for t, ss in ctx.items() for i, s in enumerate(ss))
    example = HotpotInput(row["id"], row["question"], sentences)
    ranked = bm25_sentences(example, len(sentences))
    for title in list(dict.fromkeys(s.title for s, _ in ranked))[:3]:
        yield digest_paragraph(title, ctx[title]), title, ctx[title]


def sentence_indexes(paragraphs):
    raw = set()
    retained = set()
    for doc in paragraphs.values():
        sentences = [(doc["title"], i, s.strip()) for i, s in enumerate(doc["sentences"])]
        raw.update(sentences)
        retained.update(sentences[e["sent_id"]] for e in doc["triples"])
    return raw, retained


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    ids = inventory()
    (OUT / "split.json").write_text(json.dumps({"holdout": ids}, indent=2) + "\n")
    with gzip.open(BUNDLE, "rt") as file:
        existing = json.load(file)["facts"]
    rows = input_records(ids)
    tasks = {}
    for qid in ids:
        tasks["query", qid] = ("query", qid, rows[qid]["question"], None)
        for digest, title, sentences in doc_inputs(rows[qid]):
            if digest not in existing:
                tasks["context", digest] = ("context", digest, title, sentences)
    args = argparse.Namespace(
        server_url="https://api.duckduck.cloud",
        model="iairlab/qwen3.8-27b",
        kilo_auth_provider="itmo_lab",
        query_max_tokens=512,
        context_max_tokens=1536,
        request_timeout=240,
    )
    paths = {kind: WORK / f"{kind}.jsonl" for kind in ("query", "context")}
    for kind, path in paths.items():
        for r in read_jsonl(path):
            tasks.pop((kind, r.get("id", r.get("digest"))), None)
    key = auth_key(args) if tasks else None
    for attempt in range(3):
        failed = {}
        with ThreadPoolExecutor(6) as pool:
            futures = {pool.submit(extract_task, args, key, task): task for task in tasks.values()}
            for n, f in enumerate(as_completed(futures), 1):
                task = futures[f]
                try:
                    kind, row = f.result()
                except OSError:
                    failed[task[:2]] = task
                    continue
                append_jsonl(paths[kind], row)
                if n % 50 == 0:
                    print(n, len(futures), flush=True)
        if not failed:
            break
        tasks = failed
    else:
        raise RuntimeError(f"Unfinished extractions: {len(tasks)}")
    queries = {
        r["id"]: {k: r[k] for k in ("id", "question", "graph", "valid")}
        for r in read_jsonl(paths["query"])
    }
    contexts = {
        r["digest"]: [[e[k] for k in FIELDS] for e in r["triples"]]
        for r in read_jsonl(paths["context"])
    }
    assert set(queries) == set(ids)
    assert set(contexts) == {
        d for item in rows.values() for d, _, _ in doc_inputs(item) if d not in existing
    }
    with gzip.open(OUT / "holdout-graphs.json.gz", "wt") as file:
        json.dump({"queries": queries, "facts": contexts}, file, separators=(",", ":"))


def restore_new():
    ids = json.loads((OUT / "split.json").read_text())["holdout"]
    with gzip.open(OUT / "holdout-graphs.json.gz", "rt") as f:
        bundle = json.load(f)
    facts = bundle["facts"]
    docs = {}
    for row in input_records(ids).values():
        for digest, title, ss in doc_inputs(row):
            if digest in facts and digest not in docs:
                docs[digest] = dict(
                    digest=digest,
                    title=title,
                    sentences=ss,
                    triples=[dict(zip(FIELDS, e, strict=True)) for e in facts[digest]],
                )
    assert docs.keys() == facts.keys()
    return docs, bundle["queries"]


if __name__ == "__main__":
    prepare()
