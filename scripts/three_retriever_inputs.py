"""Freeze a disjoint HotpotQA sample and build one unlabelled shared graph corpus."""

import argparse
import gzip
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq
from four_retrievers import archive
from four_retrievers import load as read_archive
from hotpotqa_graph_pilot import append_jsonl, auth_key, extract_task, read_jsonl
from missing_match_inputs import doc_inputs, input_records
from source_budget_inputs import BUNDLE, FIELDS, PARQUET
from text_graph_path_split import normalized

ROOT = Path("docs/benchmarks/four-retrievers")
OUT = ROOT / "confirmation"
WORK = Path("data/evaluation/four-retrievers/confirmation")
SIZE = 800
METHODS = ("simgrag", "mgrag", "ngmrag")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def split():
    return json.loads((OUT / "split.json").read_text())["confirmation"]


def save(name, value):
    archive("confirmation/" + name, value)


def load(name):
    return read_archive("confirmation/" + name)


def freeze():
    rows = pq.read_table(PARQUET, columns=["id", "question"]).to_pylist()
    paths = [
        *Path("configs/splits").glob("hotpotqa*.json"),
        ROOT / "split.json",
        ROOT.parent / "missing-match/split.json",
        ROOT.parent / "text-graph-path/split.json",
        ROOT.parent / "text-graph-path/evidence-split.json",
        ROOT.parent / "text-graph-path/answer-confirmation/split.json",
    ]
    excluded = {i for p in paths for i in re.findall(r'"([0-9a-f]{24})"', p.read_text())}
    published = json.loads(Path("data/evaluation/four-retrievers/hotpotqa.json").read_text())
    excluded.update(r["_id"] for r in published)
    previous = {normalized(r["question"]) for r in published}
    for path in PARQUET.parent.glob("*.parquet"):
        for chunk in pq.ParquetFile(path).iter_batches(columns=["id", "question"]):
            previous.update(
                normalized(r["question"]) for r in chunk.to_pylist() if r["id"] in excluded
            )
    ids = []
    for row in sorted(rows, key=lambda r: digest("three-retrievers-confirm-v1|" + r["id"])):
        q = normalized(row["question"])
        if row["id"] not in excluded and q not in previous:
            ids.append(row["id"])
            previous.add(q)
        if len(ids) == SIZE:
            break
    assert len(set(ids)) == SIZE
    path = OUT / "split.json"
    if path.exists():
        assert split() == ids
    else:
        path.write_text(json.dumps({"confirmation": ids}, indent=2) + "\n")


def materials():
    ids = split()
    rows = input_records(set(ids))
    docs = {}
    for qid in ids:
        for key, title, sentences in doc_inputs(rows[qid]):
            docs[key] = (title, sentences)
    with gzip.open(BUNDLE, "rt") as f:
        previous = json.load(f)["facts"]
    padding = sorted(
        previous.keys() - docs.keys(), key=lambda k: digest("three-retrievers-padding-v1|" + k)
    )[: max(0, 2627 - len(docs))]
    return ids, rows, docs, previous, padding


def extract():
    ids, rows, docs, known, _ = materials()
    tasks = [("query", i, rows[i]["question"], None) for i in ids]
    tasks.extend(("context", k, t, ss) for k, (t, ss) in sorted(docs.items()) if k not in known)
    files = {k: WORK / (k + ".jsonl") for k in ("query", "context")}
    done = {(k, r.get("id", r.get("digest"))) for k, p in files.items() for r in read_jsonl(p)}
    todo = [t for t in tasks if t[:2] not in done]
    args = argparse.Namespace(
        kilo_auth_provider="itmo_lab",
        server_url="https://api.duckduck.cloud",
        model="iairlab/qwen3.8-27b",
        query_max_tokens=512,
        context_max_tokens=1536,
        request_timeout=150,
    )
    key = auth_key(args) if todo else None
    print(
        "queries",
        len(ids),
        "local paragraphs",
        len(docs),
        "total tasks",
        len(tasks),
        "remaining",
        len(todo),
        flush=True,
    )
    for attempt in range(3):
        retry = []
        with ThreadPoolExecutor(12) as pool:
            jobs = {pool.submit(extract_task, args, key, t): t for t in todo}
            for i, future in enumerate(as_completed(jobs), 1):
                try:
                    kind, row = future.result()
                except OSError:
                    retry.append(jobs[future])
                    continue
                append_jsonl(files[kind], row)
                if i % 100 == 0:
                    print("finished", attempt, i, "of", len(todo), flush=True)
        if not retry:
            break
        todo = retry
    else:
        raise RuntimeError(f"{len(todo)} transport failures, rerun to resume")
    queries = {
        r["id"]: {k: r[k] for k in ("id", "question", "graph", "valid", "usage")}
        for r in read_jsonl(files["query"])
    }
    facts = {
        r["digest"]: {
            "facts": [[e[k] for k in FIELDS] for e in r["triples"]],
            "usage": r["usage"],
            "valid": r["valid"],
        }
        for r in read_jsonl(files["context"])
    }
    assert queries.keys() == set(ids) and facts.keys() == docs.keys() - known.keys()
    save("queries", queries)
    for start in range(0, len(facts), 400):
        chunk = sorted(facts)[start : start + 400]
        save(f"facts-{start:04}", {k: facts[k] for k in chunk})


def corpus_inputs():
    sources = load("sources")
    manifest = load("documents")
    with gzip.open(BUNDLE, "rt") as stream:
        facts = json.load(stream)["facts"]
    for path in sorted(OUT.glob("facts-*.json.gz")):
        facts.update(
            {key: record["facts"] for key, record in load(path.name.split(".")[0]).items()}
        )
    docs = {}
    for key, indices in manifest.items():
        title = sources[indices[0]][0]
        sentences = []
        for position, identifier in enumerate(indices):
            article, offset, text = sources[identifier]
            assert (article, offset) == (title, position)
            sentences.append(text)
        triples = [dict(zip(FIELDS, edge, strict=True)) for edge in facts[key]]
        docs[key] = dict(digest=key, title=title, sentences=sentences, triples=triples)
    queries = load("queries")
    assert {key: row["question"] for key, row in queries.items()} == load("questions")
    return docs, queries


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "extract"))
    args = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    (freeze if args.stage == "freeze" else extract)()
