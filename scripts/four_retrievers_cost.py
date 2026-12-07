"""Measure standalone source selection on both held-out corpora and audit provider usage."""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import onnxruntime
from four_retrievers import OUT, archive, load, transfer, weights
from four_retrievers_graphs import triples
from g3rag_pair_extension import append_external
from hotpotqa_bridge_matching import MODEL, Reranker
from text_graph_path import SentenceIndex, pack
from three_retriever_inputs import corpus_inputs

GROUPS = ("simgrag", "mgrag", "ngmrag", "g3-extension")
COST = OUT / "cost"


def measure(func, *args):
    wall = time.perf_counter_ns()
    cpu = time.process_time_ns()
    result = func(*args)
    return result, dict(cpu_ns=time.process_time_ns() - cpu, wall_ns=time.perf_counter_ns() - wall)


class MeasuredIndex(SentenceIndex):
    def title_links(self):
        links, self.link_time = measure(super().title_links)
        return links


def rank_path(index, ranker, question, hits, arm, witness):
    if not hits or (witness and arm == "selected"):
        return list(hits), []
    scores = index.bm.scores(question)
    base = sorted(set(hits), key=lambda i: (-scores.get(i, 0), i))[:48]
    candidates, links = base, []
    if arm == "pair":
        _, candidates, links = index.candidates(base, scores, expand_short_pools=True)
    values = weights(ranker, index, question, sorted(candidates))
    return pack(index, values, links), links


def reader_usage(prefix, arms):
    replies = load(prefix + "-answers")
    inputs = load(prefix + "-inputs")
    result = {}
    for arm in arms:
        totals = Counter()
        for row in inputs.values():
            record = row[arm]
            if record["key"]:
                totals["final_tokens"] += replies[record["key"]]["usage"]["total_tokens"]
            totals["budget_repeats"] += len(record["discarded"])
            for key in record["discarded"] + ([record["key"]] if record["key"] else []):
                reply = replies[key]
                attempts = reply.get("attempt_usage", [reply["usage"]])
                totals["format_repeats"] += len(attempts) - 1
                for usage in attempts:
                    totals.update({k: usage[k] for k in ("prompt_tokens", "completion_tokens")})
                    totals["calls"] += 1
        result[arm] = dict(totals)
    return result


def frozen_hits(method, rows):
    if method == "g3-extension":
        return {r["qid"]: r["full"] for r in rows}
    if method == "simgrag":
        return {r["qid"]: r["witness"] for r in rows}
    docs = load("confirmation/documents")
    if method == "mgrag":
        return {r["qid"]: [i for k in r["visited"] for i in docs[k]] for r in rows}
    corpus, _ = corpus_inputs()
    evidence = defaultdict(set)
    for k, doc in corpus.items():
        for a, _, b, pos in triples(doc):
            for node in (a, b):
                evidence[node].add(docs[k][pos])
    return {r["qid"]: sorted({i for n in r["matched"] for i in evidence[n]}) for r in rows}


def run(method):
    release = method == "g3-extension"
    prefix = method if release else "confirmation/" + method
    rows = load(prefix)
    hits = frozen_hits(method, rows)
    questions = load("g3-extension-questions" if release else "confirmation/questions")
    sources = [tuple(s) for s in load("release-sources" if release else "confirmation/sources")]
    index, index_time = measure(MeasuredIndex, sources)
    assert index.keys == sources
    ranker, model_time = measure(lambda: Reranker(allow_spinning=False))
    weights(ranker, index, "Warm up the sentence encoder.", list(range(16)))
    timings = []
    for pos, row in enumerate(rows):
        qid = row["qid"]
        q = questions[qid]["question"] if release else questions[qid]
        original = hits[qid]
        measured = {}
        outputs = {}
        order = ("selected", "pair") if pos % 2 == 0 else ("pair", "selected")
        for arm in order:
            index.context_cost.cache_clear()
            (output, links), measured[arm] = measure(
                rank_path, index, ranker, q, original, arm, method == "simgrag"
            )
            outputs[arm] = output
            if release and arm == "pair":
                extended, extra = measure(
                    append_external, index, ranker, q, original, output, links
                )
                outputs["full_plus"] = extended
                measured["full_plus"] = {k: extra[k] + measured["pair"][k] for k in extra}
        if release:
            full, measured["full"] = measure(list, original)
            outputs["full"] = full
        different = [arm for arm, output in outputs.items() if output != row[arm]]
        if different:
            # The original evaluator scored a union in shared quantized MiniLM batches.
            joint = transfer(index, ranker, q, original, witness=method == "simgrag")
            for arm in ("selected", "pair"):
                assert joint[arm] == row[arm], (method, qid, arm)
            if release:
                assert (
                    append_external(index, ranker, q, original, joint["pair"], joint["edges"])
                    == row["full_plus"]
                )
        timings.append(dict(qid=qid, **measured, different=different))
        if (pos + 1) % 100 == 0:
            print(method, pos + 1, "/", len(rows), flush=True)
    arms = list(measured)
    provider_usage = reader_usage(prefix, arms)
    summary = json.loads(
        (
            OUT / ("g3-extension-summary.json" if release else "confirmation/summary.json")
        ).read_text()
    )
    reference = summary if release else summary[method]
    for arm, usage in provider_usage.items():
        assert (
            usage["prompt_tokens"] + usage["completion_tokens"] == reference["totals"][arm]["paid"]
        )
    cpu_model = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    with (MODEL / "model.onnx").open("rb") as stream:
        model_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(
        method=method,
        n=len(rows),
        environment=dict(
            cpu=cpu_model,
            affinity=sorted(os.sched_getaffinity(0)),
            python=sys.version.split()[0],
            system=platform.system(),
            onnxruntime=onnxruntime.__version__,
            minilm_sha256=model_sha,
            intra_op_threads=4,
            inter_op_threads=1,
            spinning=False,
        ),
        setup=dict(index=index_time, title_links_included=index.link_time, model=model_time),
        reader=provider_usage,
        different_from_frozen={a: sum(a in t["different"] for t in timings) for a in arms},
        times={a: {c: sum(t[a][c] for t in timings) for c in ("cpu_ns", "wall_ns")} for a in arms},
    )
    COST.mkdir(exist_ok=True)
    archive("cost/" + method + "-queries", timings)
    (COST / (method + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(method, "verified", len(timings), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("methods", nargs="+", choices=GROUPS)
    for name in cli.parse_args().methods:
        run(name)
