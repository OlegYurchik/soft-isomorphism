"""Reproduce the paired HotpotQA and MuSiQue evidence-budget experiment."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np
from factkg_e1_pilot import call_model
from hotpotqa_bm25_pilot import api_key
from hotpotqa_graph_pilot import append_jsonl, digest_paragraph, read_jsonl
from source_budget_musique import ROOT, documents, selected
from source_budget_search import Graph, search
from tokenizers import Tokenizer

from soft_isomorphism.hotpotqa import answer_metrics, load_hotpot_split, supporting_metrics

OUT = Path("docs/benchmarks/source-budget")
HP = Path("data/evaluation")
METHODS = ("post", "joint", "no_bound")
SYSTEM = (
    "Use only the supplied numbered source sentences. Return JSON "
    '{"answer":"short answer","citations":[integer source IDs]}. '
    "Cite only the sentences needed. If insufficient, return an empty answer and empty citations."
)
TOKENIZER = ROOT / "reader-tokenizer.json"


def dataset():
    from source_budget_inputs import restore

    paragraphs, questions = restore()
    splits = {}
    gold = {}
    for name in ("development", "evaluation"):
        inputs, annotations = load_hotpot_split(
            Path("data/hotpotqa/validation.parquet"), Path("configs/splits/hotpotqa-e1.json"), name
        )
        splits[name] = [x.id for x in inputs]
        for x in inputs:
            ref = annotations[x.id]
            targets = {
                (s.title, s.sent_id, s.text.strip())
                for s in x.sentences
                if (s.title, s.sent_id) in ref.supporting_facts
            }
            gold[x.id] = ([ref.answer], targets)
    splits["musique"] = []
    for row in selected():
        qid = hashlib.sha256(row["query"].encode()).hexdigest()
        splits["musique"].append(qid)
        gold[qid] = (row["gold_answers"], set(map(doc_digest, row["gold_docs"])))
    ids = set(questions)
    assert all(q in ids for qs in splits.values() for q in qs)
    return paragraphs, questions, splits, gold


def doc_digest(doc):
    title, _, body = doc.partition("\n")
    return digest_paragraph(title, [s for s in re.split(r"(?<=[.!?])\s+", body.strip()) if s])


def citation_keys(ids, split, keys, doc_ids):
    if split == "musique":
        return {doc_ids[i] for i in ids}
    return {keys[i] for i in ids}


def source_documents(g, ps):
    doc_ids = {}
    mu_digests = {d for row in selected() for d, _, _ in documents(row)}
    for digest, doc in sorted(ps.items(), key=lambda x: (x[0] in mu_digests, x[0])):
        for j, s in enumerate(doc["sentences"]):
            i = g.texts.get((doc["title"], j, s.strip()))
            if i is not None:
                doc_ids[i] = digest
    return doc_ids


class BM25:
    def __init__(self, keys):
        self.post = defaultdict(list)
        counts = [Counter(re.findall(r"[a-z0-9]+", (t + " " + s).lower())) for t, _, s in keys]
        lengths = [sum(c.values()) for c in counts]
        avg = sum(lengths) / len(lengths)
        for i, c in enumerate(counts):
            for word, tf in c.items():
                self.post[word].append(
                    (i, tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * lengths[i] / avg)))
                )
        self.n = len(keys)

    def scores(self, question):
        scores = Counter()
        for word, n in Counter(re.findall(r"[a-z0-9]+", question.lower())).items():
            posting = self.post.get(word, [])
            idf = math.log((self.n + 1) / (len(posting) + 0.5))
            for i, tf in posting:
                scores[i] += n * idf * tf
        return scores

    def retrieve(self, question, g, budget):
        scores = self.scores(question)
        ids = []
        for i in sorted(scores, key=lambda i: (-scores[i], i)):
            if sum(g.costs[j] for j in ids) + g.costs[i] <= budget:
                ids.append(i)
            if budget - sum(g.costs[j] for j in ids) < 5:
                break
        ids = sorted(ids)
        return dict(sources=ids, cost=g.context_cost(tuple(ids)), full=bool(ids), work={})


def prepare():
    ps, questions, splits, gold = dataset()
    started = time.perf_counter()
    g = Graph(ps.values(), Tokenizer.from_file(str(TOKENIZER)))
    bm = BM25(g.keys)
    doc_ids = source_documents(g, ps)
    prep = time.perf_counter() - started
    from source_budget_search import norm

    g.encoder.encode_many(
        {
            norm(e["relation"])
            for row in questions.values()
            if row["valid"]
            for e in row["graph"]["edges"]
        }
    )
    plans = {}
    for qid, row in questions.items():
        plans[qid] = g.plan(row["graph"]) if row["valid"] else None
    meta = dict(
        nodes=len(g.nodes),
        edges=len(g.edges),
        paragraphs=len(ps),
        sources=len(g.keys),
        predicates=len(g.predicates),
        index_seconds=prep,
        plan_seconds=time.perf_counter() - started - prep,
        total_source_tokens=sum(g.costs),
        tokenizer_sha256=hashlib.sha256(TOKENIZER.read_bytes()).hexdigest(),
    )
    (ROOT / "sources.json").write_text(
        json.dumps(
            list(zip(g.keys, g.blocks, [doc_ids[i] for i in range(len(g.keys))])),
            ensure_ascii=False,
        )
    )
    scores = Counter()
    for qid in splits["development"]:
        for k in (1, 4, 16, 64):
            row = search(g, plans[qid], 256, "post", k)
            scores[k] += int(
                gold[qid][1] <= citation_keys(row["sources"], "development", g.keys, doc_ids)
            )
    k = max(scores, key=lambda n: (scores[n], n))
    meta.update(
        k=k,
        development_full=scores,
        plans={s: sum(plans[i] is not None for i in ids) for s, ids in splits.items()},
        valid_graphs={s: sum(questions[i]["valid"] for i in ids) for s, ids in splits.items()},
    )
    with gzip.open(OUT / "retrieval.jsonl.gz", "wt") as stream:
        for split in ("evaluation", "musique"):
            for qid in splits[split]:
                for budget in (128, 256, 512):
                    for mode in (*METHODS, *(("bm25",) if budget == 256 else ())):
                        t = time.perf_counter_ns()
                        if mode == "bm25":
                            row = bm.retrieve(questions[qid]["question"], g, budget)
                        else:
                            row = search(g, plans[qid], budget, mode, k)
                        elapsed = (time.perf_counter_ns() - t) / 1e6
                        # Only the evaluator sees labels.
                        ref = gold[qid][1]
                        shown = citation_keys(row["sources"], split, g.keys, doc_ids)
                        row.update(
                            split=split,
                            qid=qid,
                            budget=budget,
                            method=mode,
                            ms=round(elapsed, 4),
                            support_complete=ref <= shown,
                            support_exact=ref == shown,
                            support_f1=supporting_metrics(shown, ref)["support_f1"],
                        )
                        stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    (OUT / "index.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta, flush=True)


def get_inputs():
    texts = json.loads((ROOT / "sources.json").read_text())
    rows = [json.loads(line) for line in gzip.open(OUT / "retrieval.jsonl.gz", "rt")]
    _, questions, _, gold = dataset()
    return texts, rows, questions, gold


def key_for(qid, sources):
    return qid + "|" + ",".join(map(str, sources))


def archived_rows(name):
    public = OUT / (name + ".jsonl.gz")
    with gzip.open(public, "rt") as file:
        return [json.loads(line) for line in file]


def read_answers():
    local = ROOT / "answers.jsonl"
    rows = (
        read_jsonl(local)
        if local.exists()
        else (archived_rows("reader") if (OUT / "reader.jsonl.gz").exists() else [])
    )
    return {r["key"]: r for r in rows}


def read_one(task, *, key, record_invalid=False):
    cachekey, question, blocks = task
    user = question + "\nSources:\n" + "".join(blocks)
    usages = []
    for attempt in range(3):
        raw = None
        try:
            raw, usage, seconds = call_model(
                "https://api.duckduck.cloud",
                SYSTEM,
                user,
                160,
                model="iairlab/qwen3.8-27b",
                api_key=key,
                timeout=60,
            )
            usages.append(usage)
            obj = json.loads(raw)
            if (
                not isinstance(obj, dict)
                or not isinstance(obj.get("answer"), str)
                or not isinstance(obj.get("citations"), list)
            ):
                raise ValueError("Invalid answer format")
            result = dict(
                key=cachekey,
                answer=obj["answer"].strip(),
                citations=obj["citations"],
                usage=usage,
                seconds=seconds,
            )
            if record_invalid and len(usages) > 1:
                result["attempt_usage"] = usages
            return result
        except (OSError, ValueError) as exc:
            if attempt == 2:
                if record_invalid and isinstance(exc, ValueError) and raw is not None:
                    return dict(
                        key=cachekey,
                        answer="",
                        citations=[],
                        usage=usage,
                        seconds=seconds,
                        format_error=type(exc).__name__,
                        raw=raw,
                        attempt_usage=usages,
                    )
                raise
            time.sleep(2**attempt)


def read():
    texts, rows, qs, _ = get_inputs()
    cache = read_answers()
    requests = {}
    for r in rows:
        key = key_for(r["qid"], r["sources"])
        if r["budget"] == 256 and r["sources"] and key not in cache:
            requests[key] = (key, qs[r["qid"]]["question"], [texts[i][1] for i in r["sources"]])
    credentials = api_key(argparse.Namespace(kilo_auth_provider="itmo_lab"))
    print("New reader inputs:", len(requests), flush=True)
    with ThreadPoolExecutor(5) as pool:
        futures = [pool.submit(partial(read_one, key=credentials), t) for t in requests.values()]
        for n, f in enumerate(as_completed(futures), 1):
            append_jsonl(ROOT / "answers.jsonl", f.result())
            if n % 60 == 0:
                print(n, flush=True)


def score():
    texts, rows, qs, gold = get_inputs()
    answers = read_answers()
    empty_usage = {r["qid"]: r["usage"] for r in archived_rows("empty-usage")}
    measured = {}
    groups = defaultdict(list)
    per_q = defaultdict(dict)
    sent_keys = [tuple(t[0]) for t in texts]
    docs = [t[2] for t in texts]
    calibrated = []
    tok = Tokenizer.from_file(str(TOKENIZER))

    def size(text):
        return len(tok.encode(text, add_special_tokens=False).ids)

    for r in rows:
        ids = r["sources"]
        if r["budget"] == 256:
            cachekey = key_for(r["qid"], ids)
            prediction = answers[cachekey] if ids else dict(answer="", citations=[])
            citations = prediction["citations"]
            valid = all(type(i) is int and i in ids for i in citations)
            shown = citation_keys(
                [i for i in citations if type(i) is int and i in ids], r["split"], sent_keys, docs
            )
            aliases, target = gold[r["qid"]]
            metrics = [answer_metrics(prediction["answer"], a) for a in aliases]
            em = max(a["answer_em"] for a in metrics)
            r.update(
                em=em,
                f1=max(a["answer_f1"] for a in metrics),
                joint=int(valid and em and shown == target),
                citation_f1=supporting_metrics(shown, target)["support_f1"],
                unsupported=int(bool(prediction["answer"]) and not r["support_complete"]),
            )
            if ids:
                pre = qs[r["qid"]]["question"] + "\nSources:\n"
                if empty_usage:
                    actual = (
                        prediction["usage"]["prompt_tokens"]
                        - empty_usage[r["qid"]]["prompt_tokens"]
                    )
                    if actual > r["budget"]:
                        raise ValueError(f"Evidence over budget: {cachekey}: {actual}")
                    measured[cachekey] = actual - r["cost"]
                calibrated.append(
                    (
                        cachekey,
                        prediction["usage"]["prompt_tokens"] - size(SYSTEM) - size(pre) - r["cost"],
                    )
                )
            per_q[r["split"], r["qid"]][r["method"]] = r
        groups[r["split"], r["budget"], r["method"]].append(r)
    result = {}
    for (split, budget, method), values in groups.items():
        rec = {
            key: round(sum(r[key] for r in values), 4)
            for key in ("full", "support_complete", "support_exact", "support_f1", "cost")
        }
        if budget == 256:
            rec.update(
                {
                    key: round(sum(r[key] for r in values), 4)
                    for key in ("em", "f1", "joint", "citation_f1", "unsupported")
                }
            )
        rec.update(
            n=len(values),
            ms_p95=round(float(np.percentile([r["ms"] for r in values], 95)), 3),
            work={
                key: sum(r["work"].get(key, 0) for r in values)
                for key in ("edges", "sources", "bound_keys", "pruned", "edges_cap", "sources_cap")
            },
        )
        result.setdefault(split, {}).setdefault(budget, {})[method] = rec
    for split in ("evaluation", "musique"):
        pairs = [(d["post"], d["joint"]) for (s, _), d in per_q.items() if s == split]
        diff = np.array([b["joint"] - a["joint"] for a, b in pairs])
        boots = np.random.default_rng(20261206).choice(diff, (10000, len(diff))).mean(axis=1)
        result[split]["paired"] = dict(
            changed=sum(a["sources"] != b["sources"] for a, b in pairs),
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            bootstrap95=np.percentile(boots, [2.5, 97.5]).tolist(),
        )
    result["reader"] = dict(
        calls=len(answers),
        evidence_cost_deviations=Counter(measured.values()),
        accounting_calls=len(empty_usage),
        accounting_tokens=sum(v["total_tokens"] for v in empty_usage.values()),
        prompt_tokens=sum(x["usage"]["prompt_tokens"] for x in answers.values()),
        completion_tokens=sum(x["usage"]["completion_tokens"] for x in answers.values()),
        wrapper_offsets=Counter(dict(calibrated).values()),
    )
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with gzip.open(OUT / "reader.jsonl.gz", "wt") as f:
        for row in sorted(answers.values(), key=lambda r: r["key"]):
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(json.dumps({s: result[s]["paired"] for s in ("evaluation", "musique")}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("prepare", "read", "score"))
    step = cli.parse_args().step
    {"prepare": prepare, "read": read, "score": score}[step]()
