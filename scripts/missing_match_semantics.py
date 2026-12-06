"""Audit indispensable facts and read the reference sentences versus their extracted triples."""

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from factkg_e1_pilot import call_model
from hotpotqa_bm25_pilot import api_key
from hotpotqa_graph_pilot import append_jsonl, read_jsonl
from missing_match_inputs import OUT, WORK
from source_budget_pilot import read_one

from soft_isomorphism.hotpotqa import answer_metrics

JUDGE = (
    "You audit an English multihop question. The supplied reference sentences are source "
    "material.\n"
    "First identify the indispensable atomic facts needed to answer the question, "
    "splitting each premise\n"
    "into its own item. For each, provide an exact short quote from one numbered sentence"
    " and its ID.\n"
    "If the supplied extracted triples (including polarity and arguments) state that "
    "premise, list their\n"
    "numeric IDs. Otherwise use []. A shared name or topic, a title, an approximate date,"
    " and an overly\n"
    "broad relation do not establish the fact. Require the number, role and qualifier "
    "used by the question.\n"
    "If no source text reliably supports an indispensable premise, set "
    "text_complete=false.\n"
    "Assess independently whether the supplied QUESTION GRAPH expresses the needed "
    "conditions AND operations\n"
    "such as comparing dates, finding a shared property or following a bridge entity.\n"
    "Return only JSON: "
    '{"facts":[{"claim":"...","sid":integer,"quote":"...","tids":[integer]}],\n'
    '"text_complete":true,"query_gap":"none|operation|missing_condition|incorrect_binding'
    '|unclear",\n'
    '"reason":"one specific short sentence"}. Do not use any outside knowledge.'
)


def items():
    with gzip.open(OUT / "audit.jsonl.gz", "rt") as source:
        return [json.loads(line) for line in source]


def judge(row, key):
    public = {k: row[k] for k in ("question", "query", "sources", "facts")}
    source = {s["id"]: s["sentence"] for s in row["sources"]}
    facts = {f["id"] for f in row["facts"]}
    last = ""
    usages = []
    for _ in range(3):
        raw, usage, _ = call_model(
            "https://api.duckduck.cloud",
            JUDGE,
            json.dumps(public, ensure_ascii=False) + last,
            1200,
            model="iairlab/qwen3.8-27b",
            api_key=key,
            timeout=220,
        )
        usages.append(usage)
        try:
            a = json.loads(raw)
            if type(a["text_complete"]) is not bool or a["query_gap"] not in {
                "none",
                "operation",
                "missing_condition",
                "incorrect_binding",
                "unclear",
            }:
                raise ValueError()
            if not isinstance(a["facts"], list) or not a["facts"]:
                raise ValueError()
            for f in a["facts"]:
                if (
                    not f["claim"].strip()
                    or not f["quote"].strip()
                    or f["quote"] not in source[f["sid"]]
                ):
                    raise ValueError()
                if not isinstance(f["tids"], list) or any(t not in facts for t in f["tids"]):
                    raise ValueError()
            return dict(annotation=a, usage=usages)
        except (ValueError, TypeError, KeyError, AttributeError):
            last = (
                "\nCheck verbatim quotes, source and triple identifiers, "
                "and the prescribed JSON format."
            )
    return dict(annotation=None, usage=usages)


def measure(row, arm, key):
    q = row["question"]
    if arm == "judge":
        ans = judge(row, key)
    else:
        if arm == "text":
            passages = [f"{s['id']} | {s['title']} | {s['sentence']}\n" for s in row["sources"]]
        else:
            passages = []
            for s in row["sources"]:
                edges = [f["edge"] for f in row["facts"] if s["id"] in f["sources"]]
                rendered = [
                    " --" + e[1] + (" (negative)" if e[3] == "negative" else "") + "--> " + e[2]
                    for e in edges
                ]
                content = "; ".join(e[0] + rel for e, rel in zip(edges, rendered, strict=True))
                passages.append(f"{s['id']} | {s['title']} | {content}\n")
        ans = read_one((row["qid"] + "|" + arm, q, passages), key=key)
        ans["exact"] = max(
            answer_metrics(ans["answer"], a)["answer_em"] for a in row["reference_answers"]
        )
    return dict(qid=row["qid"], arm=arm, **ans)


def run():
    path = WORK / "semantic.jsonl"
    rows = items()
    done = {(r["qid"], r["arm"]) for r in read_jsonl(path)}
    key = api_key(argparse.Namespace(kilo_auth_provider="itmo_lab"))
    tasks = [
        (r, a) for r in rows for a in ("text", "triples", "judge") if (r["qid"], a) not in done
    ]
    for attempt in range(3):
        failed = []
        with ThreadPoolExecutor(5) as pool:
            futures = {pool.submit(measure, r, a, key): (r, a) for r, a in tasks}
            for n, f in enumerate(as_completed(futures), 1):
                try:
                    result = f.result()
                except OSError:
                    failed.append(futures[f])
                    continue
                append_jsonl(path, result)
                if n % 50 == 0:
                    print(n, len(futures), flush=True)
        if not failed:
            break
        tasks = failed
    else:
        raise RuntimeError(f"Unfinished judgements: {len(tasks)}")
    records = sorted(read_jsonl(path), key=lambda r: (r["qid"], r["arm"]))
    assert len(records) == len({(r["qid"], r["arm"]) for r in records}) == 342
    with gzip.open(OUT / "semantics.jsonl.gz", "wt") as f:
        for record in records:
            f.write(json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    run()
