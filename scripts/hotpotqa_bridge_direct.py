"""Descriptive higher-input-budget comparator: Qwen selects five numbered sentences directly."""

import argparse
import hashlib
import json
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict

from factkg_e1_pilot import call_model
from hotpotqa_bridge_split import RUNS, dataset
from hotpotqa_graph_pilot import append_jsonl, auth_key, read_jsonl
from hotpotqa_relation_holdout import read_plans
from hotpotqa_two_object_pilot import digest

from soft_isomorphism.hotpotqa import answer_metrics, bm25_sentences, supporting_metrics

PROMPT = (
    "Select five evidence sentences for the question from these numbered article sentences. "
    "Consider both steps of the reasoning chain. Return the ordered five best distinct integer "
    'sentence IDs as JSON {"ids":[1,2,3,4,5]}. Do not answer the question.'
)


def run(args):
    examples, gold = dataset(args.attempt, args.group)
    args.out_dir = RUNS / str(args.attempt) / args.group / "direct"
    args.out_dir.mkdir(exist_ok=True)
    path = args.out_dir / "selection.jsonl"
    cached = {r["key"]: r for r in read_jsonl(path)}
    keys, work = {}, {}
    for e in examples:
        paragraphs = {}
        for i, s in enumerate(e.sentences, 1):
            paragraphs.setdefault(s.title, []).append([i, s.text])
        user = json.dumps(dict(question=e.question, articles=paragraphs), ensure_ascii=False)
        k = hashlib.sha256(json.dumps([args.model, PROMPT, user, 128]).encode()).hexdigest()
        keys[e.id] = k
        if k not in cached:
            work[k] = (e, user)
    if work and not args.fetch:
        raise ValueError(f"{len(work)} missing direct selections")
    if work:
        token = auth_key(args)

        def select(k):
            e, user = work[k]
            for i in range(3):
                try:
                    raw, usage, seconds = call_model(
                        args.server_url,
                        PROMPT,
                        user,
                        128,
                        model=args.model,
                        api_key=token,
                        json_mode="object",
                        timeout=args.request_timeout,
                    )
                    break
                except (ConnectionError, TimeoutError, urllib.error.URLError) as exc:
                    if i == 2 or (
                        isinstance(exc, urllib.error.HTTPError)
                        and exc.code < 500
                        and exc.code != 429
                    ):
                        raise
                    time.sleep(2**i)
            try:
                chosen = json.loads(raw)["ids"]
                if (
                    not isinstance(chosen, list)
                    or len(chosen) != 5
                    or any(type(i) is not int or not 1 <= i <= len(e.sentences) for i in chosen)
                    or len(set(chosen)) != 5
                ):
                    raise ValueError("Invalid five IDs")
                valid = True
            except (TypeError, KeyError, ValueError):
                chosen = [e.sentences.index(s) + 1 for s, _ in bm25_sentences(e, 5)]
                valid = False
            return dict(id=e.id, key=k, chosen=chosen, valid=valid, usage=usage, seconds=seconds)

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            jobs = [executor.submit(select, k) for k in work]
            try:
                for f in as_completed(jobs):
                    r = f.result()
                    append_jsonl(path, r)
                    cached[r["key"]] = r
            finally:
                for f in jobs:
                    f.cancel()
    plans = []
    for e in examples:
        chosen = cached[keys[e.id]]["chosen"]
        plans.append(
            dict(
                id=e.id,
                question=e.question,
                arms={"direct": [asdict(e.sentences[i - 1]) for i in chosen]},
            )
        )
    predictions = read_plans(args, plans)
    rows = []
    for r in plans:
        ev = r["arms"]["direct"]
        found = {(s["title"], s["sent_id"]) for s in ev}
        label = gold[r["id"]]
        titles = {t for t, _ in label.supporting_facts}
        guess = predictions[digest(r["id"], r["question"], ev, args.model)]
        selection = cached[keys[r["id"]]]
        rows.append(
            dict(
                id=r["id"],
                both=int(
                    len(titles) == 2 and {t for t, _ in found & label.supporting_facts} == titles
                ),
                support_f1=supporting_metrics(found, label.supporting_facts)["support_f1"],
                **answer_metrics(guess["answer"], label.answer),
                tokens=guess["usage"]["total_tokens"],
                selection_tokens=selection["usage"]["total_tokens"],
                valid=selection["valid"],
            )
        )
    (args.out_dir / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("confirmation", "replication"), required=True)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fetch", action="store_true")
    parser.set_defaults(
        model="iairlab/qwen3.8-27b",
        server_url="https://api.duckduck.cloud",
        kilo_auth_provider="itmo_lab",
        reader_max_tokens=128,
        request_timeout=55,
    )
    run(parser.parse_args())
