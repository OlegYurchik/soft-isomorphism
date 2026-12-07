"""Exploratory paired test with soft non-anchor labels on the same questions."""

import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from hotpotqa_bm25_pilot import api_key
from hotpotqa_graph_pilot import append_jsonl, read_jsonl
from source_budget_pilot import (
    OUT,
    ROOT,
    TOKENIZER,
    citation_keys,
    dataset,
    key_for,
    read_answers,
    read_one,
    source_documents,
)
from source_budget_search import Graph, norm, search
from tokenizers import Tokenizer

from soft_isomorphism.hotpotqa import answer_metrics


def run():
    paragraphs, queries, splits, gold = dataset()
    g = Graph(paragraphs.values(), Tokenizer.from_file(str(TOKENIZER)))
    g.encoder.encode_many(
        {norm(e["relation"]) for q in queries.values() if q["valid"] for e in q["graph"]["edges"]}
    )
    docs = source_documents(g, paragraphs)
    cache = read_answers()
    cache.update({r["key"]: r for r in read_jsonl(ROOT / "wide-answers.jsonl")})
    requests = {}
    results = []
    for split in ("evaluation", "musique"):
        for qid in splits[split]:
            q = queries[qid]
            plan = g.plan(q["graph"], soft_labels=True) if q["valid"] else None
            for b in (128, 256, 512):
                pair = {}
                for method in ("post", "joint"):
                    row = search(g, plan, b, method, 64)
                    row["all_reference"] = gold[qid][1] <= citation_keys(
                        row["sources"], split, g.keys, docs
                    )
                    pair[method] = row
                    ids = row["sources"]
                    k = key_for(qid, ids)
                    if b == 256 and ids and k not in cache:
                        requests[k] = (k, q["question"], [g.blocks[i] for i in ids])
                results.append(dict(split=split, qid=qid, budget=b, pair=pair))
    print("New diagnostic reader inputs", len(requests), flush=True)
    credentials = api_key(argparse.Namespace(kilo_auth_provider="itmo_lab"))
    with ThreadPoolExecutor(5) as pool:
        for response in pool.map(lambda x: read_one(x, key=credentials), requests.values()):
            cache[response["key"]] = response
            append_jsonl(ROOT / "wide-answers.jsonl", response)
    base = {r["qid"]: r["usage"]["prompt_tokens"] for r in read_jsonl(ROOT / "empty-usage.jsonl")}
    summary = {}
    with gzip.open(OUT / "soft-labels.jsonl.gz", "wt") as f:
        for r in results:
            split, qid, b = r["split"], r["qid"], r["budget"]
            counts = summary.setdefault(split, {}).setdefault(b, Counter())
            counts["n"] += 1
            counts["changed"] += int(r["pair"]["post"]["sources"] != r["pair"]["joint"]["sources"])
            for method, row in r["pair"].items():
                counts[method + "_found"] += row["full"]
                counts[method + "_complete_sources"] += row["all_reference"]
                if b != 256:
                    continue
                ans = cache.get(key_for(qid, row["sources"]), dict(answer="", citations=[]))
                if row["sources"] and ans["usage"]["prompt_tokens"] - base[qid] > b:
                    raise ValueError(f"Reader evidence exceeds budget for {qid}")
                ok = all(type(i) is int and i in row["sources"] for i in ans["citations"])
                cites = citation_keys(
                    [i for i in ans["citations"] if type(i) is int and i in row["sources"]],
                    split,
                    g.keys,
                    docs,
                )
                em = max(answer_metrics(ans["answer"], a)["answer_em"] for a in gold[qid][0])
                row.update(em=em, joint=int(em and ok and cites == gold[qid][1]), reader=ans)
                counts[method + "_em"] += int(em)
                counts[method + "_joint"] += row["joint"]
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    (OUT / "soft-labels.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    run()
