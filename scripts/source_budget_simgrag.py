"""Secondary paired comparison with the authors' actual SimGRAG search module."""

import argparse
import gzip
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from factkg_simgrag_certificate import AUTHOR, author_module
from factkg_simgrag_paired import ExactL2, Nomic
from hotpotqa_bm25_pilot import api_key
from hotpotqa_graph_pilot import append_jsonl, read_jsonl
from source_budget_pilot import OUT, ROOT, citation_keys, dataset, key_for, read_answers, read_one
from source_budget_search import norm
from tokenizers import Tokenizer

from soft_isomorphism.hotpotqa import answer_metrics


def main():
    paragraphs, queries, splits, gold = dataset()
    texts = json.loads((ROOT / "sources.json").read_text())
    ids = {tuple(t[0]): i for i, t in enumerate(texts)}
    tok = Tokenizer.from_file(str(ROOT / "reader-tokenizer.json"))
    adj = defaultdict(lambda: defaultdict(set))
    sources = defaultdict(set)
    for doc in paragraphs.values():
        for tr in doc["triples"]:
            a, r, b = map(norm, (tr["source"], tr["relation"], tr["target"]))
            if not all((a, r, b)) or a == b:
                continue
            if tr["polarity"] != "positive":
                r = "not " + r
            i = ids[(doc["title"], tr["sent_id"], doc["sentences"][tr["sent_id"]].strip())]
            adj[a][r].add(b)
            adj[b][r].add(a)
            sources[a, r, b].add(i)
            sources[b, r, a].add(i)
    graph = {a: {r: sorted(ns) for r, ns in sorted(v.items())} for a, v in adj.items()}
    cfg = json.loads((AUTHOR / "configs/FactKG.json").read_text())
    # A timeout restricts this secondary comparison; graph operations are not charged
    # to the paired matchers' 4096-read counter.
    cfg["retriever"]["timeout"] = 15
    enc = Nomic()
    stores = {
        "FactKG_node": ExactL2(graph, enc),
        "FactKG_relation": ExactL2({r for _, r, _ in sources}, enc),
    }
    adapters = {
        "src.utils": author_module("source_budget_utils", "src/utils.py"),
        "src.embedding_model": SimpleNamespace(EmbeddingModel=lambda _: enc),
        "src.vecdb": SimpleNamespace(VectorStore=stores.__getitem__),
    }
    with patch.dict(sys.modules, adapters):
        retriever = author_module("source_budget_simgrag", "src/retriever.py").Retriever(cfg, graph)
    plans = read_jsonl(ROOT / "simgrag.jsonl")
    done = {v["qid"] for v in plans}
    for split in ("evaluation", "musique"):
        for qid in splits[split][:40]:
            if qid in done:
                continue
            query = queries[qid]
            result = []
            status = "no_query"
            begin = time.monotonic()
            if query["valid"]:
                labels = {
                    n["id"]: ("UNKNOWN " + n["id"] if n["label"] == "?" else norm(n["label"]))
                    for n in query["graph"]["nodes"]
                }
                pattern = [
                    (
                        labels[e["source"]],
                        ("" if e["polarity"] == "positive" else "not ") + norm(e["relation"]),
                        labels[e["target"]],
                    )
                    for e in query["graph"]["edges"]
                ]
                try:
                    result = retriever.retrieve(pattern, mode="greedy")["results"]
                    status = "searched"
                except Exception as exc:
                    if "time out" not in str(exc) and "No similar nodes" not in str(exc):
                        raise
                    status = str(exc)
            chosen = ()
            graphs = []
            for _, edges, _ in result:
                graphs.append(edges)
                choices = [sorted(sources[tuple(e)]) for e in edges]
                if not all(choices):
                    raise ValueError("Missing physical source")
                feasible = []
                for combination in product(*choices):
                    paid = tuple(sorted(set(combination)))
                    size = len(
                        tok.encode("".join(texts[i][1] for i in paid), add_special_tokens=False).ids
                    )
                    if size <= 256:
                        feasible.append((size, paid))
                if feasible:
                    chosen = min(feasible)[1]
                    break
            row = dict(
                split=split,
                qid=qid,
                status=status,
                sources=chosen,
                graphs=graphs,
                seconds=time.monotonic() - begin,
            )
            append_jsonl(ROOT / "simgrag.jsonl", row)
            plans.append(row)
    known = read_answers()
    known.update({r["key"]: r for r in read_jsonl(ROOT / "simgrag-answers.jsonl")})
    credentials = api_key(argparse.Namespace(kilo_auth_provider="itmo_lab"))
    tasks = []
    for r in plans:
        k = key_for(r["qid"], r["sources"])
        if r["sources"] and k not in known:
            tasks.append((k, queries[r["qid"]]["question"], [texts[i][1] for i in r["sources"]]))
    with ThreadPoolExecutor(4) as pool:
        for ans in pool.map(lambda x: read_one(x, key=credentials), tasks):
            append_jsonl(ROOT / "simgrag-answers.jsonl", ans)
            known[ans["key"]] = ans
    with gzip.open(OUT / "simgrag.jsonl.gz", "wt") as file:
        for r in plans:
            ans = known.get(key_for(r["qid"], r["sources"]), dict(answer="", citations=[]))
            valid = all(type(i) is int and i in r["sources"] for i in ans["citations"])
            cites = citation_keys(
                [i for i in ans["citations"] if type(i) is int and i in r["sources"]],
                r["split"],
                [tuple(t[0]) for t in texts],
                [t[2] for t in texts],
            )
            aliases, target = gold[r["qid"]]
            exact = max(answer_metrics(ans["answer"], a)["answer_em"] for a in aliases)
            r.update(reader=ans, em=exact, joint=int(exact and valid and cites == target))
            file.write(json.dumps(r, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
