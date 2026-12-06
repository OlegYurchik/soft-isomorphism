"""Common HotpotQA corpus, fixed graph-path selector and author SimGRAG adapter."""

import argparse
import gzip
import json
import math
import time
from pathlib import Path

from hotpotqa_bridge_matching import Reranker
from hotpotqa_graph_pilot import append_jsonl, read_jsonl
from source_budget_inputs import restore
from text_graph_path import SentenceIndex, pack

from soft_isomorphism.hotpotqa import Sentence

OUT = Path("docs/benchmarks/four-retrievers")
WORK = Path("data/evaluation/four-retrievers")
IDS = json.loads((OUT / "split.json").read_text())["comparison"]


def archive(name, value):
    if name in {"sources", "release-sources", "confirmation/sources"}:
        # Preserve numeric sentence IDs while keeping each corpus file small enough for Git.
        parts = []
        for start in range(0, len(value), 4000):
            part = f"{name}-{start:05d}"
            archive(part, value[start : start + 4000])
            parts.append(part)
        value = {"parts": parts, "count": len(value)}
    path = OUT / (name + ".json.gz")
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as file:
        json.dump(value, file, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(path)


def load(name):
    with gzip.open(OUT / (name + ".json.gz"), "rt") as file:
        value = json.load(file)
    if name in {"sources", "release-sources", "confirmation/sources"} and isinstance(value, dict):
        sentences = [sentence for part in value["parts"] for sentence in load(part)]
        if len(sentences) != value["count"]:
            raise ValueError(f"Incomplete sentence index: {name}")
        return sentences
    return value


class Corpus:
    def __init__(self, inputs=None, ids=IDS):
        self.docs, queries = restore() if inputs is None else inputs
        self.queries = {qid: queries[qid] for qid in ids}
        self.doc_ids = sorted(self.docs)
        keys = {
            (d["title"], j, s.strip())
            for d in self.docs.values()
            for j, s in enumerate(d["sentences"])
        }
        self.index = SentenceIndex(keys)
        self.ids = {key: i for i, key in enumerate(self.index.keys)}
        self.sents = {
            k: [self.ids[(d["title"], j, s.strip())] for j, s in enumerate(d["sentences"])]
            for k, d in self.docs.items()
        }

    def dump_sources(self):
        archive("sources", self.index.keys)


def weights(ranker, index, q, ids):
    logits = ranker.score(q, [Sentence(*index.keys[i]) for i in ids])
    return {i: 1 / (1 + math.exp(-v)) for i, v in zip(ids, logits, strict=True)}


def transfer(index, ranker, question, candidates, *, witness=False):
    """Hold upstream hits fixed, compare control, expansion alone and expansion with pair bonus."""
    lexical = index.bm.scores(question)
    ordered = sorted(set(candidates), key=lambda i: (-lexical.get(i, 0), i))[:48]
    if not ordered:
        return dict(selected=[], expanded=[], pair=[], base_count=0, expanded_count=0, edges=[])
    base, extended, edges = index.candidates(ordered, lexical, expand_short_pools=True)
    ids = sorted(set(base) | set(extended))
    scores = weights(ranker, index, question, ids)
    before = {i: scores[i] for i in base}
    after = {i: scores[i] for i in extended}
    return dict(
        selected=sorted(base) if witness else pack(index, before),
        expanded=pack(index, after),
        pair=pack(index, after, edges),
        base_count=len(base),
        expanded_count=len(extended),
        edges=edges,
    )


def write_arm(name, producer, ids=IDS):
    file = WORK / (name + ".jsonl")
    file.parent.mkdir(parents=True, exist_ok=True)
    rows = {r["qid"]: r for r in read_jsonl(file)}
    for qid in ids:
        if qid in rows:
            continue
        start = time.monotonic()
        result = dict(qid=qid, **producer(qid))
        result["seconds"] = time.monotonic() - start
        append_jsonl(file, result)
        rows[qid] = result
        if len(rows) % 25 == 0:
            print(name, len(rows), flush=True)
    assert rows.keys() == set(ids)
    archive(name, [rows[qid] for qid in ids])


def main(arm):
    c = Corpus()
    if arm == "simgrag-transfer":
        raw = {r["qid"]: r for r in load("simgrag")}
        ranker = Reranker()

        def add(qid):
            row = raw[qid]
            return dict(
                **transfer(
                    c.index, ranker, c.queries[qid]["question"], row["selected"], witness=True
                ),
                status=row["status"],
            )

        write_arm("simgrag-transfer", add)
    elif arm == "ours":
        c.dump_sources()
        ranker = Reranker()

        def ours(qid):
            q = c.queries[qid]["question"]
            lexical = c.index.bm.scores(q)
            order = sorted(lexical, key=lambda i: (-lexical[i], i))
            base, expanded, edges = c.index.candidates(order, lexical)
            ids = sorted(set(base) | set(expanded))
            w = weights(ranker, c.index, q, ids)
            return dict(
                selected=pack(c.index, {i: w[i] for i in expanded}, edges),
                control=pack(c.index, {i: w[i] for i in base}),
                candidates=len(expanded),
            )

        write_arm("path", ours)
        archive("text", [dict(qid=r["qid"], selected=r["control"]) for r in load("path")])
    else:
        from source_budget_simgrag import make_retriever, retrieve_sources

        retriever, sources = make_retriever(c.docs, c.ids)

        def simgrag(qid):
            r = retrieve_sources(
                c.queries[qid], retriever, sources, c.index.blocks, c.index.tokenizer
            )
            return dict(selected=r["sources"], status=r["status"])

        write_arm("simgrag", simgrag)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=("ours", "simgrag", "simgrag-transfer"))
    main(cli.parse_args().arm)
