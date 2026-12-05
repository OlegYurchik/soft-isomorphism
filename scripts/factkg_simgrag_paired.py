"""Direct paired execution of SimGRAG in shared, text-linked DBpedia neighborhoods."""

import argparse
import hashlib
import json
import pickle
import sqlite3
import sys
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import onnxruntime as ort
from factkg_e1_pilot import bm25_incident, direct_id_variants, kg_triples, link_candidates
from factkg_simgrag_certificate import (
    KG,
    OUT,
    RELATIONS,
    WORK,
    author_module,
    chat,
    grade,
    packet_item,
    read_jsonl,
    write_jsonl,
)
from tokenizers import Tokenizer


class Nomic:
    def __init__(self):
        model = WORK / "model/model.onnx"
        with model.open("rb") as f:
            if (
                hashlib.file_digest(f, "sha256").hexdigest()
                != "347440e93b5ec979fdcf6041b72721aade7b9680c16022e2830db7115ff6fd9f"
            ):
                raise ValueError("Wrong Nomic v1 weights")
        self.tok = Tokenizer.from_file(str(WORK / "model/tokenizer.json"))
        self.tok.enable_padding()
        self.tok.enable_truncation(max_length=8192)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 6
        self.session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self.cache = {}

    def encode(self, texts):
        todo = sorted(set(texts) - self.cache.keys(), key=lambda s: (len(s), s))
        for i in range(0, len(todo), 32):
            batch = todo[i : i + 32]
            enc = self.tok.encode_batch(batch)
            tokens = np.array([r.ids for r in enc], dtype=np.int64)
            mask = np.array([r.attention_mask for r in enc], dtype=np.int64)
            args = dict(input_ids=tokens, attention_mask=mask, token_type_ids=np.zeros_like(tokens))
            outputs = self.session.run(
                None, {k.name: args[k.name] for k in self.session.get_inputs()}
            )
            hidden = outputs[0]
            if hidden.ndim == 3:
                hidden = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1)[:, None]
            hidden = (hidden / np.linalg.norm(hidden, axis=1, keepdims=True)).astype(np.float32)
            self.cache.update(zip(batch, hidden, strict=True))
        return [self.cache[t] for t in texts]


class ExactL2:
    def __init__(self, names, enc):
        self.names = sorted(names)
        self.vectors = np.array(enc.encode(self.names))

    def count(self):
        return len(self.names)

    def search(self, queries, k):
        result = []
        for q in queries:
            d = ((self.vectors - q) ** 2).sum(axis=1)
            result.append(
                [
                    dict(entity=dict(name=self.names[i]), distance=float(d[i]))
                    for i in np.argsort(d, kind="stable")[:k]
                ]
            )
        return result


def build():
    splits = ("dev", "test", "reserve")
    rows = [(s, r) for s in splits for r in read_jsonl(OUT / f"{s}-hits.jsonl")]
    rewrites = {r["id"]: r["graph"] for s in splits for r in read_jsonl(OUT / f"{s}-rewrite.jsonl")}
    with KG.open("rb") as f:
        kg = pickle.load(f)
    allowed = set(pickle.loads(RELATIONS.read_bytes()))
    db = sqlite3.connect("file:data/factkg/index/entities-fts.sqlite?mode=ro", uri=True)
    pools = []
    for split, r in rows:
        graph = rewrites[r["id"]]
        # Candidate generation gets only the author's text-derived pattern and the claim.
        labels = {x for h, _, t in graph for x in (h, t) if "UNKNOWN" not in x}
        seeds = {
            n
            for x in labels
            for n in (direct_id_variants(x, kg) + link_candidates(db, x))
            if n in kg
        }
        facts = set()
        for seed in sorted(seeds):
            incident = [f for f in kg_triples(kg, seed) if f.relation in allowed]
            for f in bm25_incident(incident, r["claim"], limit=96):
                facts.add((f.source, f.relation, f.target))
        pools.append(
            dict(
                id=r["id"],
                split=split,
                claim=r["claim"],
                graph=graph,
                seeds=sorted(seeds),
                facts=sorted(facts),
            )
        )
    db.close()
    dest = OUT / "paired-pools.jsonl"
    if dest.exists():
        by_id = {r["id"]: r for r in pools}
        for r in read_jsonl(dest):
            if json.loads(json.dumps(by_id[r["id"]])) != r:
                raise ValueError("Frozen comparison neighborhood changed")
    write_jsonl(dest, pools)


def retrieve():
    enc = Nomic()
    utils = author_module("simgrag_utils", "src/utils.py")
    answer = author_module("simgrag_answer", "prompts/answer_FactKG.py")
    config = json.loads((WORK.with_name("simgrag-author") / "configs/FactKG.json").read_text())
    pools = read_jsonl(OUT / "paired-pools.jsonl")
    path = OUT / "paired.jsonl"
    records = read_jsonl(path) if path.exists() else []
    prior = {r["id"]: r for r in records}
    for r in pools:
        if r["id"] in prior:
            if r["claim"] != prior[r["id"]]["claim"] or r["split"] != prior[r["id"]]["split"]:
                raise ValueError("Frozen paired case changed")
            continue
        kg = defaultdict(lambda: defaultdict(set))
        directed = {tuple(f) for f in r["facts"]}
        for s, p, t in directed:
            kg[s][p].add(t)
            kg[t][p].add(s)
        adjacency = {s: {p: sorted(v) for p, v in sorted(adj.items())} for s, adj in kg.items()}
        matches = []
        if adjacency and r["graph"]:
            stores = {
                "FactKG_node": ExactL2(adjacency, enc),
                "FactKG_relation": ExactL2({f[1] for f in directed}, enc),
            }
            adapters = {
                "src.utils": utils,
                "src.embedding_model": SimpleNamespace(EmbeddingModel=lambda _: enc),
                "src.vecdb": SimpleNamespace(VectorStore=stores.__getitem__),
            }
            with patch.dict(sys.modules, adapters):
                implementation = author_module("simgrag_retriever", "src/retriever.py")
                retriever = implementation.Retriever(config, adjacency)
                matches = retriever.retrieve(r["graph"], mode="greedy")["results"]
        ev = [graph for _, graph, _ in matches]
        prompt = answer.get(r["claim"], ev, shot=12)
        output, usage = chat(prompt)
        # Resolve the original DBpedia direction for evidence assessment. The reader
        # received exactly the matched triples as emitted by the author's search.
        facts = set()
        for graph in ev:
            for h, p, t in graph:
                physical = tuple(x for x in ((h, p, t), (t, p, h)) if x in directed)
                if not physical:
                    raise ValueError("Invented edge")
                facts.update(physical)
        records.append(
            dict(
                id=r["id"],
                split=r["split"],
                claim=r["claim"],
                nodes=len(kg),
                pool_edges=len(directed),
                matches=ev,
                directed_evidence=sorted(facts),
                answer=output,
                usage=usage,
            )
        )
        print(r["split"], r["id"][:8], len(kg), len(ev), flush=True)
    write_jsonl(path, records)


def judge():
    items = [
        packet_item(r["claim"], r["directed_evidence"]) for r in read_jsonl(OUT / "paired.jsonl")
    ]
    with (OUT / "paired-judge.jsonl").open("a") as out:
        grade({r["key"]: r for r in items}, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("build", "retrieve", "judge"))
    {"build": build, "retrieve": retrieve, "judge": judge}[cli.parse_args().step]()
