"""Text-only retrieval adapters for G³RAG, MGRAG and the NGM-RAG LightGCN equations."""

import argparse
import ast
import hashlib
import logging
import sqlite3
import sys
from collections import defaultdict
from functools import partial
from pathlib import Path

import networkx as nx
import numpy as np
import onnxruntime as ort
from four_retrievers import WORK, Corpus, transfer, write_arm
from hotpotqa_bridge_matching import Reranker
from source_budget_pilot import BM25
from source_budget_search import norm
from tokenizers import Tokenizer

BGE = Path("data/models/external-bge-small")
MGRAG = Path("data/evaluation/mgrag-author")
G3 = Path("data/evaluation/g3rag-author")

G3_HASH = "3062dcb99d6b0be20f3c92a8e6569e8e6ae92b4e7cc105df16515b4f97f8d14b"
MG_HASH = "d9af68d9d446190f03edecd813c775395f016a00714a55fe6d5da2e956748e8e"
UTILS_HASH = "708e1e84be959b17535d585129a3095f7f0399433d3df2bdb655c847a321cc4f"


def checked_file(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected revision of {path}")
    return path


class Encoder:
    """CLS pooling and L2 normalization of a frozen English BGE checkpoint."""

    def __init__(self):
        model = checked_file(
            BGE / "model.onnx", "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4"
        )
        tokenizer = checked_file(
            BGE / "tokenizer.json",
            "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        )
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3
        self.session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self.db = sqlite3.connect(WORK / "bge-v1.sqlite", timeout=120)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS embeddings(text PRIMARY KEY, vec BLOB NOT NULL)"
        )
        self.cache = {
            k: np.frombuffer(v, np.float32)
            for k, v in self.db.execute("SELECT text,vec FROM embeddings")
        }

    def encode(self, texts):
        todo = sorted(set(texts) - self.cache.keys(), key=lambda s: (len(s), s))
        for i in range(0, len(todo), 24):
            batch = todo[i : i + 24]
            encoded = self.tokenizer.encode_batch(batch)
            tokens = np.array([e.ids for e in encoded], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            inputs = dict(
                input_ids=tokens, attention_mask=mask, token_type_ids=np.zeros_like(tokens)
            )
            hidden = self.session.run(
                None, {k.name: inputs[k.name] for k in self.session.get_inputs()}
            )[0]
            cls = hidden[:, 0, :]
            vectors = cls / np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-12)
            self.cache.update(zip(batch, vectors, strict=True))
            with self.db:
                self.db.executemany(
                    "INSERT OR IGNORE INTO embeddings VALUES (?,?)",
                    [(k, v.tobytes()) for k, v in zip(batch, vectors, strict=True)],
                )
        return np.array([self.cache[t] for t in texts])

    def embed_query(self, query):
        return self.encode([query])[0]


def triples(doc):
    for edge in doc["triples"]:
        a, r, b = [norm(edge[k]) for k in ("source", "relation", "target")]
        if a and b and r and a != b:
            yield a, r if edge["polarity"] == "positive" else "not " + r, b, edge["sent_id"]


def query_structure(row):
    nodes = {n["id"]: norm(n["label"]) or "?" for n in row["graph"]["nodes"]}
    edges = [
        (
            e["source"],
            ("" if e["polarity"] == "positive" else "not ") + norm(e["relation"]),
            e["target"],
        )
        for e in row["graph"]["edges"]
    ]
    return nodes, edges


def document_texts(c):
    return [
        c.docs[k]["title"] + "\n" + " ".join(s.strip() for s in c.docs[k]["sentences"])
        for k in c.doc_ids
    ]


def build_geo(c, enc):
    sys.path.insert(0, str(G3.resolve()))
    import geo_gain_graph as author

    checked_file(Path(author.__file__), G3_HASH)
    graph = author.GeoGainGraph.__new__(author.GeoGainGraph)
    graph.embed, graph.logger = enc, logging.getLogger("geo")
    graph.documents, graph.sim_min, graph.sim_max, graph.beta = {}, 0.1, 0.7, 1.0
    docs = document_texts(c)
    for k, body, vec in zip(c.doc_ids, docs, enc.encode(docs), strict=True):
        graph.add_document(body, k)
        graph.documents[k].embedding = vec
    graph.build_graph()

    def retrieve(qid):
        q = c.queries[qid]["question"]
        data = graph.retrieve_exact_diffusion(q, seed_k=3, qa_top_k=5, node_rerank=False)
        docs = [x["doc_id"] for x in data["results"]]
        return [s for d in docs for s in c.sents[d]], dict(passages=docs)

    return retrieve


def author_functions(path, names, scope, cls=None):
    """Load unmodified function bodies without starting the multimodal serving runtime."""
    tree = ast.parse(path.read_text())
    body = (
        tree.body
        if cls is None
        else next(x.body for x in tree.body if isinstance(x, ast.ClassDef) and x.name == cls)
    )
    definitions = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in definitions} != set(names):
        raise ValueError(f"Missing author function in {path}")
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)
    return {n: scope[n] for n in names}


def build_mg(c, enc):
    import torch
    from networkx.algorithms.isomorphism import DiGraphMatcher

    checked_file(MGRAG / "MMRAG.py", MG_HASH)
    checked_file(MGRAG / "utils.py", UTILS_HASH)
    scope = dict(np=np, nx=nx, torch=torch, partial=partial, DiGraphMatcher=DiGraphMatcher)
    author_functions(MGRAG / "utils.py", ["cosine_sim", "node_edge_match"], scope)
    methods = author_functions(
        MGRAG / "MMRAG.py",
        ["aggregate_embeddings", "_graph_matching_path", "graph_matching_stop_detection"],
        scope,
        cls="MMRAG",
    )
    matcher = type("AuthorPathMatcher", (), methods)()
    matcher.graph_matching_mode = "path"
    matcher.path_agg_method = "mean"
    texts = document_texts(c)
    doc_vectors = enc.encode(texts)

    def retrieve(qid):
        row = c.queries[qid]
        rankings = np.argsort(-(doc_vectors @ enc.embed_query(row["question"])), kind="stable")[:5]
        nodes, edges = query_structure(row)
        labels = list(nodes.values()) + [r for _, r, _ in edges]
        candidates = [c.doc_ids[i] for i in rankings]
        graphs = [list(triples(c.docs[k])) for k in candidates]
        labels.extend(label for group in graphs for a, r, b, _ in group for label in (a, r, b))
        enc.encode(labels)
        query = nx.DiGraph()
        for key, label in nodes.items():
            query.add_node(key, embedding=enc.cache[label])
        for a, r, b in edges:
            query.add_edge(a, b, embedding=enc.cache[r])
        anchor = next((k for k, v in nodes.items() if v != "?"), None)
        matcher.Graph = nx.DiGraph()
        visited = []
        stopped = False
        for k, group in zip(candidates, graphs, strict=True):
            visited.append(k)
            for a, r, b, _ in group:
                matcher.Graph.add_node(a, embedding=enc.cache[a])
                matcher.Graph.add_node(b, embedding=enc.cache[b])
                matcher.Graph.add_edge(a, b, embedding=enc.cache[r])
            if (
                group
                and anchor is not None
                and query.number_of_edges()
                and not isinstance(
                    matcher.graph_matching_stop_detection(
                        query, anchor, threshold=0.7, recent_nodes=3
                    ),
                    str,
                )
            ):
                stopped = True
                break
        return [i for k in visited for i in c.sents[k]], dict(
            stopped=stopped, visited=visited, initial=candidates
        )

    return retrieve


def propagate(vectors, pairs):
    from scipy.sparse import coo_matrix

    u, v = zip(*pairs, strict=True) if pairs else ([], [])
    n = len(vectors)
    u, v = np.asarray(u, dtype=int), np.asarray(v, dtype=int)
    adj = coo_matrix(
        (np.ones(len(u) * 2, dtype=np.float32), (np.r_[u, v], np.r_[v, u])), shape=(n, n)
    ).tocsr()
    adj.data[:] = 1.0
    degree = np.asarray(adj.sum(axis=1)).ravel()
    inverse = (1 / np.sqrt(np.maximum(degree, 1)))[:, None]
    result = inverse * (adj @ (inverse * vectors))
    result[degree == 0] = vectors[degree == 0]
    return result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-12)


def build_ngm(c, enc):
    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein

    evidence = defaultdict(set)
    pairs = set()
    for k in c.doc_ids:
        for a, _, b, j in triples(c.docs[k]):
            pairs.add((a, b))
            i = c.sents[k][j]
            evidence[a].add(i)
            evidence[b].add(i)
    names = sorted(evidence)
    ids = {k: i for i, k in enumerate(names)}
    descriptions = [
        n + " " + " ".join(c.index.keys[i][2] for i in sorted(evidence[n])[:2]) for n in names
    ]
    bm = BM25([("", i, t) for i, t in enumerate(descriptions)])
    vectors = propagate(enc.encode(descriptions), [(ids[a], ids[b]) for a, b in sorted(pairs)])

    def retrieve(qid):
        nodes, edges = query_structure(c.queries[qid])
        if not nodes:
            return [], dict(matched=[])
        keys = list(nodes)
        texts = {k: [v] for k, v in nodes.items()}
        for a, r, b in edges:
            texts[a].extend([r, nodes[b]])
            texts[b].extend([nodes[a], r])
        desc = [" ".join(texts[k]) for k in keys]
        qvs = propagate(enc.encode(desc), [(keys.index(a), keys.index(b)) for a, _, b in edges])
        chosen = []
        for k, description, vec in zip(keys, desc, qvs, strict=True):
            lex = process.cdist(
                [nodes[k]], names, scorer=Levenshtein.normalized_similarity, dtype=np.float32
            )[0]
            s = lex + vectors @ vec
            for i, x in bm.scores(description).items():
                s[i] += x
            chosen.extend(names[i] for i in np.argsort(-s, kind="stable")[:5])
        matched = list(dict.fromkeys(chosen))
        return {i for n in matched for i in evidence[n]}, dict(matched=matched)

    return retrieve


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=("g3rag", "mgrag", "ngmrag"))
    arm = cli.parse_args().arm
    c = Corpus()
    enc = Encoder()
    search = {"g3rag": build_geo, "mgrag": build_mg, "ngmrag": build_ngm}[arm](c, enc)
    ranker = Reranker()

    def run(qid):
        candidates, info = search(qid)
        return dict(**transfer(c.index, ranker, c.queries[qid]["question"], candidates), **info)

    write_arm(arm, run)
