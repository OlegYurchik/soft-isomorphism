"""Inject the graph selector after actual released G³RAG hits without rerunning its index."""

import hashlib
import json
from pathlib import Path

from four_retrievers import OUT, WORK, archive, transfer, write_arm
from hotpotqa_bridge_matching import Reranker
from hotpotqa_g3rag_comparison import CHECKSUMS
from text_graph_path import SentenceIndex

RELEASE = Path("data/evaluation/g3rag-author/results/Qwen3/hotpotqa.jsonl")


def verified(path, expected):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == expected
    return path.read_text()


def prepare():
    data = json.loads(
        verified(
            WORK / "hotpotqa.json",
            "3ad9c0bcbf93f41d7004ca6007049c904d2605046b314a2f7ecfb379c64cba6d",
        )
    )
    corpus = json.loads(
        verified(
            WORK / "hotpotqa_corpus.json",
            "9333647b922382776cd2cb02893b390d77984df85a91bfa8be411284978aca7d",
        )
    )
    lines = verified(RELEASE, CHECKSUMS["hotpotqa", "Qwen3"]).splitlines()
    ranked = {r["query"]: r for r in map(json.loads, lines)}
    by_question = {r["question"]: r["_id"] for r in data}
    questions = json.loads((OUT / "g3-release-split.json").read_text())
    ids = [by_question[q] for q in questions]
    titles = {r["title"]: r["text"] for r in corpus}
    sentences = {}
    for row in data:
        for t, ss in row["context"]:
            if "".join(ss).strip() == titles[t].strip():
                sentences[t] = ss
    assert sentences.keys() == titles.keys() and len(titles) == 9811
    index = SentenceIndex(
        {(t, i, s.strip()) for t, ss in sentences.items() for i, s in enumerate(ss)}
    )
    archive("release-sources", index.keys)
    rows = {}
    for q, qid in zip(questions, ids, strict=True):
        hits = ranked[q]["retrieved_docs"][:5]
        docs = []
        for hit in hits:
            title, body = hit["content"].split("\n", 1)
            assert titles[title] == body
            docs.append(title)
        assert len(set(docs)) == 5
        rows[qid] = dict(question=q, hits=docs)
    archive("release-questions", rows)
    ranker = Reranker()

    def run(qid):
        row = rows[qid]
        full = [s for t in row["hits"] for s in index.by_title[t]]
        return dict(**transfer(index, ranker, row["question"], full), full=full)

    write_arm("g3-release", run, ids)


if __name__ == "__main__":
    prepare()
