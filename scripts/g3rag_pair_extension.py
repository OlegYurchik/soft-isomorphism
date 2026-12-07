"""Append one linked sentence to unchanged G³RAG hits and test the frozen short selector."""

import argparse
import json

from four_retrievers import IDS, OUT, WORK, archive, load, transfer, weights, write_arm
from four_retrievers_release import RELEASE, verified
from hotpotqa_bridge_matching import Reranker
from hotpotqa_g3rag_comparison import CHECKSUMS
from text_graph_path import SentenceIndex

NAME = "g3-extension"


def prepare():
    ordered = json.loads((OUT / "g3-extension-split.json").read_text())
    released = {
        r["query"]: r
        for r in map(json.loads, verified(RELEASE, CHECKSUMS["hotpotqa", "Qwen3"]).splitlines())
    }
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
    by_id = {r["_id"]: r for r in data}
    titles = {r["title"]: r["text"] for r in corpus}
    questions = {}
    references = {}
    reserve = set(ordered)
    previous = json.loads(
        (OUT.parent / "text-graph-path/answer-confirmation/split.json").read_text()
    )
    excluded = (
        set(IDS) | set(load("release-questions")) | {i for ids in previous.values() for i in ids}
    )
    assert reserve == set(by_id) - excluded and len(ordered) == len(reserve) == 772
    import pyarrow.parquet as pq
    from source_budget_inputs import PARQUET

    def wording(s):
        return " ".join(s.casefold().split())

    previous_questions = {
        wording(r["question"])
        for r in pq.read_table(PARQUET, columns=["id", "question"]).to_pylist()
        if r["id"] in excluded
    }
    assert not previous_questions.intersection(wording(by_id[i]["question"]) for i in reserve)
    for qid in ordered:
        question = by_id[qid]["question"]
        row = released[question]
        docs = []
        for hit in row["retrieved_docs"][:5]:
            title, body = hit["content"].split("\n", 1)
            assert titles[title] == body
            docs.append(title)
        assert len(set(docs)) == 5
        questions[qid] = dict(question=question, hits=docs)
        gold_docs = sorted({s.partition("\n")[0] for s in row["gold_docs"]})
        assert len(gold_docs) == 2
        references[qid] = [row["gold_answers"], gold_docs]
    archive(NAME + "-questions", questions)
    archive(NAME + "-references", references)


def append_external(index, ranker, question, full, pair, links):
    original, chosen = set(full), set(pair)
    edges = [
        (a, b)
        for a, b in links
        if a in chosen and b in chosen and a in original and b not in original
    ]
    if not edges:
        return list(full)
    scores = weights(ranker, index, question, sorted({i for e in edges for i in e}))
    _, target = min(edges, key=lambda e: (-scores[e[0]] * scores[e[1]], e))
    return full + [target]


def rank():
    index = SentenceIndex({tuple(s) for s in load("release-sources")})
    ranker = Reranker()
    questions = load(NAME + "-questions")

    def run(qid):
        row = questions[qid]
        q = row["question"]
        full = [i for t in row["hits"] for i in index.by_title[t]]
        current = transfer(index, ranker, q, full)
        full_plus = append_external(index, ranker, q, full, current["pair"], current["edges"])
        return dict(**current, full=full, full_plus=full_plus)

    write_arm(NAME, run, list(questions))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "rank"))
    if cli.parse_args().stage == "prepare":
        prepare()
    else:
        rank()
