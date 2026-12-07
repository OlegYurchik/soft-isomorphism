"""Measure reference coverage of the original text at the same BM25 passage budget."""

import json
from types import SimpleNamespace

from missing_match_inputs import OUT, input_records, sentence_indexes
from missing_match_pilot import BUDGET, load
from source_budget_pilot import BM25, TOKENIZER
from tokenizers import Tokenizer


def measure(sources, questions, gold, tokenizer):
    keys = sorted(sources)
    blocks = [f"{i} | {t} | {s}\n" for i, (t, _, s) in enumerate(keys)]
    costs = [len(e.ids) for e in tokenizer.encode_batch(blocks, add_special_tokens=False)]
    view = SimpleNamespace(
        costs=costs,
        context_cost=lambda ids: len(
            tokenizer.encode("".join(blocks[i] for i in ids), add_special_tokens=False).ids
        ),
    )
    bm25 = BM25(keys)
    available = []
    retrieved = []
    for qid, q in questions.items():
        result = bm25.retrieve(q["question"], view, BUDGET)
        assert result["cost"] <= BUDGET
        if gold[qid][1] <= sources:
            available.append(qid)
        if gold[qid][1] <= {keys[i] for i in result["sources"]}:
            retrieved.append(qid)
    return dict(sentences=len(sources), available=sorted(available), retrieved=sorted(retrieved))


def run():
    paragraphs, questions, qids, gold = load("holdout")
    raw, retained = sentence_indexes(paragraphs)
    expanded = set(raw)
    for row in input_records(qids).values():
        ctx = row["context"]
        for title, ss in zip(ctx["title"], ctx["sentences"], strict=True):
            expanded.update((title, i, s.strip()) for i, s in enumerate(ss))
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    results = {
        name: measure(sources, questions, gold, tokenizer)
        for name, sources in (("triples_top3", retained), ("raw_top3", raw), ("raw_all", expanded))
    }
    (OUT / "text-coverage.json").write_text(json.dumps(results, indent=2) + "\n")
    for name, item in results.items():
        print(name, item["sentences"], len(item["available"]), len(item["retrieved"]))


if __name__ == "__main__":
    run()
