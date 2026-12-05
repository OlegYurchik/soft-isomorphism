"""Replay the released G³RAG rankings and compare a budget-capped title-link selector."""

import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from hotpotqa_bridge_matching import similarities
from hotpotqa_compare import exact_binary_pvalue
from hotpotqa_evidence_slots import literal_mentions

from soft_isomorphism.hotpotqa import Sentence

CHECKSUMS = {
    ("hotpotqa", "Qwen3"): "aedd5e38e0d43ba936d5e5828888aff547fc6a10ff7d7b170e998f8590222ece",
    ("hotpotqa", "NV2"): "93d8044ad2e3e9ab378cb18f2cfc741d40ec25738c9d445672fc5aa6a1222a9c",
    (
        "2wikimultihopqa",
        "Qwen3",
    ): "637656f1c477e314051faf6a58abd5a5796d9af14c98e386a30218145ea537f6",
    ("2wikimultihopqa", "NV2"): "7ad67cbe89175d4ee8061ea4b3bb3bb9c5f8bfab9970b6500b6d148090ca33fb",
}
TOKENIZER_SHA = "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b"
FIVE = tuple(range(5))
TWO = (0, 1)


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Incorrect input checksum for {path}")


def proposal(query, contents):
    articles = []
    for doc in contents:
        title, sep, body = doc.partition("\n")
        if not (title and sep and body):
            raise ValueError("Expected a complete article with a title and body")
        articles.append(Sentence(title, 0, body))
    titles = [a.title for a in articles]
    if len(set(titles)) != len(titles):
        return None
    mentions = literal_mentions(query, titles)
    if len(mentions) != 1:
        return None
    anchor = titles.index(mentions[0][3])
    if anchor not in TWO:
        return None
    links = similarities(articles, titles)
    strengths = {
        i: max(links[articles[anchor], t], links[articles[i], titles[anchor]])
        for i, t in enumerate(titles)
        if i != anchor
    }
    best = max(strengths.values())
    matches = [i for i, score in strengths.items() if score == best]
    if best < 0.75 or len(matches) != 1:
        return None
    return tuple(sorted((anchor, matches[0]))), best


def select(query, contents, size):
    base = size(TWO)
    match = proposal(query, contents)
    active = match is not None and size(match[0]) <= base
    pair, strength = match if active else (TWO, 0)
    return {
        "author2": TWO,
        "link2": pair,
        "exact2": pair if strength == 1 else TWO,
        "author5": FIVE,
        "adaptive": pair if active else FIVE,
        "adaptive_original_order": TWO if active else FIVE,
    }


def evaluate(query, docs, gold, recorded, tokenizer):
    @lru_cache(maxsize=None)
    def size(ranks):
        text = "\n\n".join(docs[i] for i in ranks)
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    if len(docs) != 5 or len(set(docs)) != 5 or not gold:
        raise ValueError("Expected five distinct candidates and at least one gold article")
    choices = select(query, docs, size)
    metrics = {}
    for name, ranks in choices.items():
        hits = len(gold.intersection(docs[i] for i in ranks))
        metrics[name] = dict(
            hits=hits,
            both=int(hits == len(gold)),
            recall=hits / len(gold),
            tokens=size(ranks),
            ranks=ranks,
        )
    for name, k in [("author2", "2"), ("author5", "5")]:
        if metrics[name]["recall"] != recorded[k]:
            raise ValueError(f"Recall disagrees with author for {query!r} at k={k}")
    if size(choices["link2"]) > size(TWO) or size(choices["adaptive"]) > size(FIVE):
        raise ValueError("Context budget exceeded")
    return metrics


def summarize(rows):
    totals = {
        arm: {
            "both": sum(r[arm]["both"] for r in rows),
            "recall": sum(r[arm]["recall"] for r in rows) / len(rows),
            "context_tokens": sum(r[arm]["tokens"] for r in rows),
        }
        for arm in rows[0]
    }
    pairs = {}
    for arm, ref in [
        ("link2", "author2"),
        ("link2", "exact2"),
        ("adaptive", "author5"),
        ("adaptive", "adaptive_original_order"),
    ]:
        gains = [r[arm]["both"] - r[ref]["both"] for r in rows]
        wins, losses = gains.count(1), gains.count(-1)
        pairs[f"{arm}_vs_{ref}"] = dict(
            wins=wins,
            losses=losses,
            p=exact_binary_pvalue(wins, losses),
            changed=sum(r[arm]["ranks"] != r[ref]["ranks"] for r in rows),
            longer_contexts=sum(r[arm]["tokens"] > r[ref]["tokens"] for r in rows),
        )
    return dict(n=len(rows), arms=totals, pairs=pairs)


def run(args):
    from tokenizers import Tokenizer

    verify(args.tokenizer, TOKENIZER_SHA)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    summary, cases, labels = {}, [], {}
    for (dataset, encoder), sha in CHECKSUMS.items():
        path = args.reference / "results" / encoder / f"{dataset}.jsonl"
        verify(path, sha)
        rows, two_gold, questions = [], [], {}
        for line in path.read_text().splitlines():
            r = json.loads(line)
            q = r["query"]
            if q in questions:
                raise ValueError("Duplicate question")
            questions[q] = frozenset(r["gold_docs"])
            docs = [x["content"] for x in r["retrieved_docs"]]
            row = evaluate(q, docs, questions[q], r["recall_scores"], tokenizer)
            rows.append(row)
            if len(questions[q]) == 2:
                two_gold.append(row)
            cases.append(
                {
                    "dataset": dataset,
                    "encoder": encoder,
                    "gold_count": len(questions[q]),
                    "question_sha256": hashlib.sha256(q.encode()).hexdigest(),
                    "selected_ranks_1based": ",".join(str(i + 1) for i in row["link2"]["ranks"]),
                    "adaptive_k": len(row["adaptive"]["ranks"]),
                    **{f"{arm}_{key}": row[arm][key] for arm in row for key in ["hits", "tokens"]},
                }
            )
        if len(questions) != 1000 or questions != labels.setdefault(dataset, questions):
            raise ValueError("Expected the same 1,000 questions and gold documents")
        if len(two_gold) != (1000 if dataset == "hotpotqa" else 765):
            raise ValueError("Unexpected count of two-document gold sets")
        result = summarize(rows)
        if len(two_gold) != len(rows):
            result["two_gold_only"] = summarize(two_gold)
        summary.setdefault(dataset, {})[encoder] = result
    cross = set.intersection(*(set(q.casefold().strip() for q in qs) for qs in labels.values()))
    if cross:
        raise ValueError(f"{len(cross)} questions shared across datasets")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.out / "cases.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=cases[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference", type=Path, default=Path("data/evaluation/g3rag-author"))
    cli.add_argument(
        "--tokenizer", type=Path, default=Path("data/evaluation/g3rag-tokenizer/llama-3.3.json")
    )
    cli.add_argument("--out", type=Path, default=Path("docs/bridge-matching/g3rag"))
    run(cli.parse_args())
