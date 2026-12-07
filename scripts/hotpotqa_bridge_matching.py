"""Find a two-sentence chain through the same intermediate article."""

import argparse
import csv
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from hotpotqa_bridge_questions import decompose
from hotpotqa_bridge_split import RUNS, dataset
from hotpotqa_compare import exact_binary_pvalue
from hotpotqa_evidence_slots import literal_mentions
from hotpotqa_graph_aware_extract import grouped_paragraphs
from hotpotqa_relation_holdout import read_plans
from hotpotqa_two_object_pilot import digest

from soft_isomorphism.hotpotqa import answer_metrics, bm25_sentences, supporting_metrics

MODEL = Path("data/models/msmarco-bridge")
ARMS = ("bm25", "reranker", "lexical", "independent", "exact", "joint")
STOP = set(
    "a an the in of by to from at with and or for on is was film song band album tv series".split()
)


class Reranker:
    def __init__(self, *, allow_spinning=True):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = np
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        if not allow_spinning:
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(MODEL / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()

    def score(self, question, sentences):
        result = []
        for i in range(0, len(sentences), 16):
            batch = [(question, f"{s.title}. {s.text.strip()}") for s in sentences[i : i + 16]]
            encoded = self.tokenizer.encode_batch(batch)
            inputs = {
                k: self.np.array([getattr(e, v) for e in encoded], dtype="int64")
                for k, v in (
                    ("input_ids", "ids"),
                    ("attention_mask", "attention_mask"),
                    ("token_type_ids", "type_ids"),
                )
            }
            result.extend(self.session.run(None, inputs)[0].ravel().tolist())
        return result


def normalized(text):
    text = unicodedata.normalize("NFKD", html.unescape(text)).casefold()
    return " ".join(
        re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c)))
    )


def similarities(sentences, titles):
    """Title mention scores. Only unique parenthesis-free aliases qualify for exact lookup."""
    stems = {t: normalized(re.sub(r"\s*\([^()]+\)$", "", t)) for t in titles}
    counts = Counter(stems.values())
    result = {}
    for t in titles:
        names = {normalized(t)}
        if counts[stems[t]] == 1:
            names.add(stems[t])
        words = set(stems[t].split()) - STOP
        for s in sentences:
            value = normalized(s.text)
            exact = any(n and f" {n} " in f" {value} " for n in names)
            shared = len(words.intersection(value.split()))
            soft = 0.75 * shared / len(words) if shared and len(words) >= 2 else 0
            result[s, t] = 1.0 if exact else soft
    return result


def scale(values):
    lo, hi = min(values), max(values)
    return [(v - lo) / (hi - lo) if hi > lo else 0.0 for v in values]


def plan(e, scores, local_scores):
    titles = grouped_paragraphs(e)
    anchor = literal_mentions(e.question, titles)[0][3]
    sentences = e.sentences
    bm = dict(bm25_sentences(e, len(sentences)))
    semantic = dict(zip(sentences, scale(scores), strict=True))
    lexical = dict(zip(bm, scale(list(bm.values())), strict=True))
    local = dict(zip(sentences, scale(local_scores), strict=True))
    mixed = {
        s: 0.50 * local[s] + 0.30 * semantic[s] + 0.20 * lexical[s] + 0.10 * (s.sent_id == 0)
        for s in sentences
    }
    links = similarities(sentences, titles)
    source = [s for s in sentences if s.title == anchor]
    other = [s for s in sentences if s.title != anchor]

    def rank(weights):
        return sorted(sentences, key=lambda s: (-weights[s], s.title, s.sent_id))

    def protect(witness, target, ordered):
        # Reserve a second highly ranked sentence per chosen article, then fill globally.
        selected = [witness, target]
        for title in (witness.title, target.title):
            extra = next((s for s in ordered if s.title == title and s not in selected), None)
            if extra:
                selected.append(extra)
        chosen = set((selected + [s for s in ordered if s not in selected])[:5])
        return [s for s in ordered if s in chosen]

    def choose(variant):
        weights = lexical if variant in ("bm25", "lexical") else semantic
        if variant in ("joint", "independent", "exact"):
            weights = mixed
        ordered = rank(weights)
        if variant in ("bm25", "reranker"):
            return ordered[:5]
        pairs = []
        for a in source:
            free = max(links[a, t] for t in titles if t != anchor)
            for b in other:
                forward = free if variant == "independent" else links[a, b.title]
                reverse = links[b, anchor]
                edge = max(forward, reverse)
                if variant in ("lexical", "exact"):
                    edge = float(edge == 1)
                score = 0.70 * weights[a] + weights[b] + edge
                pairs.append((score, a, b))
        _, a, b = min(pairs, key=lambda v: (-v[0], v[1].sent_id, v[2].title, v[2].sent_id))
        return protect(a, b, ordered)

    arms = {arm: [asdict(s) for s in choose(arm)] for arm in ARMS}
    if any(len({(v["title"], v["sent_id"]) for v in ev}) != 5 for ev in arms.values()):
        raise ValueError(f"Incorrect budget in {e.id}")
    return dict(id=e.id, question=e.question, anchor=anchor, arms=arms)


def paired(rows, method, control, key="both"):
    deltas = [r[method][key] - r[control][key] for r in rows]
    wins, losses = sum(d > 0 for d in deltas), sum(d < 0 for d in deltas)
    return dict(
        wins=wins,
        losses=losses,
        ties=len(rows) - wins - losses,
        delta=mean(deltas),
        p=exact_binary_pvalue(wins, losses),
    )


def run(args):
    examples, gold = dataset(args.attempt, args.group)
    args.out_dir = RUNS / str(args.attempt) / args.group
    questions = decompose(args, examples)
    cache = args.out_dir / "chain-logits.jsonl"
    cached = (
        {r["id"]: r for r in map(json.loads, cache.read_text().splitlines())}
        if cache.exists()
        else {}
    )
    encoder = None
    plans = []
    model_hash = hashlib.sha256((MODEL / "model.onnx").read_bytes()).hexdigest()
    for i, e in enumerate(examples, 1):
        key = hashlib.sha256(
            json.dumps(
                [model_hash, e.question, questions[e.id]["pair"], [asdict(s) for s in e.sentences]]
            ).encode()
        ).hexdigest()
        if e.id not in cached or cached[e.id]["key"] != key:
            if encoder is None:
                encoder = Reranker()
            anchor = literal_mentions(e.question, grouped_paragraphs(e))[0][3]
            local = {}
            for side, is_anchor in (("anchor", True), ("other", False)):
                part = [s for s in e.sentences if (s.title == anchor) == is_anchor]
                local.update(
                    zip(part, encoder.score(questions[e.id]["pair"][side], part), strict=True)
                )
            cached[e.id] = dict(
                id=e.id,
                key=key,
                values=encoder.score(e.question, e.sentences),
                local=[local[s] for s in e.sentences],
            )
            with cache.open("a") as out:
                out.write(json.dumps(cached[e.id]) + "\n")
        plans.append(plan(e, cached[e.id]["values"], cached[e.id]["local"]))
        if i % 50 == 0:
            print(f"{args.group}: {i} questions", flush=True)
    (args.out_dir / "plans.jsonl").write_text("".join(json.dumps(r) + "\n" for r in plans))
    predictions = read_plans(args, plans) if args.answers else {}
    scores = []
    rows = []
    for r in plans:
        label = gold[r["id"]]
        titles = {t for t, _ in label.supporting_facts}
        by_arm = {}
        for arm, ev in r["arms"].items():
            found = {(s["title"], s["sent_id"]) for s in ev}
            overlap = found & label.supporting_facts
            by_arm[arm] = dict(
                both=int(len(titles) == 2 and {t for t, _ in overlap} == titles),
                support_f1=supporting_metrics(found, label.supporting_facts)["support_f1"],
            )
            if args.answers:
                prediction = predictions[digest(r["id"], r["question"], ev, args.model)]
                by_arm[arm].update(
                    **answer_metrics(prediction["answer"], label.answer),
                    tokens=prediction["usage"]["total_tokens"],
                )
        rows.append(
            dict(id=r["id"], **{f"{arm}.{k}": v for arm in ARMS for k, v in by_arm[arm].items()})
        )
        scores.append(by_arm)
    summary = {
        a: {
            k: (sum if k in ("both", "answer_em", "tokens") else mean)(r[a][k] for r in scores)
            for k in scores[0][a]
        }
        for a in ARMS
    }
    summary["paired"] = {a: paired(scores, "joint", a) for a in ARMS if a != "joint"}
    summary["passed"] = all(
        summary["paired"][a]["delta"] > 0 and summary["paired"][a]["p"] < 0.05 / (2**args.attempt)
        for a in ("bm25", "reranker", "lexical", "independent")
    )
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.out_dir / "cases.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group", choices=("development", "confirmation", "replication"), required=True
    )
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--answers", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    parser.set_defaults(
        model="iairlab/qwen3.8-27b",
        server_url="https://api.duckduck.cloud",
        kilo_auth_provider="itmo_lab",
        reader_max_tokens=128,
        request_timeout=55,
    )
    run(parser.parse_args())
