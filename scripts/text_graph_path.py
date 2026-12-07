"""Generate paired full-text evidence from a global index, without QA answer labels."""

import argparse
import gzip
import json
import math
import re
import time
from collections import Counter, defaultdict
from functools import lru_cache

from hotpotqa_bridge_matching import STOP, Reranker, normalized
from missing_match_inputs import input_records, restore_new, sentence_indexes
from source_budget_inputs import restore
from source_budget_pilot import BM25, TOKENIZER
from text_graph_path_split import CONFIRM_GROUPS, output_dir, split_path
from tokenizers import Tokenizer

from soft_isomorphism.hotpotqa import Sentence

BUDGET = 256
WEIGHT = 0.6


class SentenceIndex:
    def __init__(self, sources):
        self.keys = sorted(sources)
        self.tokenizer = Tokenizer.from_file(str(TOKENIZER))
        self.blocks = [f"{i} | {t} | {s}\n" for i, (t, _, s) in enumerate(self.keys)]
        self.costs = [
            len(e.ids) for e in self.tokenizer.encode_batch(self.blocks, add_special_tokens=False)
        ]
        self.by_title = defaultdict(list)
        for i, (t, _, _) in enumerate(self.keys):
            self.by_title[t].append(i)
        self.links = self.title_links()
        self.bm = BM25(self.keys)

    def title_links(self):
        names = defaultdict(set)
        full_names = defaultdict(set)
        for title in self.by_title:
            for alias in (title, re.sub(r"\s*\([^()]+\)$", "", title)):
                tokens = tuple(normalized(alias).split())
                if (
                    tokens
                    and sum(map(len, tokens)) >= 4
                    and not (len(tokens) == 1 and tokens[0] in STOP)
                ):
                    names[tokens].add(title)
                    if alias == title:
                        full_names[tokens].add(title)
        by_start = defaultdict(dict)
        for alias, titles in names.items():
            titles = full_names.get(alias, titles)
            if len(titles) == 1:
                by_start[alias[0]][alias] = next(iter(titles))
        mentions = []
        frequency = Counter()
        for title, _, text in self.keys:
            words = normalized(text).split()
            linked = {
                target
                for j, first in enumerate(words)
                for phrase, target in by_start.get(first, {}).items()
                if target != title and tuple(words[j : j + len(phrase)]) == phrase
            }
            frequency.update(linked)
            mentions.append(linked)
        return [
            sorted((t for t in group if frequency[t] <= 64), key=lambda t: (frequency[t], t))
            for group in mentions
        ]

    @lru_cache(maxsize=16384)
    def context_cost(self, ids):
        return len(
            self.tokenizer.encode(
                "".join(self.blocks[i] for i in ids), add_special_tokens=False
            ).ids
        )

    def candidates(self, order, scores, *, expand_short_pools=False):
        base = order[:48]
        selected = dict.fromkeys(base[:32])
        capacity = len(selected) + 16 if expand_short_pools else len(base)
        seen = set()
        for seed in base[:8]:
            for title in self.links[seed]:
                if title in seen:
                    continue
                seen.add(title)
                section = self.by_title[title]
                for i in (section[0], min(section, key=lambda x: (-scores[x], x))):
                    if len(selected) < capacity:
                        selected[i] = None
        for i in base:
            if len(selected) == capacity:
                break
            selected[i] = None
        edges = sorted(
            {
                (seed, i)
                for seed in base[:8]
                for i in selected
                if self.keys[i][0] in self.links[seed]
            }
        )
        assert len(base) <= len(selected) <= capacity
        return base, list(selected), edges


def pack(index, scores, edges=()):
    """Maximise the marginal score per new sentence; at most one path earns a bonus."""
    bonus = {tuple(sorted((a, b))): WEIGHT * math.sqrt(scores[a] * scores[b]) for a, b in edges}
    adjacency = defaultdict(dict)
    for (a, b), value in bonus.items():
        adjacency[a][b] = adjacency[b][a] = value
    available = set(scores)
    chosen = set()
    length = 0
    best_link = 0.0
    while available and BUDGET - length >= 5:
        linked = {
            i: max((b for end, b in adjacency[i].items() if end in chosen), default=0.0)
            for i in available
        }
        offers = [
            ((i,), max(best_link, linked[i]))
            for i in available
            if length + index.costs[i] <= BUDGET
        ]
        for (a, b), value in bonus.items():
            if (
                a in available
                and b in available
                and length + index.costs[a] + index.costs[b] <= BUDGET
            ):
                offers.append(((a, b), max(best_link, value, linked[a], linked[b])))
        if not offers:
            break

        def priority(offer):
            ids, link = offer
            gain = sum(scores[i] for i in ids) + (link - best_link)
            return -gain / len(ids), len(ids), ids

        ids, best_link = min(offers, key=priority)
        chosen.update(ids)
        available.difference_update(ids)
        length += sum(index.costs[i] for i in ids)
    selected = sorted(chosen)
    assert index.context_cost(tuple(selected)) <= BUDGET
    return selected


def prepare(group, verify=False):
    start = time.perf_counter()
    ids = json.loads(split_path(group).read_text())[group]
    inputs = input_records(ids)
    old, _ = restore()
    extra, _ = restore_new()
    old.update(extra)
    sources, _ = sentence_indexes(old)
    for r in inputs.values():
        ctx = r["context"]
        for title, sentences in zip(ctx["title"], ctx["sentences"], strict=True):
            sources.update((title, j, s.strip()) for j, s in enumerate(sentences))
    index = SentenceIndex(sources)
    reranker = Reranker()
    timings = Counter(index_setup=time.perf_counter() - start)
    rows = []
    for qid in ids:
        q = inputs[qid]["question"]
        start = time.perf_counter()
        scores = index.bm.scores(q)
        order = sorted(scores, key=lambda i: (-scores[i], i))
        bm = index.bm.retrieve(q, index, BUDGET)["sources"]
        timings["lexical_with_baseline"] += time.perf_counter() - start
        start = time.perf_counter()
        base, expanded, edges = index.candidates(order, scores)
        timings["expand"] += time.perf_counter() - start
        unique = sorted(set(base) | set(expanded))
        start = time.perf_counter()
        logits = reranker.score(q, [Sentence(*index.keys[i]) for i in unique])
        weights = {i: 1 / (1 + math.exp(-v)) for i, v in zip(unique, logits, strict=True)}
        timings["rerank_union"] += time.perf_counter() - start
        arms = {"bm25": {"selected": bm}}
        for name, pool, links in (
            ("text", base, ()),
            ("expand", expanded, ()),
            ("path", expanded, edges),
        ):
            start = time.perf_counter()
            arms[name] = dict(selected=pack(index, {i: weights[i] for i in pool}, links))
            timings["pack_" + name] += time.perf_counter() - start
        rows.append(
            dict(
                qid=qid,
                question=q,
                arms={k: arms[k] for k in ("text", "path")} if group in CONFIRM_GROUPS else arms,
                base=base,
                expanded=expanded,
                edges=edges,
                scores={i: weights[i] for i in unique},
            )
        )
        if len(rows) % 25 == 0:
            print("retrieval", len(rows), len(ids), flush=True)
    used = {i for r in rows for i in r["base"] + r["expanded"]}
    used.update(i for r in rows for arm in r["arms"].values() for i in arm["selected"])
    path = output_dir(group) / f"{group}-retrieval.json.gz"
    result = dict(
        rows=rows,
        sources={i: index.blocks[i] for i in sorted(used)},
        source_keys={i: index.keys[i] for i in sorted(used)},
        corpus=dict(
            sentences=len(sources), titles=len(index.by_title), mentions=sum(map(len, index.links))
        ),
    )
    if verify:
        with gzip.open(path, "rt") as file:
            recorded = json.load(file)
        recorded.pop("seconds")
        if recorded != json.loads(json.dumps(result)):
            raise ValueError("Retrieval replay differs from the frozen run")
        print(f"Verified pools, links, scores and source contexts for {len(rows)} questions")
        return
    with gzip.open(path, "wt") as file:
        json.dump({**result, "seconds": timings}, file, separators=(",", ":"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=("primary", "replication", "evidence", *CONFIRM_GROUPS))
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    prepare(args.group, args.verify)
