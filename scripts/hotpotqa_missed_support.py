"""Trace annotated supporting sentences through the frozen HotpotQA development run."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from factkg_e4_experiment import OnnxRelationEncoder
from factkg_h7_soft_matching import directed_arcs
from factkg_h9_edge_path import build_path_index, mapping_evidence, soft_search
from factkg_h10_endpoint_paths import propose_domains
from hotpotqa_granularity_pilot import rename, warm
from hotpotqa_graph_aware_extract import grouped_paragraphs
from hotpotqa_graph_pilot import digest_paragraph, read_jsonl
from hotpotqa_structured_pilot import candidate_domains, evidence_from_match

from soft_isomorphism.hotpotqa import bm25_sentences, load_hotpot_split, supporting_metrics

# Manually verified in the selected articles, before checking the effects of merging.
# Each pair is a separate intervention. The article title or conventional short form is first.
ALIASES = {
    "5a7c4a6455429907fabeef53": [("national football league", "national football league (nfl)")],
    "5ac4ec9955429924173fb4da": [("julian baker", "julian andrew baker")],
    "5adf0ae45542992d7e9f9286": [("sanjana kapoor", "sanjna kapoor")],
    "5a776a805542993735360269": [("big john studd", "john william minton")],
    "5a851cc85542997b5ce3ffa3": [("french spaniel", "epagneul français")],
    "5ac2943a55429921a00aafce": [
        ("yu rongguang", "ringo yu"),
        ("the east is red", "swordsman iii"),
    ],
    "5a88a19a5542997e5c09a64b": [
        ("ischnodemus sabuleti", "european chinch bug"),
        ("blissus leucopterus", "american chinch bug"),
    ],
}


def title_links(titles, selected, labels):
    """Unambiguous candidate bridges in the original ten paragraphs, prior to using gold."""

    def normalized(name):
        return " ".join(name.casefold().split())

    def stem(name):
        return re.sub(r"\s+\([^()]+\)$", "", name)

    buckets = defaultdict(list)
    for title in titles:
        buckets[stem(normalized(title))].append(title)
    labels = {normalized(name) for name in labels if name != "?"}
    matching = defaultdict(list)
    for label in sorted(labels):
        matching[stem(label)].append(label)
    return {
        names[0]: matching[base]
        for base, names in buckets.items()
        if len(names) == 1
        and base in matching
        and names[0] not in selected
        and normalized(names[0]) not in labels
    }


def key(item):
    return item["title"], item["sent_id"]


def fourth_title(paragraphs, titles, query_labels, pool, ranks):
    """Keep the original first three. Propose the fourth using only this prefix."""
    if len(titles) != 4:
        return titles
    prefix = titles[:3]
    labels = query_labels | {
        r[k] for r in pool if r["title"] in prefix for k in ("source", "target")
    }
    candidates = title_links(paragraphs, prefix, labels)
    if not candidates:
        return titles
    best = min(candidates, key=lambda t: (min(ranks[t, i] for i in range(len(paragraphs[t]))), t))
    return [*prefix, best]


def check_title_rule(inputs, golds, queries, frozen, contexts):
    """Score only the four-document shortlist on the remaining development questions."""
    rows = []
    for example in inputs:
        titles = frozen[example.id]["selected_titles"]
        paragraphs = grouped_paragraphs(example)
        ranks = {
            (s.title, s.sent_id): i
            for i, (s, _) in enumerate(bm25_sentences(example, len(example.sentences)), start=1)
        }
        pool = []
        for title in titles[:3]:
            ctx = contexts[digest_paragraph(title, paragraphs[title])]
            if ctx["valid"]:
                pool.extend(ctx["triples"])
        labels = {n["label"] for n in queries[example.id]["graph"]["nodes"]}
        soft = fourth_title(paragraphs, titles, labels, pool, ranks)
        lexical = titles
        if len(titles) == 4:
            best_sentence = min(
                (fid for fid in ranks if fid[0] not in titles[:3]), key=ranks.__getitem__
            )
            lexical = [*titles[:3], best_sentence[0]]
        selected = {"original": titles, "soft": soft, "lexical": lexical}
        facts = golds[example.id].supporting_facts
        rows.append(dict(id=example.id, selected=selected, gold=sorted(facts)))
    scores = {}
    for method in ("original", "soft", "lexical"):
        totals = Counter()
        for row in rows:
            old = row["selected"]["original"]
            new = row["selected"][method]
            gold = {t for t, _ in row["gold"]}
            gains = gold & (set(new) - set(old))
            losses = gold & (set(old) - set(new))
            totals.update(
                dict(
                    changed_questions=int(old != new),
                    gold_titles=len(gold),
                    reached_titles=len(gold.intersection(new)),
                    gained_titles=len(gains),
                    lost_titles=len(losses),
                    questions_with_all_titles=int(gold.issubset(new)),
                    gold_sentences=len(row["gold"]),
                    accessible_sentences=sum(t in new for t, _ in row["gold"]),
                    gained_sentences=sum(t in gains for t, _ in row["gold"]),
                    lost_sentences=sum(t in losses for t, _ in row["gold"]),
                )
            )
        scores[method] = totals
    return rows, scores


def trace(graph, pool, encoder):
    """Keep provenance at the path index, retained mappings and winning mapping."""
    if not graph["edges"] or not pool:
        return set(), [], []
    warm(graph, pool, encoder)
    arcs = directed_arcs(pool)
    domains, penalties, _ = propose_domains(
        graph,
        candidate_domains(graph, pool),
        arcs,
        encoder,
        candidates_per_node=1,
        expanded_node_penalty=0,
        contextual_proposals=True,
    )
    pairs = {
        (s, t)
        for e in graph["edges"]
        for s in domains[e["source"]]
        for t in domains[e["target"]]
        if (s == t) == (e["source"] == e["target"])
    }
    paths = build_path_index(arcs, pairs)
    reachable = {key(a["evidence"]) for options in paths.values() for p in options for a in p}
    matches = soft_search(graph, domains, paths, encoder.similarity, node_penalties=penalties)
    alternatives, best_paths = [], []
    for rank, match in enumerate(matches):
        evidence, alignments = mapping_evidence(graph, match["mapping"], paths, encoder.similarity)
        if rank == 0:
            best_paths = alignments
        alternatives.append(evidence)
    return reachable, alternatives, best_paths


def missed_stage(fact, query_valid, selected, by_sentence, reachable, retained, winning):
    title, _ = fact
    if not query_valid:
        return "invalid_query"
    if title not in selected:
        return "unselected_title"
    if not selected[title]["valid"]:
        return "invalid_paragraph"
    if not by_sentence.get(fact):
        return "no_triple"
    if fact not in reachable:
        return "outside_candidate_paths"
    if fact in winning:
        return "evidence_budget"
    return "alternative_mapping" if fact in retained else "outside_retained_alignments"


def audit(example, gold, query, record, contexts, encoder):
    paragraphs = grouped_paragraphs(example)
    titles = record["selected_titles"]
    # Preserve the input paragraph order used by paragraph_triples.
    selected = {
        t: contexts[digest_paragraph(t, texts)] for t, texts in paragraphs.items() if t in titles
    }
    pool = [r for ctx in selected.values() if ctx["valid"] for r in ctx["triples"]]
    if (
        set(titles) != set(selected)
        or len(pool) != record["triples"]
        or bool(titles) != query["valid"]
        or record["question"] != example.question
    ):
        raise ValueError(f"Cached inputs disagree for {example.id}")
    by_sentence = defaultdict(list)
    for r in pool:
        by_sentence[key(r)].append([r[k] for k in ("source", "relation", "target")])
    encoder.cache.clear()
    reachable, alternatives, alignments = trace(query["graph"], pool, encoder)
    best = alternatives[0] if alternatives else []
    final, graph_count = evidence_from_match(example, best, 5)
    if final != record["evidence"] or graph_count != record["graph_sentences"]:
        raise ValueError(f"Frozen retrieval replay failed for {example.id}")
    ranks = {
        (s.title, s.sent_id): i
        for i, (s, _) in enumerate(bm25_sentences(example, len(example.sentences)), start=1)
    }
    retained = {key(t) for alt in alternatives for t in alt}
    winning = {key(t) for a in alignments for t in a["kg_path"]}
    graph_hits = {key(r) for r in final[:graph_count]}
    returned = {key(r) for r in final}
    facts = []
    for fid in sorted(gold.supporting_facts):
        t, i = fid
        if fid in returned:
            stage = "hit_graph" if fid in graph_hits else "hit_bm25"
        else:
            stage = missed_stage(
                fid, query["valid"], selected, by_sentence, reachable, retained, winning
            )
        facts.append(
            dict(
                title=t,
                sent_id=i,
                sentence=paragraphs[t][i],
                stage=stage,
                triples=by_sentence.get(fid, []),
                bm25_rank=ranks[fid],
                context_error=selected.get(t, {}).get("error"),
            )
        )
    # Whole allowed outputs only. The evaluator may choose a mapping with gold;
    # this upper bound applies to reranking this exact retained list at budget 5.
    seen = {tuple(key(t) for t in alt) for alt in alternatives}
    outputs = [returned]
    for alt in seen:
        ev, _ = evidence_from_match(example, [dict(title=t, sent_id=i) for t, i in alt], 5)
        outputs.append({key(r) for r in ev})
    scores = [supporting_metrics(out, gold.supporting_facts)["support_f1"] for out in outputs]
    endpoints = {t[k] for t in pool for k in ("source", "target")}
    query_labels = {n["label"] for n in query["graph"]["nodes"]}
    links = title_links(paragraphs, titles, endpoints | query_labels)
    proposed = fourth_title(paragraphs, titles, query_labels, pool, ranks)
    probes = []
    for first, second in ALIASES.get(example.id, []):
        if not {first, second} <= endpoints:
            raise ValueError(f"Alias absent from frozen pool for {example.id}")
        for name, changes in [
            ("merge_first", {second: first}),
            ("merge_second", {first: second}),
            ("swap_names", {first: second, second: first}),
        ]:
            _, options, _ = trace(query["graph"], rename(pool, changes), encoder)
            ev, _ = evidence_from_match(example, options[0] if options else [], 5)
            new = {key(t) for t in ev}
            probes.append(
                dict(
                    pair=[first, second],
                    change=name,
                    recovered=sorted((new - returned) & gold.supporting_facts),
                    lost=sorted((returned - new) & gold.supporting_facts),
                )
            )
    return dict(
        id=example.id,
        question=example.question,
        answer=gold.answer,
        query_graph=query["graph"],
        query_error=query.get("error"),
        selected_titles=titles,
        evidence=final,
        alignments=alignments,
        facts=facts,
        f1=scores[0],
        oracle_f1=max(scores),
        title_links=links,
        proposed_titles=proposed,
        alias_probes=probes,
    )


def run(out_dir):
    inputs, golds = load_hotpot_split(
        Path("data/hotpotqa/validation.parquet"),
        Path("configs/splits/hotpotqa-e1.json"),
        "development",
        60,
        20,
    )
    root = Path("data/evaluation")
    cache_dir = root / "hotpotqa-feasibility-20-graph"
    queries = {r["id"]: r for r in read_jsonl(cache_dir / "query-extractions.jsonl")}
    contexts = {r["digest"]: r for r in read_jsonl(cache_dir / "context-extractions.jsonl")}
    frozen = {
        r["id"]: r
        for r in read_jsonl(
            root / "hotpotqa-confirmation-180-graph-aware/structured-retrieval.jsonl"
        )
    }
    encoder = OnnxRelationEncoder()
    rows = [audit(e, golds[e.id], queries[e.id], frozen[e.id], contexts, encoder) for e in inputs]
    counts = Counter(f["stage"] for row in rows for f in row["facts"])
    missed = [r for r in rows if any(not f["stage"].startswith("hit_") for f in r["facts"])]
    summary = dict(
        questions=len(rows),
        questions_with_misses=len(missed),
        gold_sentences=counts.total(),
        stages=counts,
        f1=mean(r["f1"] for r in rows),
        oracle_f1=mean(r["oracle_f1"] for r in rows),
        oracle_improved=sum(r["oracle_f1"] > r["f1"] for r in rows),
    )
    changed = [r for r in rows if r["selected_titles"] != r["proposed_titles"]]
    gains, losses = [], []
    for r in changed:
        for f in r["facts"]:
            before = f["title"] in r["selected_titles"]
            after = f["title"] in r["proposed_titles"]
            if before != after:
                (gains if after else losses).append((r["id"], *key(f)))
    summary["fourth_title"] = dict(
        changed_questions=len(changed), newly_accessible=gains, newly_inaccessible=losses
    )
    check_inputs, check_golds = load_hotpot_split(
        Path("data/hotpotqa/validation.parquet"),
        Path("configs/splits/hotpotqa-e1.json"),
        "development",
        120,
        80,
    )
    check_rows, check_scores = check_title_rule(
        check_inputs, check_golds, queries, frozen, contexts
    )
    summary["title_check"] = dict(questions=len(check_rows), methods=check_scores)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "title-check.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in check_rows)
    )
    (out_dir / "audit.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("data/evaluation/missed-support-dev60")
    )
    run(parser.parse_args().out_dir)
