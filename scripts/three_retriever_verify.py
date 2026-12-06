"""Audit the paired results from raw prompts and replies and describe reachable evidence."""

import hashlib
import json
import math
import re
import string
from collections import Counter

from four_retrievers import load as shared_load
from three_retriever_inputs import METHODS, OUT, corpus_inputs, load, split


def normalized_answer(value):
    value = value.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", value).split())


def binomial(wins, losses):
    n = wins + losses
    return min(1.0, sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) * 2 / 2**n)


def verify():
    expected = json.loads((OUT / "summary.json").read_text())
    ids = split()
    qs = load("questions")
    refs = load("references")
    text_refs = load("reference-text")
    empty = load("empty")
    src = [tuple(s) for s in shared_load("confirmation/sources")]
    available = set(src)
    cut = {
        q
        for q in ids
        if len(refs[q][1]) == len(text_refs[q]) and all(tuple(r) in available for r in text_refs[q])
    }
    assert len(cut) == json.loads((OUT / "corpus.json").read_text())["possible_joint_by_text"]
    checks = {}
    pvals = {}
    unique = {}
    for m in METHODS:
        raw = {r["qid"]: r for r in load(m)}
        inp = load(m + "-inputs")
        answer = load(m + "-answers")
        dec = {r["qid"]: r for r in load(m + "-decisions")}
        assert set(ids) == raw.keys() == inp.keys() == dec.keys() == refs.keys()
        for k, r in answer.items():
            if k in unique:
                assert unique[k] == r
            unique[k] = r
        totals = {arm: Counter() for arm in ("selected", "expanded", "pair")}
        flips = Counter()
        evidence_transitions = Counter()
        answer_transitions = Counter()
        examples = {"win": [], "loss": []}
        outside = 0
        for q in ids:
            gold = {tuple(r) for r in refs[q][1]}
            valid_strings = {normalized_answer(s) for s in refs[q][0]}
            observed = {}
            if m == "simgrag":
                assert set(raw[q]["selected"]) == set(raw[q]["witness"])
            for arm, state in inp[q].items():
                k = state["key"]
                chosen = state["ids"]
                assert len(chosen) == len(set(chosen)) and set(chosen) <= set(raw[q][arm])
                res = {"answer": "", "citations": []}
                cost = 0
                single = 0
                source_tokens = 0
                retries = 0
                if chosen:
                    prompt = (
                        qs[q]
                        + "\nSources:\n"
                        + "".join(f"{i} | {src[i][0]} | {src[i][2]}\n" for i in chosen)
                    )
                    assert hashlib.sha256(prompt.encode()).hexdigest() == k
                    res = answer[k]
                    single = res["usage"]["total_tokens"]
                    source_tokens = res["usage"]["prompt_tokens"] - empty[q]["prompt_tokens"]
                    assert 0 <= source_tokens <= 256
                else:
                    assert k is None
                for key in state["discarded"] + ([k] if k else []):
                    attempts = answer[key].get("attempt_usage", [answer[key]["usage"]])
                    cost += sum(u["total_tokens"] for u in attempts)
                    retries += len(attempts) - 1
                cites = res["citations"]
                valid = all(type(i) is int and i in chosen for i in cites)
                em = int(normalized_answer(res["answer"]) in valid_strings)
                actual = {src[i][:2] for i in cites} if valid else set()
                ev = int(gold <= {src[i][:2] for i in chosen})
                success = int(em and valid and actual == gold)
                exact_text = int(
                    em
                    and valid
                    and len(gold) == len(text_refs[q])
                    and {src[i] for i in cites} == {tuple(r) for r in text_refs[q]}
                )
                assert success == exact_text
                observed[arm] = (success, ev, em)
                official = dec[q]["arms"][arm]
                assert (success, em, ev, cost, source_tokens) == tuple(
                    official[k] for k in ("joint", "em", "evidence", "paid", "context_tokens")
                )
                totals[arm].update(
                    dict(
                        joint=success,
                        em=em,
                        evidence=ev,
                        paid=cost,
                        final_only=single,
                        retries=retries,
                        budget_repeats=len(state["discarded"]),
                        empty=int(not chosen),
                        format_error=int("format_error" in res),
                        covered_joint=success * int(q in cut),
                        covered_em=em * int(q in cut),
                    )
                )
                if q not in cut:
                    outside += success
            delta = observed["pair"][0] - observed["selected"][0]
            flips[delta] += 1
            if delta:
                group = "win" if delta > 0 else "loss"
                if observed["selected"][2] == observed["pair"][2]:
                    answer_transitions[group + "_answer_already_correct"] += 1
                else:
                    answer_transitions[group + "_answer_correctness_changed"] += 1
                evidence_transitions[group + "_new_support"] += int(
                    not observed["selected"][1] and observed["pair"][1]
                )
                evidence_transitions[group + "_lost_support"] += int(
                    observed["selected"][1] and not observed["pair"][1]
                )
                if len(examples[group]) < 2:
                    examples[group].append(q)
        assert not outside
        v = expected[m]
        wins, losses = flips[1], flips[-1]
        stat = v["comparisons"]["pair_vs_selected"]["joint"]
        p = binomial(wins, losses)
        assert (wins, losses) == (stat["wins"], stat["losses"]) and math.isclose(p, stat["exact_p"])
        pvals[m] = p
        for arm, t in totals.items():
            assert all(
                t[k] == v["totals"][arm][k]
                for k in ("joint", "em", "evidence", "paid", "empty", "format_error")
            )
        checks[m] = dict(
            arms=totals,
            transitions=evidence_transitions,
            strict_flips_by_answer=answer_transitions,
            examples=examples,
        )
        if m == "mgrag":
            groups = {
                "before_fifth": [qid for qid, row in raw.items() if len(row["visited"]) < 5],
                "all_five": [qid for qid, row in raw.items() if len(row["visited"]) == 5],
            }
            checks[m]["by_stop"] = {
                name: {
                    "n": len(subset),
                    **{
                        arm: sum(dec[qid]["arms"][arm]["joint"] for qid in subset)
                        for arm in ("selected", "pair")
                    },
                }
                for name, subset in groups.items()
            }
    highest = 0.0
    for i, m in enumerate(sorted(pvals, key=pvals.get)):
        highest = max(highest, min(1.0, (len(METHODS) - i) * pvals[m]))
        assert math.isclose(highest, expected[m]["primary_holm_p"])
    attempts = [u for r in unique.values() for u in r.get("attempt_usage", [r["usage"]])]
    query = load("queries")
    facts = {}
    for p in OUT.glob("facts-*.json.gz"):
        facts.update(load(p.name.split(".")[0]))
    stats = {
        k: dict(
            n=len(rows),
            valid=sum(r["valid"] for r in rows.values()),
            tokens=sum(r["usage"]["total_tokens"] for r in rows.values()),
        )
        for k, rows in [("queries", query), ("new_paragraphs", facts)]
    }
    documents, _ = corpus_inputs()
    represented = {
        (doc["title"], edge["sent_id"]) for doc in documents.values() for edge in doc["triples"]
    }
    titles = {title for title, _, _ in available}
    missing_titles = Counter(
        len({title for title, _ in references} - titles) for _, references in refs.values()
    )
    result = dict(
        n=len(ids),
        covered=len(cut),
        missing_gold_article_counts=missing_titles,
        grounded_edge_mentions=sum(len(doc["triples"]) for doc in documents.values()),
        sentences_attached_to_extracted_facts=len(represented),
        all_gold_sentences_attached_to_extracted_facts=sum(
            set(map(tuple, references)) <= represented for _, references in refs.values()
        ),
        methods=checks,
        extraction=stats,
        unique_reader_inputs=len(unique),
        known_reader_attempts=len(attempts),
        unique_reader_tokens=sum(u["total_tokens"] for u in attempts),
        calibration_tokens=sum(v["total_tokens"] for v in empty.values()),
    )
    (OUT / "diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "Verified",
        len(ids),
        "questions x",
        len(METHODS),
        "methods, exact evidence, paired tests and metered costs",
    )


if __name__ == "__main__":
    verify()
