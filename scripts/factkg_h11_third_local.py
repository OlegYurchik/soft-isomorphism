"""Score predicate choices using each mentioned value's local context with fixed gold anchor IDs."""

import argparse
import json
import pickle
import re
from collections import Counter

from factkg_e1_pilot import digest, read_jsonl, write_jsonl
from factkg_e4_experiment import OnnxRelationEncoder, relation_text
from factkg_h11_third_edge import STOP, WORD, distinct, links, neighbors, pick
from factkg_h11_third_names import compare
from factkg_h11_third_reader import representation
from factkg_h11_third_sample import FACTKG, KG, LOCAL, OUT, requirements, solutions

ARMS = ("names", "words", "context", "local_words", "local_context")


def context_for(q, anchor):
    needle = [t.casefold() for t in WORD.findall(anchor.strip('"'))]
    best = None
    for sent in re.split(r"(?<=[.!?])\s+", q):
        words = WORD.findall(sent.casefold())
        for i, t in enumerate(words):
            for j, u in enumerate(needle):
                if t != u:
                    continue
                size = 1
                while (
                    i + size < len(words)
                    and j + size < len(needle)
                    and words[i + size] == needle[j + size]
                ):
                    size += 1
                if all(w in STOP for w in words[i : i + size]):
                    continue
                nearby = words[max(0, i - 5) : i] + words[i + size : i + size + 5]
                if not nearby:
                    continue
                if best is None or size > best[0]:
                    best = (size, " ".join(nearby))
    return best[1] if best else q


def retrieve(kg, enc, q, anchors, *, arms=ARMS):
    anchors = sorted(anchors)
    contexts = {a: context_for(q, a) for a in anchors}
    common = set.intersection(*(neighbors(kg, [a]) for a in anchors))
    best = {}
    for c in sorted(common):
        edge_sets = [sorted(links(kg, c, [a])) for a in anchors]
        if not all(edge_sets):
            continue
        for arm in arms:
            cost = 0.0
            facts = []
            for a, edges in zip(anchors, edge_sets, strict=True):
                text = contexts[a] if arm.startswith("local_") else q
                tokens = set(WORD.findall(text.casefold())) - STOP
                choices = []
                for t in edges:
                    pred = relation_text(t[1])
                    if arm == "names":
                        sim = 0.0
                    elif arm in ("words", "local_words"):
                        sim = len(tokens.intersection(pred.split()))
                    else:
                        sim = enc.similarity(text, pred)
                    choices.append((-sim, t))
                val, t = min(choices)
                cost += val
                facts.append(t)
            if distinct(facts, c):
                pick(best, arm, (cost, tuple(facts)), facts)
    return {arm: best[arm][1] if arm in best else [] for arm in arms}, contexts


def run():
    ids = json.loads(LOCAL.read_text())
    with (FACTKG / "factkg_train.pickle").open("rb") as stream:
        raw = {digest(q): (q, r) for q, r in pickle.load(stream).items()}
    with KG.open("rb") as stream:
        kg = pickle.load(stream)
    enc = OnnxRelationEncoder()
    rows = []
    for i in ids:
        q, r = raw[i]
        required = requirements(r)
        arms, contexts = retrieve(kg, enc, q, required.keys())
        centres = sorted(c for c in solutions(kg, required) if c and not c.startswith('"'))
        rows.append(
            dict(
                id=i,
                text=q,
                gold=r["Label"][0],
                required=required,
                solutions=centres,
                contexts=contexts,
                arms=arms,
            )
        )
    write_jsonl(OUT / "local-cases.jsonl", rows)


def score():
    data = read_jsonl(OUT / "local-cases.jsonl")
    if [r["id"] for r in data] != json.loads(LOCAL.read_text()):
        raise ValueError("Frozen cohort mismatch")
    out = dict(positive=sum(r["gold"] for r in data), negative=sum(not r["gold"] for r in data))
    exact = {}
    for a in ARMS:
        classes = {
            r["id"]: representation(r["arms"][a], r["required"], r["solutions"])
            for r in data
            if r["gold"]
        }
        exact[a] = {i for i, x in classes.items() if x == "exact"}
        out[a] = dict(
            classifications=dict(Counter(classes.values())),
            positive_issued=sum(bool(r["arms"][a]) for r in data if r["gold"]),
            negative_issued=sum(bool(r["arms"][a]) for r in data if not r["gold"]),
        )
    out["local_vs"] = {
        a: compare(exact["local_context"], exact[a]) for a in ARMS if a != "local_context"
    }
    (OUT / "local-summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("run", "score"))
    if cli.parse_args().step == "run":
        run()
    score()
