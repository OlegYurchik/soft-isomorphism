"""Look for a typed, same-name rival supported by a second entity and a matching relation."""

import argparse
import json
import re
from collections import defaultdict

from factkg_e1_pilot import read_jsonl, write_jsonl
from factkg_e4_experiment import OnnxRelationEncoder, relation_text
from factkg_h11_contradiction import (
    FRESH,
    HOLDOUT,
    OUT,
    TYPE_PREDICATES,
    aliases,
    by_id,
    mentioned,
    predicate_key,
    right_tail,
    tally,
    words,
)

KINDS = set(
    "aircraft airplane airport album astronaut athlete author band baseball basketball book "
    "building car city club college company country director district engine episode film "
    "filmmaker "
    "footballer football ground hospital hotel lake language magazine military mountain movie "
    "musician novel player poet politician president railway river school series ship singer "
    "single song stadium station team television town train university "
    "vessel village writer".split()
)


def nearby_kinds(claim, literal):
    text = words(claim).split()
    name = words(literal).split()
    if not name:
        return set()
    result = set()
    for i in range(len(text) - len(name) + 1):
        if text[i : i + len(name)] == name:
            result.update(text[max(0, i - 6) : i])
            result.update(text[i + len(name) : i + len(name) + 6])
    return result & KINDS


def analyse(pool, match, similarity):
    triples = pool["pool_triples"]
    incident = defaultdict(list)
    kinds = defaultdict(set)
    for t in triples:
        s, o = t["source"], t["target"]
        incident[s].append((True, t, o))
        incident[o].append((False, t, s))
        if predicate_key(t) in TYPE_PREDICATES:
            kinds[s].update(words(o).split())
    indexed = defaultdict(set)
    for entity in incident:
        if entity.startswith('"'):
            continue
        for alias in aliases(entity):
            indexed[alias].add(entity)
        qualifier = re.search(r"\(([^()]*)\)$", entity)
        if qualifier:
            kinds[entity].update(words(qualifier[1]).split())
    graph = pool["graph"]
    labels = {n["id"]: n["label"] for n in graph["nodes"]}
    evidence_vertices = {t[key] for t in match["evidence"] for key in ("source", "target")}
    trace = {"name_rival": False, "typed_rival": False, "linked_rival": False, "witnesses": []}
    for node, label in labels.items():
        old = match["mapping"].get(node)
        if (
            not old
            or old not in evidence_vertices
            or old.startswith('"')
            or not mentioned(label, pool["text"])
        ):
            continue
        rivals = indexed[words(label)] - {old}
        trace["name_rival"] |= bool(rivals)
        expected = nearby_kinds(pool["text"], label)
        typed = [x for x in sorted(rivals) if expected & kinds[x]]
        trace["typed_rival"] |= bool(typed)
        if not typed:
            continue
        neighbours = []
        for edge in graph["edges"]:
            for end, other in (("source", "target"), ("target", "source")):
                if (
                    edge[end] == node
                    and edge[other] != node
                    and mentioned(labels[edge[other]], pool["text"])
                ):
                    neighbours.append(
                        (end == "source", words(labels[edge[other]]), edge["relation"])
                    )
        witnesses = {}
        for candidate in [*typed, old]:
            if not expected & kinds[candidate]:
                continue
            for outgoing, t, target in incident[candidate]:
                for forward, name, relation in neighbours:
                    if forward != outgoing or name not in aliases(target):
                        continue
                    cosine = similarity(relation_text(relation), relation_text(t["relation"]))
                    if cosine >= 0.60 and (
                        candidate not in witnesses or cosine > witnesses[candidate]["cosine"]
                    ):
                        witnesses[candidate] = dict(
                            candidate=candidate,
                            types=sorted(expected & kinds[candidate]),
                            fact=t,
                            query_relation=relation,
                            cosine=cosine,
                        )
        qualifying = [witnesses[x] for x in typed if x in witnesses]
        trace["linked_rival"] |= bool(qualifying)
        if old not in witnesses and len(qualifying) == 1:
            trace["witnesses"].append(dict(query_node=node, old=old, **qualifying[0]))
    return trace


def find(split):
    run = HOLDOUT if split == "holdout" else FRESH
    rows = read_jsonl(OUT / f"{split}-cases.jsonl")
    ids = {r["id"] for r in rows if "facts" in r}
    matches = by_id(run / "match/full.jsonl")
    encoder = None

    def similarity(q, relation):
        nonlocal encoder
        if encoder is None:
            encoder = OnnxRelationEncoder()
        return encoder.similarity(q, relation)

    records = []
    with (run / "pools/candidate-pools.jsonl").open() as stream:
        for line in stream:
            pool = json.loads(line)
            if pool["id"] in ids:
                records.append(
                    dict(id=pool["id"], **analyse(pool, matches[pool["id"]]["match"], similarity))
                )
    if len(records) != len(ids) or {r["id"] for r in records} != ids:
        raise ValueError("Unpaired candidate pools")
    write_jsonl(OUT / f"{split}-rivals.jsonl", records)


def score(split):
    rows = read_jsonl(OUT / f"{split}-cases.jsonl")
    trace = by_id(OUT / f"{split}-rivals.jsonl")
    if set(trace) != {r["id"] for r in rows if "facts" in r}:
        raise ValueError("Incomplete rival traces")
    removed = {i for i, t in trace.items() if t["witnesses"]}
    valid = sum(r["id"] in trace and r["gold"] == "FALSE" for r in rows)
    errors = len(trace) - valid
    lost = sum(r["id"] in removed and r["gold"] == "FALSE" for r in rows)
    avoided = len(removed) - lost
    p = right_tail(len(trace), errors, len(removed), avoided)
    summary = dict(
        **tally(
            ["UNKNOWN" if r["id"] in removed else r["h11"] for r in rows], [r["gold"] for r in rows]
        ),
        n=len(rows),
        eligible=len(trace),
        prevented=avoided,
        lost=lost,
        stages={
            k: sum(r[k] for r in trace.values())
            for k in ("name_rival", "typed_rival", "linked_rival")
        },
        veto_count=len(removed),
        extra_generative_tokens=0,
        random_p=p,
        passed=bool(
            errors
            and valid
            and avoided / errors >= 0.3
            and (valid - lost) / valid >= 0.8
            and p < 0.05
        ),
    )
    (OUT / f"{split}-rival-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("find", "score"))
    cli.add_argument("--split", choices=("holdout", "development"), default="holdout")
    args = cli.parse_args()
    {"find": find, "score": score}[args.step](args.split)
