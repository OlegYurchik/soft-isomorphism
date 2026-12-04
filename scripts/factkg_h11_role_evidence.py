"""Check whether one targeted fact can support an explicit occupational role."""

import argparse
import json
import pickle
import re
from collections import Counter
from pathlib import Path

from factkg_e1_pilot import digest, read_jsonl, write_jsonl
from factkg_e4_experiment import OnnxRelationEncoder, relation_text
from factkg_h11_semantic_proof import MODEL, SYSTEM, grade, packet_item, paired, write_review
from factkg_h11_third_local import retrieve as rank_relations
from factkg_h11_third_sample import FACTKG, KG, requirements, solutions
from factkg_h11_third_sample import OUT as PRIOR
from factkg_h11_type_probe import exclude

OUT = Path("docs/benchmarks/h11-role-evidence")
MANIFEST = Path("configs/splits/factkg-h11-role-evidence.json")
ROLE = re.compile(
    r"^(?:(?:well|yes),?\s+)?(?:an?|the|this|that)\s+"
    r"(member of parliament|soccer manager|soccer player|footballer|ice hockey player|"
    r"hockey player|basketball player|president|politician|architect|writer|astronaut|"
    r"musician|musical artist|singer|scientist|actor)\b",
    re.I,
)
PROPERTIES = {
    "occupation",
    "office",
    "profession",
    "position",
    "title",
    "type",
    "rdf:type",
    "class",
    "sport",
    "current position",
    "background",
    "instrument",
    "field",
    "discipline",
    "order in office",
}
ARMS = ("base", "claim", "role", "role_properties")


def select(kg, train):
    splits = {
        s: pickle.loads((FACTKG / f"factkg_{s}.pickle").read_bytes()) for s in ("dev", "test")
    }
    blocked_texts = set(splits["dev"]) | set(splits["test"])
    groups = {frozenset(r["Entity_set"]) for r in splits["dev"].values()}
    centres = exclude(kg)
    centres.update(
        r["subject"]
        for r in json.loads((PRIOR.parent / "h11-endpoint-type/probe-manifest.json").read_text())
    )
    for r in splits["dev"].values():
        spec = requirements(r)
        if spec:
            centres.update(solutions(kg, spec))
    for f in ("dev", "train", "normalized", "local"):
        for r in read_jsonl(PRIOR / f"{f}-cases.jsonl"):
            groups.add(frozenset(r["required"]))
            centres.update(r["solutions"])
            blocked_texts.add(r["text"])
    counts = Counter()
    ids = []
    for q in sorted(train, key=lambda s: digest("role-evidence-v1/" + s)):
        r = train[q]
        label = r["Label"][0]
        if counts[label] >= 60 or q in blocked_texts or not ROLE.match(q):
            continue
        spec = requirements(r)
        if not spec or frozenset(spec) in groups:
            continue
        people = solutions(kg, spec)
        if centres & people:
            continue
        centres.update(people)
        groups.add(frozenset(spec))
        counts[label] += 1
        ids.append(digest(q))
        if min(counts[True], counts[False]) == 60:
            break
    return ids


def base_facts(kg, encoder, claim, anchors):
    ranked, _ = rank_relations(kg, encoder, claim, anchors, arms=("words",))
    facts = ranked["words"]
    if not facts:
        return None, []
    (centre,) = set.intersection(*({s, o} for s, _, o in facts))
    return centre, facts


def extend(kg, encoder, claim, role, centre, base):
    arms = {a: list(base) for a in ARMS}
    if not centre:
        return arms
    old = set(base)
    pool = sorted(
        {
            (centre, p, v)
            for p, values in kg[centre].items()
            if not p.startswith("~")
            for v in values
            if v and v != centre and (centre, p, v) not in old
        }
    )
    if not pool:
        return arms

    def phrase(t):
        return relation_text(t[1]) + " " + relation_text(t[2].strip('"'))

    encoded = {t: phrase(t) for t in pool}
    encoder.encode_many({claim, role, *encoded.values()})

    def choose(text, items):
        return min(items, key=lambda t: (-encoder.similarity(text, encoded[t]), t))

    fields = [t for t in pool if relation_text(t[1]) in PROPERTIES]
    arms["claim"].append(choose(claim, pool))
    hit = choose(role, pool)
    arms["role"].append(hit)
    arms["role_properties"].append(choose(role, fields) if fields else hit)
    return arms


def retrieve():
    with KG.open("rb") as stream:
        kg = pickle.load(stream)
    train = pickle.loads((FACTKG / "factkg_train.pickle").read_bytes())
    ids = select(kg, train)
    if MANIFEST.exists() and json.loads(MANIFEST.read_text()) != ids:
        raise ValueError("Frozen cohort changed")
    MANIFEST.write_text(json.dumps(ids, indent=2) + "\n")
    lookup = {digest(q): (q, r) for q, r in train.items()}
    enc = OnnxRelationEncoder()
    out = []
    for i in ids:
        q, r = lookup[i]
        spec = requirements(r)
        centre, base = base_facts(kg, enc, q, list(spec))
        role = ROLE.match(q)[1].lower()
        out.append(
            dict(
                id=i,
                claim=q,
                role=role,
                anchors=sorted(spec),
                centre=centre,
                arms=extend(kg, enc, q, role, centre, base),
                gold=r["Label"][0],
                annotated_centres=sorted(solutions(kg, spec)),
            )
        )
    write_jsonl(OUT / "cases.jsonl", out)
    demos = {}
    for i, role in (("87241df96", "member of parliament"), ("f18553d5b", "president")):
        r = next(r for r in read_jsonl(PRIOR / "reader-cases.jsonl") if r["id"].startswith(i))
        facts = [
            tuple(t[k] for k in ("source", "relation", "target"))
            for t in r["arms"]["context"]["evidence"]
        ]
        common = set.intersection(*({t[0], t[2]} for t in facts))
        (centre,) = common
        demos[i] = dict(
            claim=r["text"], centre=centre, arms=extend(kg, enc, r["text"], role, centre, facts)
        )
    (OUT / "examples.json").write_text(json.dumps(demos, indent=2) + "\n")


def inputs():
    rows = read_jsonl(OUT / "cases.jsonl")
    if [r["id"] for r in rows] != json.loads(MANIFEST.read_text()):
        raise ValueError("Cohort mismatch")
    pool = {}
    links_by_id = {}
    for r in rows:
        base = r["arms"]["base"]
        sizes = {len(r["arms"][a]) for a in ARMS[1:]}
        if (
            digest(r["claim"]) != r["id"]
            or len(sizes) != 1
            or not sizes.issubset({len(base), len(base) + 1})
            or any(r["arms"][a][: len(base)] != base for a in ARMS[1:])
            or any(len(set(map(tuple, fs))) != len(fs) for fs in r["arms"].values())
        ):
            raise ValueError("Unpaired facts, budget or claim")
        refs = {}
        for a in ARMS:
            item = packet_item(r["claim"], r["arms"][a])
            refs[a] = item["key"]
            pool[item["key"]] = item
        links_by_id[r["id"]] = refs
    return rows, links_by_id, pool


def score():
    data, refs, pool = inputs()
    judgments = read_jsonl(OUT / "qwen.jsonl")
    js = {r["key"]: r for r in judgments}
    if (
        len(js) != len(judgments)
        or set(pool) != set(js)
        or any(r["version"] != digest(SYSTEM + MODEL) for r in js.values())
    ):
        raise ValueError("Incomplete paired evaluation")
    pos = [r for r in data if r["gold"]]
    neg = [r for r in data if not r["gold"]]
    report = dict(
        positive=len(pos),
        negative=len(neg),
        roles=dict(Counter(r["role"] for r in pos)),
        base_positive=sum(bool(r["centre"]) for r in pos),
        correct_centre=sum(r["centre"] in r["annotated_centres"] for r in pos),
        arms={},
    )
    for a in ARMS:
        report["arms"][a] = dict(
            positive=dict(Counter(js[refs[r["id"]][a]]["label"] for r in pos)),
            negative=dict(Counter(js[refs[r["id"]][a]]["label"] for r in neg)),
            issued_negative=sum(bool(r["arms"][a]) for r in neg),
        )
    report["paired"] = {
        a: paired(js, [refs[r["id"]] for r in pos], "role_properties", a) for a in ARMS[:-1]
    }
    report["distinct_from_role_only"] = sum(
        r["role_properties"] != r["role"] for r in refs.values()
    )
    diff = [r for r in refs.values() if len(set(r.values())) > 1]
    write_review(OUT / "review.tsv", [pool[k] for k in {v for r in diff for v in r.values()}])
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def order_check(run):
    _, refs, pool = inputs()
    jobs = {}
    permuted = {}
    for key, item in pool.items():
        if not item["facts"]:
            continue
        jobs[key] = item
        facts = item["facts"][::-1]
        other = digest(json.dumps([item["claim"], facts], ensure_ascii=False))
        permuted[key] = other
        jobs[other] = dict(key=other, claim=item["claim"], facts=facts)
    path = OUT / "order-check.jsonl"
    if run:
        with path.open("a") as stream:
            grade(jobs, stream)

    def votes(path, expected):
        rows = read_jsonl(path)
        out = {r["key"]: r["label"] == "S" for r in rows}
        if (
            len(out) != len(rows)
            or out.keys() != expected.keys()
            or any(r["version"] != digest(SYSTEM + MODEL) for r in rows)
        ):
            raise ValueError("Incomplete order check")
        return out

    original = votes(OUT / "qwen.jsonl", pool)
    fresh = votes(path, jobs)
    audit = dict(
        unique_nonempty=len(permuted),
        repeat_flips=sum(original[k] != fresh[k] for k in permuted),
        order_flips=sum(fresh[k] != fresh[v] for k, v in permuted.items()),
        arms={},
    )
    for a in ARMS:
        issued = [r[a] for r in refs.values() if r[a] in permuted]
        audit["arms"][a] = dict(
            issued=len(issued),
            original=sum(original[k] for k in issued),
            repeat=sum(fresh[k] for k in issued),
            reversed=sum(fresh[permuted[k]] for k in issued),
        )
    (OUT / "order-summary.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("retrieve", "judge", "score", "order", "order-score"))
    step = cli.parse_args().step
    if step == "retrieve":
        retrieve()
    elif step == "judge":
        with (OUT / "qwen.jsonl").open("a") as stream:
            grade(inputs()[2], stream)
    elif step in ("order", "order-score"):
        order_check(step == "order")
    else:
        score()
