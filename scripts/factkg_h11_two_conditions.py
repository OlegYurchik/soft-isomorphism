"""Freeze and evaluate a matched two-edge FactKG retrieval experiment."""

import argparse
import itertools
import json
import pickle
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from factkg_e1_pilot import digest, read_jsonl, write_jsonl
from factkg_e4_experiment import OnnxRelationEncoder, relation_text
from factkg_h11_semantic_proof import MODEL, SYSTEM, grade, packet_item, paired, validate_result
from factkg_h11_third_edge import STOP, WORD, physical
from factkg_h11_third_sample import FACTKG, KG

OUT = Path("docs/benchmarks/h11-two-conditions")
MANIFEST = Path("configs/splits/factkg-h11-two-conditions.json")
ARMS = ("whole_path", "whole_edges", "conditions")
BOUNDARY = re.compile(r"[,;:.!?]|\b(?:and|but|whose|who|which|where|while|that)\b", re.I)
FORMAT_EXAMPLES = (
    "I know! The Pakistan Civil Aviation Authority governs the airport in Pakistan.",
    "Yes, it's located in Ashmyany and has a runway length of 2900.",
    "an automobile assembling in Iran: Kerman and Lancia Thema are not related!",
    "A country is not led by Sergey Naryshkin, but Aleksandr Chumakov is dead.",
    "The runway length of an airport in Wrocław exhibition ground is 3,310.",
    "The government agency which is located at Jinnah International airport, "
    "is the operating organisation of the Allama Iqbal International Airport.",
    "a soccer player played for Al Shorta SC and Al-Quwa Al-Jawiya.",
    "A soccer player, whose club is Esteghlal Ahvaz F C. plays for Al-Naft.",
    "A soccer player is a player forSteel Azin F.C. and also PAS Tehran FC.",
)


def inverse(prop):
    return prop[1:] if prop.startswith("~") else "~" + prop


def routes(row, anchors):
    ev = row.get("Evidence", {})
    if len(anchors) != 2 or set(ev) != set(anchors):
        return []
    a, b = anchors
    return sorted(
        {
            (p, q)
            for path in ev[a]
            if len(path) == 2
            for p, q in [path]
            if p.lstrip("~") != q.lstrip("~") and [inverse(q), inverse(p)] in ev[b]
        }
    )


def load_split(split):
    with (FACTKG / f"factkg_{split}.pickle").open("rb") as stream:
        return pickle.load(stream)


def freeze():
    dev = load_split("dev")
    old = set(sorted(map(digest, dev))[:2000])
    old.update(map(digest, FORMAT_EXAMPLES))
    for suffix in (
        "e1",
        "h11-contradiction-300",
        "h11-endpoint-type",
        "h11-role-evidence",
        "h11-shared-vertex-180",
        "h11-third-edge",
        "h11-third-edge-local",
        "h11-third-edge-normalized",
        "h11-third-edge-reserve",
    ):
        path = MANIFEST.with_name(f"factkg-{suffix}.json")
        data = json.loads(path.read_text())
        entries = itertools.chain.from_iterable(data.values()) if isinstance(data, dict) else data
        old.update(r if isinstance(r, str) else r["id"] for r in entries)
    for r in read_jsonl(OUT.parent / "h11-cost-gate/cases.jsonl"):
        old.add(r["id"])
    for r in read_jsonl(OUT.parent / "h11-sport-paths/cases.jsonl"):
        old.update(digest(q) for q, _ in r["claims"])
    other_texts = set()
    blocked_pairs = set()
    for name in ("dev", "train", "test"):
        data = dev if name == "dev" else load_split(name)
        if name != "dev":
            other_texts.update(data)
        blocked_pairs.update(
            tuple(sorted(r["Entity_set"])) for q, r in data.items() if digest(q) in old
        )
    with KG.open("rb") as stream:
        kg = pickle.load(stream)
    occupied = set()
    counts = Counter()
    records = []
    for q in sorted(dev, key=lambda x: digest("two-conditions-v1/" + x)):
        r = dev[q]
        anchors = tuple(sorted(set(r["Entity_set"])))
        gold = r["Label"][0]
        if (
            counts[gold] >= 60
            or digest(q) in old
            or q in other_texts
            or anchors in blocked_pairs
            or occupied.intersection(anchors)
        ):
            continue
        reference = routes(r, anchors)
        if not reference:
            continue
        a, b = anchors
        centres = set()
        for p, s in reference:
            centres.update(
                set(kg.get(a, {}).get(p, ())).intersection(kg.get(b, {}).get(inverse(s), ()))
            )
        centres.difference_update(anchors)
        if occupied.intersection(centres):
            continue
        occupied.update(anchors)
        occupied.update(centres)
        counts[gold] += 1
        records.append(dict(id=digest(q), anchors=anchors, annotated_centres=sorted(centres)))
        if min(counts[True], counts[False]) == 60:
            break
    encoded = json.dumps(records, ensure_ascii=False, indent=2) + "\n"
    if MANIFEST.exists() and MANIFEST.read_text() != encoded:
        raise ValueError("Frozen cohort changed")
    MANIFEST.write_text(encoded)
    print(dict(counts), flush=True)


def split_text(text, anchors):
    words = list(WORD.finditer(text))
    if len(words) < 2:
        return None
    tokens = [m[0].casefold() for m in words]
    spans = []
    for anchor in anchors:
        name = WORD.findall(anchor.casefold())
        hit = SequenceMatcher(None, tokens, name, autojunk=False).find_longest_match()
        spans.append(
            (hit.a, hit.a + hit.size)
            if any(w not in STOP for w in tokens[hit.a : hit.a + hit.size])
            else None
        )
    lo, hi = 1, len(tokens) - 1
    order = None
    if all(spans):
        i, j = sorted((0, 1), key=lambda k: spans[k])
        if spans[i][1] <= spans[j][0]:
            lo, hi, order = spans[i][1], spans[j][0], (i, j)

    def rank(k):
        sep = text[words[k - 1].end() : words[k].start()] + words[k][0]
        return (not bool(BOUNDARY.search(sep)), abs(2 * k - lo - hi), k)

    cut = words[min(range(lo, hi + 1), key=rank)].start()
    return (text[:cut].strip(), text[cut:].strip()), order


def outward(kg, anchor):
    result = {}
    for p, nodes in kg.get(anchor, {}).items():
        for node in nodes:
            if node and not node.startswith('"') and node != anchor:
                result.setdefault(node, set()).add(p)
    return result


def candidates(kg, anchors):
    a, b = anchors
    left, right = outward(kg, a), outward(kg, b)
    for c in sorted(left.keys() & right.keys() - {a, b}):
        for p, q in itertools.product(sorted(left[c]), sorted(right[c])):
            yield (physical(c, a, p), physical(c, b, q)), (p, inverse(q))


def render(t):
    return " ".join(relation_text(x.strip('"')) for x in t)


def rank(kg, enc, text, anchors):
    paths = list(candidates(kg, anchors))
    parts = split_text(text, anchors)
    winners = {}
    phrases = [(render(es[0]), render(es[1])) for es, _ in paths]
    enc.encode_many(
        {
            text,
            *(parts[0] if parts else ()),
            *(s for pair in phrases for s in (*pair, ". ".join(pair))),
        }
    )
    for (facts, props), (x, y) in zip(paths, phrases, strict=True):
        whole = enc.similarity(text, x + ". " + y)
        scores = {
            "whole_path": (whole,),
            "whole_edges": ((enc.similarity(text, x) + enc.similarity(text, y)) / 2,),
        }
        if parts:
            (u, v), order = parts
            edge = (x, y)
            scores["conditions"] = max(
                (min(f, g), f + g)
                for i, j in ([order] if order else [(0, 1), (1, 0)])
                for f, g in [(enc.similarity(u, edge[i]), enc.similarity(v, edge[j]))]
            )
        else:
            scores["conditions"] = (whole,)
        for arm, score in scores.items():
            key = (tuple(-s for s in score), facts)
            if arm not in winners or key < winners[arm][0]:
                winners[arm] = (key, facts, props)
    return parts, len(paths), {a: winners[a][1:] if a in winners else ([], []) for a in ARMS}


def run():
    manifest = json.loads(MANIFEST.read_text())
    dev = {digest(q): (q, r) for q, r in load_split("dev").items()}
    with KG.open("rb") as stream:
        kg = pickle.load(stream)
    enc = OnnxRelationEncoder()
    result = []
    for entry in manifest:
        uid, anchors = entry["id"], entry["anchors"]
        text, r = dev[uid]
        parts, size, arms = rank(kg, enc, text, anchors)
        ref = routes(r, anchors)
        result.append(
            dict(
                id=uid,
                claim=text,
                anchors=anchors,
                gold=r["Label"][0],
                types=r["types"],
                split=parts,
                candidates=size,
                arms={a: fs for a, (fs, _) in arms.items()},
                exact={a: bool(fs) and tuple(ps) in ref for a, (fs, ps) in arms.items()},
            )
        )
    write_jsonl(OUT / "cases.jsonl", result)


def inputs():
    data = read_jsonl(OUT / "cases.jsonl")
    if [r["id"] for r in data] != [r["id"] for r in json.loads(MANIFEST.read_text())]:
        raise ValueError("Frozen cohort mismatch")
    pool, refs = {}, {}
    for r in data:
        refs[r["id"]] = {}
        for arm in ARMS:
            fs = r["arms"][arm]
            if len(fs) != (2 if r["candidates"] else 0):
                raise ValueError("Evidence budget mismatch")
            item = packet_item(r["claim"], fs)
            pool[item["key"]] = item
            refs[r["id"]][arm] = item["key"]
    return data, pool, refs


def score():
    data, pool, refs = inputs()
    records = read_jsonl(OUT / "qwen.jsonl")
    js = {r["key"]: r for r in records}
    if (
        len(js) != len(records)
        or set(js) != set(pool)
        or any(r["version"] != digest(SYSTEM + MODEL) for r in records)
    ):
        raise ValueError("Incomplete or incompatible reviewer cache")
    for record in records:
        validate_result(record)
    result = {}
    for gold, name in [(True, "positive"), (False, "negative")]:
        subset = [r for r in data if r["gold"] == gold]
        pairs = [refs[r["id"]] for r in subset]
        result[name] = dict(
            n=len(subset),
            issued=sum(bool(r["candidates"]) for r in subset),
            labels={a: dict(Counter(js[v[a]]["label"] for v in pairs)) for a in ARMS},
            exact={a: sum(r["exact"][a] for r in subset) for a in ARMS},
            vs={
                a: dict(
                    **paired(js, pairs, "conditions", a),
                    different=sum(v[a] != v["conditions"] for v in pairs),
                )
                for a in ARMS[:2]
            },
        )
    result["judge"] = dict(
        model=MODEL,
        unique=len(js),
        requests=sum(bool(v["facts"]) for v in pool.values()),
        tokens=sum(r["tokens"] for r in records),
    )
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("freeze", "run", "judge", "score"))
    step = cli.parse_args().step
    if step == "judge":
        _, pool, _ = inputs()
        with (OUT / "qwen.jsonl").open("a") as f:
            grade(pool, f)
    else:
        {"freeze": freeze, "run": run, "score": score}[step]()
