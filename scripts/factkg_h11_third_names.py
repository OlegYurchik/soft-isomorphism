"""Audit surface normalization with unchanged graph search and disjoint annotated objects."""

import argparse
import itertools
import json
import pickle
import re
import unicodedata
from collections import defaultdict
from datetime import date
from decimal import Decimal

from factkg_e1_pilot import digest, read_jsonl, write_jsonl
from factkg_e4_experiment import OnnxRelationEncoder
from factkg_h11_shared_vertex import iso_date
from factkg_h11_third_edge import STOP, WORD, lexicon, mentions, text_search
from factkg_h11_third_eval import exact_witness
from factkg_h11_third_sample import FACTKG, KG, LOCAL, NORMALIZED, OUT, requirements, solutions
from hotpotqa_compare import exact_binary_pvalue

NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
MONTH = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    re.I,
)


def canonical(label):
    label = label.strip('"').replace("_", " ").strip()
    if NUMBER.fullmatch(label):
        value = format(Decimal(label.replace(",", "")), "f")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
        return "number " + value
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", label):
        try:
            return "date " + date.fromisoformat(label).isoformat()
        except ValueError:
            pass
    if MONTH.search(label) and re.search(r"\b\d{4}\b", label):
        d = iso_date(re.sub(r"\s+of\s+", " ", label, flags=re.I))
        if d:
            return "date " + d
    clean = "".join(
        ch
        for ch in unicodedata.normalize("NFKD", label.casefold())
        if not unicodedata.combining(ch)
    )
    clean = re.sub(
        r"\b[a-z]\.(?:\s*[a-z]\.)*\s*[a-z]\b\.?",
        lambda m: m[0].replace(".", "").replace(" ", "") + " ",
        clean,
    )
    return " ".join(WORD.findall(clean))


def raw_spans(q):
    tokens = list(WORD.finditer(q))
    for i, first in enumerate(tokens):
        for j in range(i, min(i + 10, len(tokens))):
            part = q[first.start() : tokens[j].end()]
            # Reject a number slice immediately preceded by a minus rather than flipping its sign.
            if first.start() and q[first.start() - 1] in "+-" and first[0].isdigit():
                if first.start() >= 2 and q[first.start() - 2].isalnum():
                    part = ""
                else:
                    part = q[first.start() - 1 : tokens[j].end()]
            if any(
                w[0].casefold() not in STOP
                and (w[0][0].isupper() or any(ch.isdigit() for ch in w[0]))
                for w in tokens[i : j + 1]
            ):
                yield (
                    i,
                    j + 1,
                    " ".join(w[0].casefold() for w in tokens[i : j + 1]),
                    canonical(part),
                )


def extra_index(kg, claims):
    wanted = {k for q in claims for *_, k in raw_spans(q) if k}
    variants = defaultdict(list)
    for a in kg:
        k = canonical(a)
        if k in wanted:
            variants[k].append(a)
    return {k: sorted(v, key=lambda a: (a.startswith('"'), a))[:6] for k, v in variants.items()}


def expanded_mentions(q, base, extra):
    items = []
    for i, j, name, k in raw_spans(q):
        ids = list(dict.fromkeys([*base.get(name, ()), *extra.get(k, ())]))[:6]
        if ids:
            items.append((i, j, name, ids))
    return sorted(items, key=lambda m: (-(m[1] - m[0]), -len(m[2]), m[0], m[2]))[:12]


def covers(items, required):
    for group in itertools.combinations(sorted(items), 3):
        if any(a[1] > b[0] for a, b in zip(group, group[1:])):
            continue
        if any(
            all(a in item[3] for a, item in zip(order, group, strict=True))
            for order in itertools.permutations(required)
        ):
            return True
    return False


def compare(left, right):
    wins = len(left - right)
    losses = len(right - left)
    return dict(wins=wins, losses=losses, p=exact_binary_pvalue(wins, losses))


def calculate(rows):
    pos = [r for r in rows if r["gold"]]
    neg = [r for r in rows if not r["gold"]]
    result = dict(positive=len(pos), negative=len(neg))
    found = {}
    for mode in ("original", "normalized", "gold_names"):
        found[mode] = {r["id"] for r in pos if r["coverage"][mode]}
        result[mode] = dict(names_available=len(found[mode]), arms={})
        for arm in ("names", "words", "context"):
            key = (mode, arm)
            found[key] = {
                r["id"] for r in pos if exact_witness(r[mode][arm], r["required"], r["solutions"])
            }
            result[mode]["arms"][arm] = dict(
                exact=len(found[key]),
                positive_issued=sum(bool(r[mode][arm]) for r in pos),
                negative_issued=sum(bool(r[mode][arm]) for r in neg),
            )
    result["paired"] = {"node_coverage": compare(found["normalized"], found["original"])}
    for mode, arm in (("original", "context"), ("normalized", "words"), ("normalized", "names")):
        result["paired"][mode + "_" + arm] = compare(
            found["normalized", "context"], found[mode, arm]
        )
    return result


def run(manifest, prefix):
    ids = json.loads(manifest.read_text())
    with (FACTKG / "factkg_train.pickle").open("rb") as stream:
        raw = {digest(q): (q, r) for q, r in pickle.load(stream).items()}
    qs = [raw[i][0] for i in ids]
    with KG.open("rb") as stream:
        kg = pickle.load(stream)
    enc = OnnxRelationEncoder()
    base = lexicon(kg, qs)
    extra = extra_index(kg, qs)
    rows = []
    for i in ids:
        q, meta = raw[i]
        items = {"original": mentions(q, base), "normalized": expanded_mentions(q, base, extra)}
        arms = {m: text_search(kg, enc, q, v) for m, v in items.items()}
        required = requirements(meta)
        centres = sorted(c for c in solutions(kg, required) if c and not c.startswith('"'))
        # Gold IDs are used only in this separately marked diagnostic and for evaluation.
        items["gold_names"] = [(j, j + 1, a, [a]) for j, a in enumerate(sorted(required))]
        arms["gold_names"] = text_search(kg, enc, q, items["gold_names"])
        rows.append(
            dict(
                id=i,
                text=q,
                gold=meta["Label"][0],
                required=required,
                solutions=centres,
                coverage={m: covers(v, required) for m, v in items.items()},
                **arms,
            )
        )
    write_jsonl(OUT / f"{prefix}-cases.jsonl", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("run", "score"))
    cli.add_argument("--replicate", action="store_true")
    args = cli.parse_args()
    manifest, prefix = (LOCAL, "replication") if args.replicate else (NORMALIZED, "normalized")
    if args.step == "run":
        run(manifest, prefix)
    rows = read_jsonl(OUT / f"{prefix}-cases.jsonl")
    if [r["id"] for r in rows] != json.loads(manifest.read_text()):
        raise ValueError("Frozen cohort mismatch")
    result = calculate(rows)
    (OUT / f"{prefix}-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
