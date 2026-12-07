"""Freeze natural FactKG claims with three independently scorable anchor relations."""

import json
import pickle
from pathlib import Path

from factkg_e1_pilot import digest, read_jsonl
from factkg_h11_shared_sample import MANIFEST as SHARED
from factkg_h11_type_probe import exclude
from factkg_h11_type_sample import FACTKG, KG, PRIOR_300
from factkg_h11_type_sample import MANIFEST as TYPED

OUT = Path("docs/benchmarks/h11-third-edge")
WORK = Path("data/evaluation/h11-third-edge")
MANIFEST = Path("configs/splits/factkg-h11-third-edge.json")


def requirements(entry):
    evidence = entry.get("Evidence", {})
    if len(evidence) != 3 or any(
        not paths or any(len(p) != 2 for p in paths) or len({p[0] for p in paths}) != 1
        for paths in evidence.values()
    ):
        return {}
    return {a: paths[0][0] for a, paths in evidence.items()}


def solutions(kg, spec):
    return set.intersection(*(set(kg.get(a, {}).get(p, ())) for a, p in spec.items())) - set(spec)


RESERVE = MANIFEST.with_name("factkg-h11-third-edge-reserve.json")


NORMALIZED = MANIFEST.with_name("factkg-h11-third-edge-normalized.json")


LOCAL = MANIFEST.with_name("factkg-h11-third-edge-local.json")


def freeze(split, manifest):
    with KG.open("rb") as stream:
        kg = pickle.load(stream)
    splits = {
        s: pickle.loads((FACTKG / f"factkg_{s}.pickle").read_bytes())
        for s in ("train", "dev", "test")
    }
    dev = splits["dev"]
    used = set(json.loads(SHARED.read_text()) + json.loads(PRIOR_300.read_text()))
    used.update(r["id"] for r in json.loads(TYPED.read_text()))
    used.update(sorted(digest(q) for q in dev)[:2000])
    used.update(r["id"] for r in read_jsonl(OUT.parent / "h11-cost-gate/cases.jsonl"))
    for ids in json.loads(Path("configs/splits/factkg-e1.json").read_text()).values():
        used.update(ids)
    groups = {
        frozenset(r["Entity_set"])
        for d in splits.values()
        for q, r in d.items()
        if digest(q) in used
    }
    centres = exclude(kg)
    centres.update(
        r["subject"]
        for r in json.loads((OUT.parent / "h11-endpoint-type/probe-manifest.json").read_text())
    )
    if split == "train":
        groups.update(frozenset(r["Entity_set"]) for r in dev.values())
        for row in dev.values():
            spec = requirements(row)
            if spec:
                centres.update(solutions(kg, spec))
    salt = "h11-third-edge-v1"
    if manifest in (NORMALIZED, LOCAL):
        previous = set(json.loads(RESERVE.read_text()))
        if manifest == LOCAL:
            previous.update(json.loads(NORMALIZED.read_text()))
        for q, row in splits["train"].items():
            if digest(q) in previous:
                groups.add(frozenset(row["Entity_set"]))
                centres.update(solutions(kg, requirements(row)))
        salt = "h11-third-edge-normalized-v1"
    if manifest == LOCAL:
        salt = "h11-third-edge-local-v1"
    source = splits[split]
    other = splits["train" if split == "dev" else "dev"]
    counts = {True: 0, False: 0}
    ids = []
    for q in sorted(source, key=lambda x: digest(salt + "\n" + x)):
        r = source[q]
        spec = requirements(r)
        label = r["Label"][0]
        if (
            not spec
            or counts[label] >= 60
            or digest(q) in used
            or q in other
            or q in splits["test"]
            or frozenset(spec) in groups
        ):
            continue
        peers = solutions(kg, spec)
        if peers & centres:
            continue
        groups.add(frozenset(spec))
        centres.update(peers)
        ids.append(digest(q))
        counts[label] += 1
        if min(counts.values()) == 60:
            break
    if manifest.exists() and json.loads(manifest.read_text()) != ids:
        raise ValueError("Frozen cohort changed")
    manifest.write_text(json.dumps(ids, indent=2) + "\n")
    print("Selected", counts, flush=True)


def prepare(split, manifest, work):
    ids = json.loads(manifest.read_text())
    with (FACTKG / f"factkg_{split}.pickle").open("rb") as stream:
        lookup = {digest(q): q for q in pickle.load(stream)}
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Invalid cohort")
    for d in ("input", "extract"):
        (work / d).mkdir(parents=True, exist_ok=True)
    (work / "input/factkg_dev.pickle").write_bytes(pickle.dumps({lookup[i]: {} for i in ids}))
    (work / "extract/relations.json").write_text("[]")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--split", choices=("dev", "train"), default="dev")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--normalized", action="store_true")
    mode.add_argument("--local", action="store_true")
    args = parser.parse_args()
    manifest, work = (MANIFEST, WORK) if args.split == "dev" else (RESERVE, WORK / "reserve")
    if args.normalized or args.local:
        if args.split != "train":
            parser.error("These follow-ups require the train split")
        manifest, work = (
            (LOCAL, WORK / "local") if args.local else (NORMALIZED, WORK / "normalized")
        )
    if args.freeze:
        freeze(args.split, manifest)
    prepare(args.split, manifest, work)
