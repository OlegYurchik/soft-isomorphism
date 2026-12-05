"""Freeze an object-audited, relation-focused FactKG cohort for the endpoint-type trial."""

import argparse
import json
import pickle
import re
from collections import Counter
from pathlib import Path

from factkg_e1_pilot import digest, read_jsonl
from factkg_h11_contradiction import FACTKG
from factkg_h11_contradiction import MANIFEST as PRIOR_300
from factkg_h11_shared_sample import DESCRIPTION
from factkg_h11_shared_sample import MANIFEST as PRIOR_180

OUT = Path("docs/benchmarks/h11-endpoint-type")
WORK = Path("data/evaluation/h11-endpoint-type")
MANIFEST = Path("configs/splits/factkg-h11-endpoint-type.json")
KG = Path("data/factkg/data/dbpedia_2015_undirected_light.pickle")
FOCUSED = re.compile(
    r"\d|\b(?:born|birth|died|death|located|location|founded|built|opened|"
    r"retired|population|height|length|country|city|town)\b",
    re.I,
)


def joint_centres(entry, kg):
    count = Counter()
    for anchor, paths in entry.get("Evidence", {}).items():
        neighbours = set()
        for relation in {p[0] for p in paths if p}:
            neighbours.update(kg.get(anchor, {}).get(relation, []))
        count.update(neighbours)
    return {v for v, n in count.items() if n >= 2 and v and not v.startswith('"')}


def freeze():
    with KG.open("rb") as stream:
        kg = pickle.load(stream)
    splits = {
        s: pickle.loads((FACTKG / f"factkg_{s}.pickle").read_bytes())
        for s in ("train", "dev", "test")
    }
    prior_180 = set(json.loads(PRIOR_180.read_text()))
    old = prior_180 | set(json.loads(PRIOR_300.read_text()))
    old.update(r["id"] for r in read_jsonl(OUT.parent / "h11-cost-gate/cases.jsonl"))
    for v in json.loads(Path("configs/splits/factkg-e1.json").read_text()).values():
        old.update(v)
    old.update(sorted(digest(q) for q in splits["dev"])[:2000])
    seen_groups = {
        frozenset(r["Entity_set"])
        for d in splits.values()
        for q, r in d.items()
        if digest(q) in old
    }
    seen_centres = set()
    for q, r in splits["dev"].items():
        if digest(q) in prior_180:
            seen_centres.update(joint_centres(r, kg))
    diag = json.loads((OUT.parent / "h11-shared-vertex/structural-diagnosis.json").read_text())
    for r in [*diag["holdout"].values(), diag["development_example"]]:
        facts = [h["fact"] for h in r["best_joint_pair"]]
        if len(facts) == 2:
            seen_centres.update({facts[0][0], facts[0][2]} & {facts[1][0], facts[1][2]})
    records = []
    for q in sorted(splits["dev"], key=lambda q: digest("h11-endpoint-type-v1\n" + q)):
        i = digest(q)
        r = splits["dev"][q]
        group = frozenset(r["Entity_set"])
        if (
            len(q.split()) < 8
            or not DESCRIPTION.search(q)
            or not FOCUSED.search(q)
            or len(group) < 2
            or group in seen_groups
            or i in old
            or q in splits["train"]
            or q in splits["test"]
        ):
            continue
        centres = joint_centres(r, kg)
        if centres & seen_centres:
            continue
        seen_groups.add(group)
        seen_centres.update(centres)
        records.append(dict(id=i, centres=sorted(centres)))
        if len(records) == 180:
            break
    if MANIFEST.exists() and json.loads(MANIFEST.read_text()) != records:
        raise ValueError("Frozen cohort changed")
    MANIFEST.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
    print(
        "Cohort size",
        len(records),
        "with structurally identifiable centres",
        sum(bool(r["centres"]) for r in records),
        flush=True,
    )


def prepare():
    ids = [r["id"] for r in json.loads(MANIFEST.read_text())]
    with (FACTKG / "factkg_dev.pickle").open("rb") as stream:
        texts = {digest(q): q for q in pickle.load(stream)}
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Invalid frozen sample")
    (WORK / "input").mkdir(parents=True, exist_ok=True)
    (WORK / "extract").mkdir(exist_ok=True)
    (WORK / "input/factkg_dev.pickle").write_bytes(pickle.dumps({texts[i]: {} for i in ids}))
    (WORK / "extract/relations.json").write_text("[]")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--freeze", action="store_true")
    if cli.parse_args().freeze:
        freeze()
    prepare()
