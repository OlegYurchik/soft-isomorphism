"""Reproduce the unused, annotated FactKG sample for the shared-vertex experiment."""

import argparse
import json
import pickle
import re
from pathlib import Path

from factkg_e1_pilot import digest, read_jsonl
from factkg_h11_contradiction import FACTKG
from factkg_h11_contradiction import MANIFEST as PRIOR_300

WORK = Path("data/evaluation/h11-shared-vertex")
OUT = Path("docs/benchmarks/h11-shared-vertex")
MANIFEST = Path("configs/splits/factkg-h11-shared-vertex-180.json")
KINDS = (
    "person|astronaut|ship|aircraft|airplane|book|novel|film|movie|song|album|building|"
    "office holder|politician|athlete|player|footballer|artist|musician|university|airport|"
    "station|city|town|village|company|band|writer|school|stadium|river|poet|scientist|"
    "singer|director|author|leader"
)
DESCRIPTION = re.compile(
    rf"\b(?:an?|the|this|that)\s+(?:[a-z]+\s+)?(?:{KINDS})\b|^(?:he|she|they|it)\b", re.I
)


def select():
    raw = {}
    for split in ("train", "dev", "test"):
        with (FACTKG / f"factkg_{split}.pickle").open("rb") as stream:
            raw[split] = pickle.load(stream)
    used = set(json.loads(PRIOR_300.read_text()))
    used.update(r["id"] for r in read_jsonl(OUT.parent / "h11-cost-gate/cases.jsonl"))
    for ids in json.loads(Path("configs/splits/factkg-e1.json").read_text()).values():
        used.update(ids)
    used.update(sorted(digest(q) for q in raw["dev"])[:2000])
    seen_groups = {
        frozenset(a["Entity_set"])
        for split in raw.values()
        for q, a in split.items()
        if digest(q) in used
    }
    texts = []
    for q in sorted(raw["dev"], key=lambda q: digest("h11-shared-vertex-v1\n" + q)):
        group = frozenset(raw["dev"][q]["Entity_set"])
        if (
            len(q.split()) < 8
            or not DESCRIPTION.search(q)
            or not group
            or group in seen_groups
            or digest(q) in used
            or q in raw["train"]
            or q in raw["test"]
        ):
            continue
        seen_groups.add(group)
        texts.append(q)
        if len(texts) == 180:
            break
    if len(texts) != 180:
        raise ValueError("Insufficient independent descriptions")
    return texts


def prepare(freeze):
    texts = select()
    ids = list(map(digest, texts))
    if freeze and not MANIFEST.exists():
        MANIFEST.write_text(json.dumps(ids, indent=2) + "\n")
    if json.loads(MANIFEST.read_text()) != ids:
        raise ValueError("Frozen cohort cannot be reproduced")
    (WORK / "input").mkdir(parents=True, exist_ok=True)
    (WORK / "extract").mkdir(exist_ok=True)
    (WORK / "input/factkg_dev.pickle").write_bytes(pickle.dumps({q: {} for q in texts}))
    (WORK / "extract/relations.json").write_text("[]")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--freeze", action="store_true")
    prepare(cli.parse_args().freeze)
