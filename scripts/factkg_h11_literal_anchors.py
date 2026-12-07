"""Restrict a graph node to its unambiguous literal KG candidate in an H11 fallback."""

import argparse
import re
from collections import Counter
from pathlib import Path

from factkg_e1_pilot import norm, read_jsonl, write_jsonl
from factkg_e4_experiment import OnnxRelationEncoder
from factkg_h10_endpoint_paths import match_row


def literal_anchors(pool):
    claim = norm(pool["text"])
    anchors = {}
    for n in pool["graph"]["nodes"]:
        label = norm(n["label"]).strip('"')
        if len(label) < 2 or not re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", claim):
            continue
        matches = {v for v in pool["candidate_ids"].get(n["id"], []) if norm(v).strip('"') == label}
        if len(matches) == 1:
            anchors[n["id"]] = matches.pop()
    counts = Counter(anchors.values())
    return {i: v for i, v in anchors.items() if counts[v] == 1}


def run(args):
    unknown = {r["id"] for r in read_jsonl(args.b1) if r["verdict"] == "UNKNOWN"}
    original = {r["id"]: r for r in read_jsonl(args.original)}
    encoder = None
    rows = []
    for pool in read_jsonl(args.pools):
        i = pool["id"]
        if i not in unknown:
            continue
        anchors = literal_anchors(pool)
        orig = original[i]
        baseline = orig["match"] if "match" in orig else orig["arms"]["H10"]
        conflict = any(baseline["mapping"].get(k) != v for k, v in anchors.items())
        match = baseline
        if conflict:
            if encoder is None:
                encoder = OnnxRelationEncoder()
            match = match_row(pool, encoder, fixed_images=anchors)["match"]
        rows.append(
            dict(
                id=i,
                text=pool["text"],
                variant="pinned",
                match=match,
                anchors=anchors,
                conflict=conflict,
            )
        )
    if {r["id"] for r in rows} != unknown or len(rows) != len(unknown):
        raise ValueError("Missing or repeated fallback claim")
    write_jsonl(args.out / "pinned.jsonl", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ["pools", "original", "b1", "out"]:
        cli.add_argument(f"--{key}", type=Path, required=True)
    run(cli.parse_args())
