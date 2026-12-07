"""Freeze fresh FactKG dev inputs and collect the shared author's query patterns."""

import argparse
import ast
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from factkg_h11_two_conditions import load_split
from factkg_simgrag_certificate import author_module, canonical, chat, digest, read_jsonl

OUT = Path("docs/benchmarks/factkg-role-holdout")
FROZEN = OUT / "manifest.jsonl"


def sampled_rows():
    splits = {s: load_split(s) for s in ("train", "dev", "test")}
    blocked = set()
    for path in [
        *Path("configs/splits").glob("factkg-*.json"),
        *OUT.parent.joinpath("simgrag-pareto").glob("*-ids.json"),
    ]:
        blocked.update(re.findall(r"\b[0-9a-f]{64}\b", path.read_text()))
    for path in OUT.parent.glob("h11-*/*cases.jsonl"):
        blocked.update(r["id"] for r in read_jsonl(path) if "id" in r)
    for s in ("dev", "test"):
        blocked.update(sorted(map(digest, splits[s]))[:2500])
    groups = {
        tuple(sorted(set(r["Entity_set"])))
        for rows in splits.values()
        for q, r in rows.items()
        if digest(q) in blocked
    }
    excluded = {canonical(q) for s in ("train", "test") for q in splits[s]}
    for kind in ("rewrite", "answer"):
        mod = author_module(kind, f"prompts/{kind}_FactKG.py")
        excluded.update(canonical(e["query"]) for e in mod.examples)
    counts, records = Counter(), []
    for q, r in sorted(splits["dev"].items(), key=lambda x: digest("role-expansion-v1/" + x[0])):
        group = tuple(sorted(set(r["Entity_set"])))
        label = bool(r["Label"][0])
        if (
            counts[label] >= 48
            or len(group) < 3
            or not ({"multi claim", "multi hop"} & set(r["types"]))
            or digest(q) in blocked
            or group in groups
            or canonical(q) in excluded
        ):
            continue
        records.append(dict(id=digest(q), claim=q))
        counts[label] += 1
        groups.add(group)
        excluded.add(canonical(q))
        if min(counts[True], counts[False]) == 48:
            break
    return records


def freeze():
    rows = sampled_rows()
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if FROZEN.exists() and FROZEN.read_text() != data:
        raise ValueError("Frozen cohort changed")
    FROZEN.write_text(data)
    print("Frozen:", len(rows))


def rewrite():
    prompt = author_module("rewrite", "prompts/rewrite_FactKG.py")
    path = OUT / "patterns.jsonl"
    prior = {r["id"] for r in read_jsonl(path)} if path.exists() else set()

    def one(case):
        message = prompt.get(case["claim"], shot=12)
        response, usage = chat(message)
        try:
            graph = ast.literal_eval(response[response.index("{") : response.rindex("}") + 1])[
                "graph"
            ]
            if not isinstance(graph, list) or not all(
                isinstance(e, (list, tuple))
                and len(e) == 3
                and all(isinstance(x, str) and x.strip() for x in e)
                for e in graph
            ):
                raise ValueError("Invalid graph")
        except (ValueError, SyntaxError, KeyError, TypeError):
            graph = []
        return dict(
            id=case["id"], prompt_hash=digest(message), graph=graph, output=response, usage=usage
        )

    with path.open("a") as out, ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(one, c) for c in read_jsonl(FROZEN) if c["id"] not in prior]
        for i, job in enumerate(as_completed(futures)):
            data = job.result()
            out.write(json.dumps(data, ensure_ascii=False) + "\n")
            out.flush()
            if (i + 1) % 12 == 0:
                print("Patterns:", len(prior) + i + 1, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("freeze", "rewrite"))
    {"freeze": freeze, "rewrite": rewrite}[cli.parse_args().step]()
