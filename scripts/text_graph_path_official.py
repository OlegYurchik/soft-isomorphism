"""Export both confirmation arms for the original HotpotQA evaluation program."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from source_budget_inputs import PARQUET
from text_graph_path_reader import cache_key, metered_contexts, read_gzip
from text_graph_path_split import CONFIRM_GROUPS, output_dir, split_path


def export(directory):
    split = json.loads(split_path(CONFIRM_GROUPS[0]).read_text())
    ids = {qid for group in split.values() for qid in group}
    assert len(ids) == 1200
    data = pq.read_table(PARQUET, columns=["id", "answer", "supporting_facts"]).to_pylist()
    gold = []
    for row in data:
        if row["id"] in ids:
            facts = row["supporting_facts"]
            gold.append(
                dict(
                    _id=row["id"],
                    answer=row["answer"],
                    supporting_facts=list(zip(facts["title"], facts["sent_id"], strict=True)),
                )
            )
    assert {r["_id"] for r in gold} == ids
    results = {arm: {"answer": {}, "sp": {}} for arm in ("text", "path")}
    for group in CONFIRM_GROUPS:
        root = output_dir(group)
        plan = read_gzip(root / f"{group}-retrieval.json.gz")
        predictions = read_gzip(root / f"{group}-reader.json.gz")
        empty = read_gzip(root / f"{group}-empty.json.gz")
        metered_contexts(group, plan, predictions, empty)
        for row in plan["rows"]:
            for name, arm in row["arms"].items():
                shown = arm["selected"]
                blocks = [plan["sources"][str(i)] for i in shown]
                pred = predictions[cache_key(row["question"], blocks)]
                results[name]["answer"][row["qid"]] = pred["answer"]
                # Any citation outside the shown context counts as a false source.
                results[name]["sp"][row["qid"]] = [
                    plan["source_keys"][str(i)][:2] if type(i) is int and i in shown else ["", -1]
                    for i in pred["citations"]
                ]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "gold.json").write_text(json.dumps(gold))
    for name, pred in results.items():
        assert pred["answer"].keys() == pred["sp"].keys() == ids
        (directory / f"{name}.json").write_text(json.dumps(pred))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    export(cli.parse_args().directory)
