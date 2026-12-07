"""Measure the exact empty-context prompt cost on the deployed reader."""

from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from time import sleep

from factkg_e1_pilot import call_model
from hotpotqa_bm25_pilot import api_key
from hotpotqa_graph_pilot import append_jsonl, read_jsonl
from source_budget_pilot import ROOT, SYSTEM, dataset


def run():
    _, questions, splits, _ = dataset()
    path = ROOT / "empty-usage.jsonl"
    seen = {r["qid"] for r in read_jsonl(path)}
    key = api_key(Namespace(kilo_auth_provider="itmo_lab"))

    def get(qid):
        for attempt in range(3):
            try:
                _, usage, _ = call_model(
                    "https://api.duckduck.cloud",
                    SYSTEM,
                    questions[qid]["question"] + "\nSources:\n",
                    1,
                    model="iairlab/qwen3.8-27b",
                    api_key=key,
                    timeout=30,
                )
                return {"qid": qid, "usage": usage}
            except OSError:
                if attempt == 2:
                    raise
                sleep(2**attempt)

    ids = [q for split in ("evaluation", "musique") for q in splits[split] if q not in seen]
    with ThreadPoolExecutor(5) as pool:
        for record in pool.map(get, ids):
            append_jsonl(path, record)


if __name__ == "__main__":
    run()
