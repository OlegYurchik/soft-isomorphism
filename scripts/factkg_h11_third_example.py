"""Replay the Moscow development example and, if requested, run the common reader."""

import argparse
import json
import pickle
from types import SimpleNamespace

from factkg_e1_pilot import read_jsonl
from factkg_e4_experiment import OnnxRelationEncoder
from factkg_h11_cost_gate import MODEL
from factkg_h11_third_edge import query_search, star_graph
from factkg_h11_third_sample import KG, OUT, WORK
from factkg_h11_type_sample import WORK as PRIOR_WORK
from factkg_h11_unknown_fallback import read_arm


def run(reader):
    case = json.loads((OUT.parent / "h11-endpoint-type/football-case.json").read_text())
    row = next(
        r for r in read_jsonl(PRIOR_WORK / "pools/candidate-pools.jsonl") if r["id"] == case["id"]
    )
    with KG.open("rb") as stream:
        kg = pickle.load(stream)
    stars = list(star_graph(row["graph"], row["text"], row["candidate_ids"], kg))
    arms = query_search(kg, OnnxRelationEncoder(), stars)
    output = dict(id=row["id"], text=row["text"], arms=arms)
    if reader:
        settings = SimpleNamespace(
            out_dir=WORK / "football-reader",
            model=MODEL,
            kilo_auth_provider="itmo_lab",
            server_url="https://api.duckduck.cloud",
            reader_max_tokens=256,
        )
        settings.out_dir.mkdir(exist_ok=True)
        cache = {}
        answers = {}
        for arm, facts in arms.items():
            triples = [
                dict(zip(("source", "relation", "target"), fact, strict=True)) for fact in facts
            ]
            proposal = dict(id=row["id"], text=row["text"], arms={arm: dict(evidence=triples)})
            pred = read_arm(settings, [proposal], {row["id"]: True}, arm, {row["id"]}, cache)[
                row["id"]
            ]
            answers[arm] = dict(
                verdict=pred["verdict"], tokens=pred["usage"].get("total_tokens", 0)
            )
        output["reader"] = answers
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reader", action="store_true")
    run(cli.parse_args().reader)
