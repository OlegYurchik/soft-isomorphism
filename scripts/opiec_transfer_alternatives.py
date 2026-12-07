"""List every available same-pair fact for each newly proposed ontology witness."""

import gzip
import json
import pickle

from factkg_h11_type_sample import KG
from opiec_transfer_inputs import OUT
from opiec_transfer_run import between_pairs


def main():
    with gzip.open(OUT / "predictions.jsonl.gz", "rt") as source:
        rows = [
            r
            for r in map(json.loads, source)
            if r["runs"]["names"]["directed"] and not r["runs"]["names"]["direct"]
        ]
    with KG.open("rb") as source:
        graph = pickle.load(source)
    index, _ = between_pairs(graph, {tuple(r["bound"]) for r in rows})
    result = []
    for r in rows:
        result.append(
            {
                "id": r["id"],
                "goal": r["goal"],
                "bound": r["bound"],
                "selected": r["runs"]["names"]["directed"]["fact"],
                "available": [fact for _, fact in index[tuple(r["bound"])]],
            }
        )
    (OUT / "alternative-facts.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
