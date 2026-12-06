"""Diagnostic comparison with published human labels on eligible singleton OPIEC edges."""

import json
import pickle
import sqlite3

from factkg_e1_pilot import direct_id_variants, link_candidates
from factkg_h11_type_sample import KG
from opiec_singleton_inputs import OUT
from opiec_singleton_match import ARMS, GraphIndex, make_inputs, score
from opiec_singleton_names import INDEX
from opiec_singleton_run import prediction
from opiec_witness_experiment import load_articles, published


def main():
    articles, targets = load_articles()
    human = published()
    with KG.open("rb") as f:
        graph = pickle.load(f)
    inputs = {}
    with sqlite3.connect(INDEX, uri=True) as db:
        for uid, source in targets.items():
            if not source:
                continue
            aid = int(uid.split("_")[1])
            article = articles[aid]
            h, r, t, sh, st = source
            if sum(role == r for _, role, _ in article) != 1:
                continue
            choices = []
            for s in (sh, st):
                ids = direct_id_variants(s, graph) + link_candidates(db, s, entities_only=True)
                choices.append(
                    list(dict.fromkeys(i for i in ids if not i.startswith('"') and i in graph))[:5]
                )
            inputs[uid] = make_inputs(article, (h, r, t), (sh, st), choices)
    index = GraphIndex(graph, inputs.values())
    rows = []
    for uid, q in sorted(inputs.items()):
        judgments = human[uid]
        expected = {frozenset((h, t)) for h, _, t in judgments}
        assert len(expected) == 1
        row = dict(id=uid, article=int(uid.split("_")[1]), results={}, semantic={})
        for arm in ARMS:
            out = prediction(score(q, index, arm)[0])
            row["results"][arm] = out
            if not out:
                row["semantic"][arm] = "abstain"
            else:
                fact = tuple(out[0])
                if frozenset((fact[0], fact[2])) not in expected:
                    v = "wrong_endpoints"
                elif fact not in judgments:
                    v = "unjudged"
                else:
                    v = "equivalent" if judgments[fact] == 1 else "not_equivalent"
                row["semantic"][arm] = v
        rows.append(row)
    (OUT / "external.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    print("External singleton targets:", len(rows), flush=True)


if __name__ == "__main__":
    main()
