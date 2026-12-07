"""Measure available gold evidence and complete matches before applying the token cap."""

import json
from collections import Counter

from source_budget_pilot import OUT, TOKENIZER, citation_keys, dataset, source_documents
from source_budget_search import Graph, norm, search
from tokenizers import Tokenizer


def diagnose():
    ps, questions, splits, gold = dataset()
    g = Graph(ps.values(), Tokenizer.from_file(str(TOKENIZER)))
    g.encoder.encode_many(
        {norm(e["relation"]) for q in questions.values() if q["valid"] for e in q["graph"]["edges"]}
    )
    digest_by_id = source_documents(g, ps)
    data = {}
    for split in ("evaluation", "musique"):
        observed = citation_keys(range(len(g.keys)), split, g.keys, digest_by_id)
        count = Counter()
        examples = []
        for qid in splits[split]:
            q = questions[qid]
            target = gold[qid][1]
            covered = target <= observed
            count["questions"] += 1
            count["all_gold_in_source_index"] += int(covered)
            if not q["valid"]:
                count["invalid_query"] += 1
                continue
            plan = g.plan(q["graph"])
            if not plan:
                count["no_search_plan"] += 1
                continue
            count["planned"] += 1
            if any(len(step[3]) > 1 for step in plan[2]):
                count["planned_with_allowed_two_hop_rule"] += 1
            row = search(g, plan, float("inf"), "post", 64)
            if row["full"]:
                count["full_without_token_cap"] += 1
                count["full_over_256"] += int(row["cost"] > 256)
                count["full_over_128"] += int(row["cost"] > 128)
                if covered and len(examples) < 5:
                    examples.append(
                        dict(
                            qid=qid,
                            question=q["question"],
                            source_tokens=row["cost"],
                            all_gold_shown=target
                            <= citation_keys(row["sources"], split, g.keys, digest_by_id),
                        )
                    )
            elif covered:
                count["gold_in_index_plan_but_no_complete_match"] += 1
        data[split] = dict(counts=count, examples=examples)
    (OUT / "diagnostics.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print({k: v["counts"] for k, v in data.items()}, flush=True)


if __name__ == "__main__":
    diagnose()
