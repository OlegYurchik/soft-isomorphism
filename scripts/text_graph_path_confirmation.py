"""Recompute the preregistered 1200-question HotpotQA comparison from archived outputs."""

import json
from itertools import product

import numpy as np
from hotpotqa_compare import exact_binary_pvalue
from text_graph_path_reader import metered_contexts, read_gzip
from text_graph_path_score import score
from text_graph_path_split import CONFIRM_GROUPS, normalized, output_dir, split_path


def check_inputs():
    """Require all paired, metered predictions before opening labels for any group."""
    split = json.loads(split_path(CONFIRM_GROUPS[0]).read_text())
    seen_ids, seen_questions = set(), set()
    for group in CONFIRM_GROUPS:
        root = output_dir(group)
        plan = read_gzip(root / f"{group}-retrieval.json.gz")
        empty = read_gzip(root / f"{group}-empty.json.gz")
        predictions = read_gzip(root / f"{group}-reader.json.gz")
        ids = [r["qid"] for r in plan["rows"]]
        questions = {normalized(r["question"]) for r in plan["rows"]}
        if not (
            ids == split[group]
            and len(set(ids)) == len(questions) == 200
            and set(ids) == set(empty)
            and seen_ids.isdisjoint(ids)
            and seen_questions.isdisjoint(questions)
            and all(set(r["arms"]) == {"text", "path"} for r in plan["rows"])
        ):
            raise ValueError(f"{group} has missing, duplicated or misaligned inputs")
        metered_contexts(group, plan, predictions, empty)
        seen_ids.update(ids)
        seen_questions.update(questions)


def compare(blocks):
    """Each tuple contains a block's paired wins, losses and ties."""
    wins, losses, ties = map(sum, zip(*blocks, strict=True))
    n = wins + losses + ties
    rng = np.random.default_rng(42)
    bootstrap = np.zeros(20000, dtype=int)
    nets = []
    for block_wins, block_losses, block_ties in blocks:
        size = block_wins + block_losses + block_ties
        samples = rng.multinomial(
            size, [block_wins / size, block_losses / size, block_ties / size], size=len(bootstrap)
        )
        bootstrap += samples[:, 0] - samples[:, 1]
        nets.append(block_wins - block_losses)
    observed = abs(sum(nets))
    extreme = sum(
        abs(sum(s * v for s, v in zip(signs, nets, strict=True))) >= observed
        for signs in product((-1, 1), repeat=len(nets))
    )
    return dict(
        wins=wins,
        losses=losses,
        ties=ties,
        difference_pp=100 * (wins - losses) / n,
        stratified_paired_bootstrap_95_pp=np.quantile(bootstrap * 100 / n, (0.025, 0.975)).tolist(),
        exact_p=exact_binary_pvalue(wins, losses),
        group_sign_flip_p=extreme / (2 ** len(nets)),
    )


def evaluate():
    check_inputs()
    by_group = {g: score(g) for g in CONFIRM_GROUPS}
    metrics = {}
    for metric in ("joint", "answer_em", "citations_em", "support_complete", "candidate_complete"):
        counts = [s["pairs"]["path_vs_text"][metric] for s in by_group.values()]
        metrics[metric] = compare([(x["wins"], x["losses"], x["ties"]) for x in counts])
    passed = {m: v["difference_pp"] > 0 and v["exact_p"] < 0.05 for m, v in metrics.items()}
    totals = {}
    for arm in ("text", "path"):
        arms = [s["totals"][arm] for s in by_group.values()]
        totals[arm] = {
            k: (max if k == "max_source_tokens" else sum)(a[k] for a in arms) for k in arms[0]
        }
    first = by_group[CONFIRM_GROUPS[0]]
    costs = {
        k: sum(s["costs"][k] for s in by_group.values())
        for k in first["costs"]
        if k != "format_errors_by_arm"
    }
    costs["format_errors_by_arm"] = {
        arm: sum(s["costs"]["format_errors_by_arm"].get(arm, 0) for s in by_group.values())
        for arm in totals
    }
    result = dict(
        n=sum(s["n"] for s in by_group.values()),
        groups=list(CONFIRM_GROUPS),
        totals=totals,
        metrics=metrics,
        joint_confirmed=passed["joint"],
        answer_test_reached=passed["joint"],
        answer_confirmed=passed["joint"] and passed["answer_em"],
        changed_context=sum(
            s["pairs"]["path_vs_text"]["changed_context"] for s in by_group.values()
        ),
        costs=costs,
    )
    (output_dir(CONFIRM_GROUPS[0]) / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    evaluate()
