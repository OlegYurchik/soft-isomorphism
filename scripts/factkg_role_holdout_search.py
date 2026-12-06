"""Run author SimGRAG and paired choices of an expansion edge on identical local graphs."""

import argparse
import itertools
import json
import random
import sys
import time
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

from factkg_e1_pilot import digest, read_jsonl
from factkg_e4_experiment import OnnxRelationEncoder, relation_text
from factkg_role_holdout_inputs import FROZEN, OUT
from factkg_simgrag_certificate import AUTHOR, author_module

ARMS = ("simgrag", "weak", "role", "random", "uniform")


class CountedNeighbors(list):
    def __init__(self, names, count):
        super().__init__(sorted(names))
        self.count = count

    def __iter__(self):
        for node in super().__iter__():
            self.count[0] += 1
            yield node


def author_search(pattern, facts, enc):
    """Trace the author's own DFS order so query roles refer to the matched edge."""
    import networkx as nx
    from factkg_simgrag_paired import ExactL2

    start = time.perf_counter()
    reads = [0]
    matches, errors = [], []
    if pattern and facts:
        neighbors = defaultdict(lambda: defaultdict(set))
        for h, p, t in facts:
            neighbors[h][p].add(t)
            neighbors[t][p].add(h)
        adj = {
            h: {p: CountedNeighbors(ts, reads) for p, ts in sorted(props.items())}
            for h, props in neighbors.items()
        }
        stores = {
            "FactKG_node": ExactL2(adj, enc),
            "FactKG_relation": ExactL2({p for _, p, _ in facts}, enc),
        }
        deps = {
            "src.utils": author_module("simgrag_utils", "src/utils.py"),
            "src.embedding_model": SimpleNamespace(EmbeddingModel=lambda _: enc),
            "src.vecdb": SimpleNamespace(VectorStore=stores.__getitem__),
        }
        cfg = json.loads((AUTHOR / "configs/FactKG.json").read_text())
        cfg["retriever"]["timeout"] = 30
        with patch.dict(sys.modules, deps):
            impl = author_module("simgrag_retriever", "src/retriever.py")
            retriever = impl.Retriever(cfg, adj)
            original = retriever._dfs_all_edges
            sequence = []

            def trace(query, root, visited):
                initial = not visited
                edges = original(query, root, visited)
                if initial:
                    sequence[:] = [(a, query[a][b]["relation"], b) for a, b in edges]
                return edges

            retriever._dfs_all_edges = trace
            qgraph = nx.Graph()
            for a, _, b in pattern:
                qgraph.add_edge(a, b)
            for component in nx.connected_components(qgraph):
                sub = [e for e in pattern if e[0] in component and e[2] in component]
                try:
                    output = retriever.retrieve(sub, mode="greedy")["results"]
                except Exception as exc:
                    if str(exc) not in (
                        "retrieval run time out",
                        "No similar nodes found for the root, too many unknown nodes",
                    ):
                        raise
                    errors.append(str(exc))
                    matches = []
                    break
                for score, triples, _ in output:
                    if len(sequence) != len(triples):
                        raise ValueError("Incomplete DFS trace")
                    matches.append(dict(score=float(score), query=list(sequence), facts=triples))
    return dict(matches=matches, errors=errors, reads=reads[0], seconds=time.perf_counter() - start)


def original_and_branches(matches, physical):
    base = []
    candidates = []
    for rank, m in enumerate(matches):
        stars = defaultdict(list)
        for q, (h, p, t) in zip(m["query"], m["facts"], strict=True):
            directed = list(dict.fromkeys(x for x in ((h, p, t), (t, p, h)) if x in physical))
            if not directed:
                raise ValueError("No source triple")
            for edge in directed:
                if edge not in base and len(base) < 4:
                    base.append(edge)
            if h != t and directed[0] in base:
                for centre, leaf, cquery, lquery in ((h, t, q[0], q[2]), (t, h, q[2], q[0])):
                    stars[centre, cquery].append((leaf, lquery, q[1], directed[0]))
        for (c, cq), edges in stars.items():
            kept = []
            for e in edges:
                if all(e[0] != k[0] and e[1] != k[1] for k in kept):
                    kept.append(e)
            if len(kept) >= 2:
                candidates.append((-min(len(kept), 3), rank, c, cq, sorted(kept)[:3]))
    return (base, min(candidates) if candidates else None)


def probes(star, encoder, uid):
    if star is None:
        return [], {}
    _, _, centre, _, spokes = star
    # In the new series the author's extracted edge label supplies the role description.
    roles = [relation_text(r) for _, _, r, _ in spokes]
    props = [relation_text(e[1]) for _, _, _, e in spokes]
    encoder.encode_many(set(roles + props))
    sim = [[encoder.similarity(r, p) for p in props] for r in roles]
    swaps = []
    for i, j in itertools.combinations(range(len(spokes)), 2):
        if (
            (spokes[i][3][0] == centre) != (spokes[j][3][0] == centre)
            or roles[i] == roles[j]
            or props[i] == props[j]
        ):
            continue
        di = sim[i][i] - sim[i][j]
        dj = sim[j][j] - sim[j][i]
        chosen = min((di, spokes[i][0], i), (dj, spokes[j][0], j))[2]
        swaps.append((di + dj, i, j, chosen))
    choices = {
        "weak": [min(range(len(spokes)), key=lambda i: (sim[i][i], spokes[i][0]))],
        "role": [min(swaps)[3]] if swaps else [],
        "random": [random.Random(digest("role-holdout-random/" + uid)).randrange(len(spokes))],
        "uniform": list(range(len(spokes))),
    }
    return spokes, choices


def path_options(centre, leaf, reserved, budget, adj):
    left = adj[centre][: (budget + 1) // 2]
    right = adj[leaf][: budget // 2]

    def by_middle(edges, end):
        result = defaultdict(list)
        for t in edges:
            mid = t[2] if t[0] == end else t[0]
            if mid not in reserved and not mid.startswith('"'):
                result[mid].append(t)
        return result

    a, b = by_middle(left, centre), by_middle(right, leaf)
    options = []
    for mid in sorted(a.keys() & b.keys()):
        for x, y in itertools.product(a[mid], b[mid]):
            # Label the path in traversal order, retaining the physical orientation.
            parts = (
                ("inverse " if x[0] != centre else "") + relation_text(x[1]),
                relation_text(mid),
                ("inverse " if y[0] != mid else "") + relation_text(y[1]),
            )
            options.append((" ".join(parts), x, y))
    return options, len(left) + len(right)


def substitute(base, roles, old, x, y):
    # Preserve the selected original match first, then other baseline facts to cap.
    core = [r[3] for r in roles if r[3] != old]
    return list(dict.fromkeys([*core, x, y, *[t for t in base if t != old]]))[:4]


def alternate(base, star, roles, selected, adj, encoder):
    if not selected:
        return base, 0, None, 0
    centre = star[2]
    reserved = {r[0] for r in roles} | {centre}
    best = None
    count, paths = 0, 0
    for pos, i in enumerate(selected):
        leaf, _, rel, old = roles[i]
        # At most 64 total logical reads, including rejected edges. Use the same
        # prebuilt adjacency order in every arm.
        budget = 64 // len(selected) + (pos < 64 % len(selected))
        options, reads = path_options(centre, leaf, reserved, budget, adj)
        count += reads
        paths += len(options)
        encoder.encode_many({rel, old[1], *(r for r, _, _ in options)})
        origin = encoder.similarity(rel, old[1])
        for desc, x, y in options:
            gain = encoder.similarity(rel, desc) - origin
            key = (-gain, i, x, y)
            if gain > 0 and (best is None or key < best[0]):
                best = (key, old)
    if not best:
        return base, count, None, paths
    (delta, i, x, y), old = best
    result = substitute(base, roles, old, x, y)
    return result, count, dict(leaf=roles[i][0], old=old, path=[x, y], gain=-delta), paths


def run(stage):
    raw = read_jsonl(FROZEN)
    patterns = {r["id"]: r["graph"] for r in read_jsonl(OUT / "patterns.jsonl")}
    pools = {r["id"]: r["facts"] for r in read_jsonl(OUT / "pools.jsonl")}
    if len(pools) != len(raw):
        raise ValueError("Incomplete shared graphs")
    path = OUT / ("simgrag.jsonl" if stage == "base" else "runs.jsonl")
    done = {r["id"] for r in read_jsonl(path)} if path.exists() else set()
    authors = {} if stage == "base" else {r["id"]: r for r in read_jsonl(OUT / "simgrag.jsonl")}
    if stage == "base":
        from factkg_simgrag_paired import Nomic

        model = Nomic()
    else:
        model = OnnxRelationEncoder()
    with path.open("a") as out:
        for i, case in enumerate(raw):
            uid = case["id"]
            if uid in done:
                continue
            facts = [tuple(t) for t in pools[uid]]
            if stage == "base":
                result = author_search(patterns[uid], facts, model)
            else:
                adj = defaultdict(list)
                for t in facts:
                    for n in dict.fromkeys((t[0], t[2])):
                        adj[n].append(t)
                common = time.perf_counter()
                base, star = original_and_branches(authors[uid]["matches"], set(facts))
                roles, choices = probes(star, model, uid)
                prep = time.perf_counter() - common
                arms = {}
                for arm in ARMS:
                    tic = time.perf_counter()
                    selected = choices.get(arm, [])
                    ev, reads, change, paths = alternate(base, star, roles, selected, adj, model)
                    arms[arm] = dict(
                        facts=ev,
                        reads=reads,
                        leaves=[roles[j][0] for j in selected],
                        tested_paths=paths,
                        change=change,
                        seconds=time.perf_counter() - tic,
                    )
                result = dict(arms=arms, star=star, choice_prep_seconds=prep)
            out.write(json.dumps(dict(id=uid, **result), ensure_ascii=False) + "\n")
            out.flush()
            if (i + 1) % 8 == 0:
                print(stage, i + 1, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("base", "arms"))
    run(cli.parse_args().step)
