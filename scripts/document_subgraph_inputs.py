"""Assemble document graphs from OPIEC surface mentions; withhold both target names from search."""

import gzip
import json
import re
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from opiec_missing_inputs import digest
from opiec_witness_experiment import published
from opiec_witness_extract import RAW, scan_selected_batch

OUT = Path("docs/benchmarks/document-subgraph")
SPLITS = {"A": (173, 181), "B": (193, 211)}


def normalize(surface):
    text = unicodedata.normalize("NFKC", surface).casefold()
    return " ".join(re.findall(r"\w+", text))


def masked_role(role, hidden):
    # A linked name can also occur inside a long OpenIE relation phrase.
    words = " " + normalize(role) + " "
    for surface in sorted(hidden, key=len, reverse=True):
        words = re.sub(r"(?<!\S)" + re.escape(surface) + r"(?!\S)", "entity", words)
    return words.strip()


def components(adj):
    remaining = set(adj)
    while remaining:
        component = set()
        todo = [min(remaining)]
        while todo:
            x = todo.pop()
            if x in component:
                continue
            component.add(x)
            todo.extend(adj[x] - component)
        remaining -= component
        yield component


def assemble(article, rows):
    mentions = defaultdict(set)
    evidence = {}
    neighbors = defaultdict(set)
    for uid, values, sentence in rows:
        h, r, t, left, right = values
        a, b = normalize(left), normalize(right)
        if not a or not b or a == b:
            continue
        mentions[a].add(h)
        mentions[b].add(t)
        edge = (a, r, b)
        evidence[edge] = min(evidence.get(edge, (uid, sentence)), (uid, sentence))
        neighbors[a].add(b)
        neighbors[b].add(a)
    alternatives = []
    for nodes in components(neighbors):
        if not 4 <= len(nodes) <= 7:
            continue
        edges = sorted(e for e in evidence if e[0] in nodes)
        if not 3 <= len(edges) <= 10:
            continue
        for a in sorted(nodes):
            for b in sorted(neighbors[a]):
                if a >= b:
                    continue
                left = neighbors[a] - {b}
                right = neighbors[b] - {a}
                if not left or not right or len(left | right) < 2:
                    continue
                rank = (
                    -min(len(left), len(right)),
                    -len(left) - len(right),
                    -len(nodes),
                    digest(json.dumps([article, a, b])),
                )
                alternatives.append((rank, (a, b), nodes, edges))
    if not alternatives:
        return None, "no_shape"
    _, hidden, nodes, edges = min(alternatives, key=lambda x: x[0])
    if any(len(mentions[n]) != 1 for n in nodes):
        return None, "ambiguous_surface"
    order = [*hidden, *sorted(nodes - set(hidden))]
    ids = [next(iter(mentions[n])) for n in order]
    if len(set(ids)) != len(ids):
        return None, "split_entity"
    graph = [[order.index(a), masked_role(r, hidden), order.index(b)] for a, r, b in edges]
    return dict(
        article=article,
        edges=graph,
        anchors=ids[2:],
        gold=ids[:2],
        surfaces=order,
        source=[dict(id=evidence[e][0], sentence=evidence[e][1]) for e in edges],
    ), "eligible"


def write_archive(path, rows):
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as f:
        for row in rows:
            f.write((json.dumps(row, ensure_ascii=False) + "\n").encode())


def read_articles(buckets):
    human = {int(uid.split("_")[1]) for uid in published()}
    with ZipFile(RAW / "linked.zip") as archive:
        files = sorted(n for n in archive.namelist() if n.endswith(".avro"))
    grouped = defaultdict(list)
    counts = Counter()
    with ProcessPoolExecutor(5) as pool:
        jobs = ((files[i : i + 48], set(), buckets, True) for i in range(0, len(files), 48))
        for read, rows in pool.map(scan_selected_batch, jobs):
            counts.update(read)
            for aid, uid, edge, *text in rows:
                if aid not in human and edge:
                    grouped[aid].append((uid, edge, text[0]))
    return grouped, counts


def main():
    grouped, counts = read_articles(set().union(*SPLITS.values()))
    seen = set()
    all_rows = []
    for split, bucket in SPLITS.items():
        cohort = []
        for aid in sorted((a for a in grouped if a % 251 in bucket), key=lambda n: digest(str(n))):
            row, status = assemble(aid, grouped[aid])
            counts[split + "_" + status] += 1
            if row:
                pair = tuple(sorted(row["gold"]))
                if pair in seen:
                    counts[split + "_repeated_pair"] += 1
                else:
                    seen.add(pair)
                    cohort.append(dict(split=split, **row))
        selected = cohort[:250]
        counts[split + "_selected"] = len(selected)
        all_rows.extend(selected)
    write_archive(OUT / "documents.jsonl.gz", all_rows)
    (OUT / "cohorts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(dict(counts))


if __name__ == "__main__":
    main()
