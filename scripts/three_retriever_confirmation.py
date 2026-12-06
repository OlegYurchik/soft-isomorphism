"""Run and score the three fixed graph components on the same confirmation corpus."""

import argparse
import json

from four_retrievers import Corpus, archive, transfer, write_arm
from four_retrievers import load as shared_load
from four_retrievers_read import calibrate, read_group
from four_retrievers_score import holm, score
from hotpotqa_bridge_matching import Reranker
from source_budget_inputs import PARQUET, restore
from three_retriever_inputs import METHODS, OUT, corpus_inputs, load, materials, save, split

from soft_isomorphism.hotpotqa import load_hotpot_split


def metadata():
    ids, rows, local, _, padding = materials()
    old, _ = restore()
    texts = {k: (old[k]["title"], old[k]["sentences"]) for k in padding}
    texts.update(local)
    sources = sorted({(t, i, s.strip()) for t, ss in texts.values() for i, s in enumerate(ss)})
    numbers = {s: i for i, s in enumerate(sources)}
    archive("confirmation/sources", sources)
    manifest = {
        k: [numbers[t, j, s.strip()] for j, s in enumerate(ss)]
        for k, (t, ss) in sorted(texts.items())
    }
    save("documents", manifest)
    save("questions", {i: rows[i]["question"] for i in ids})
    _, gold = load_hotpot_split(
        PARQUET, OUT / "split.json", "confirmation", require_available_support=False
    )
    save("references", {i: ([g.answer], sorted(g.supporting_facts)) for i, g in gold.items()})
    coords = {s[:2] for s in sources}
    complete = 0
    exact = 0
    precise = {}
    for i, g in gold.items():
        c = rows[i]["context"]
        raw = dict(zip(c["title"], c["sentences"], strict=True))
        ref = [
            (t, j, raw[t][j].strip())
            for t, j in sorted(g.supporting_facts)
            if t in raw and j < len(raw[t])
        ]
        precise[i] = ref
        complete += g.supporting_facts <= coords
        exact += len(ref) == len(g.supporting_facts) and all(t in numbers for t in ref)
    save("reference-text", precise)
    report = dict(
        questions=len(ids),
        paragraphs=len(texts),
        from_questions=len(local),
        padding=len(padding),
        sentences=len(sources),
        distinct_positions=len(coords),
        possible_joint_by_position=complete,
        possible_joint_by_text=exact,
    )
    (OUT / "corpus.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


def gold_budget():
    from source_budget_pilot import TOKENIZER
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    sources = load("sources")
    identifiers = {tuple(source): i for i, source in enumerate(sources)}
    gold = load("references")
    lengths = {}
    for qid, references in load("reference-text").items():
        if len(references) != len(gold[qid][1]) or any(
            tuple(ref) not in identifiers for ref in references
        ):
            continue
        ids = sorted(identifiers[tuple(ref)] for ref in references)
        context = "".join(f"{i} | {sources[i][0]} | {sources[i][2]}\n" for i in ids)
        lengths[qid] = len(tokenizer.encode(context, add_special_tokens=False).ids)
    save("gold-local-token-counts", lengths)


def prime_embeddings():
    from four_retrievers_graphs import Encoder

    docs = load("documents")
    keys = shared_load("confirmation/sources")
    texts = []
    for k in sorted(docs):
        ids = docs[k]
        texts.append(keys[ids[0]][0] + "\n" + " ".join(keys[i][2] for i in ids))
    enc = Encoder()
    enc.encode(texts)
    print("Cached", len(texts), "BGE document vectors", flush=True)


def check_mgrag():
    from types import SimpleNamespace

    from four_retrievers_graphs import Encoder, build_mg

    question = "Paris is the capital of France."
    nodes = [dict(id="city", label="Paris"), dict(id="country", label="France")]
    query_edge = dict(source="city", relation="capital of", target="country", polarity="positive")
    fact = dict(
        source="Paris", relation="capital of", target="France", sent_id=0, polarity="positive"
    )
    document = dict(title="Paris", sentences=[question], triples=[fact])
    fixture = SimpleNamespace(
        doc_ids=list("abcde"),
        docs={k: document for k in "abcde"},
        sents={k: [i] for i, k in enumerate("abcde")},
        queries={
            "positive": dict(question=question, graph=dict(nodes=nodes, edges=[query_edge])),
            "empty": dict(question=question, graph=dict(nodes=[], edges=[])),
        },
    )
    search = build_mg(fixture, Encoder())
    observed = {case: search(case)[1] for case in fixture.queries}
    assert observed["positive"]["stopped"] and len(observed["positive"]["visited"]) == 1
    assert not observed["empty"]["stopped"] and len(observed["empty"]["visited"]) == 5
    (OUT / "mgrag-control.json").write_text(json.dumps(observed, indent=2) + "\n")


def inspect_mgrag_unknown():
    """Test a necessary node-matching condition on the frozen top five, without answer labels."""
    import numpy as np
    from four_retrievers_graphs import Encoder, query_structure, triples

    documents, queries = corpus_inputs()
    encoder = Encoder()
    unknown = encoder.embed_query("?")
    maxima = {}
    with_unknown = 0
    for row in load("mgrag"):
        nodes, _ = query_structure(queries[row["qid"]])
        if "?" not in nodes.values():
            continue
        with_unknown += 1
        labels = sorted(
            {
                name
                for doc in row["initial"]
                for a, _, b, _ in triples(documents[doc])
                for name in (a, b)
            }
        )
        maximum = None
        if labels:
            vectors = encoder.encode(labels)
            cosines = (vectors @ unknown) / (
                np.linalg.norm(vectors, axis=1) * np.linalg.norm(unknown)
            )
            maximum = float(max(cosines))
        maxima[row["qid"]] = maximum
    eligible = sum(value is not None and value > 0.7 for value in maxima.values())
    report = dict(
        questions_with_unknown=with_unknown,
        passing_unknown_node_threshold=eligible,
        failing_unknown_node_threshold=with_unknown - eligible,
        maximum_cosine_by_question=maxima,
    )
    (OUT / "mgrag-unknown.json").write_text(json.dumps(report, indent=2) + "\n")


def retrieve(method):
    ids = split()
    c = Corpus(corpus_inputs(), ids)
    assert list(map(list, c.index.keys)) == shared_load("confirmation/sources")
    ranker = Reranker()
    if method == "simgrag":
        from source_budget_simgrag import make_retriever, retrieve_sources

        retriever, sources = make_retriever(c.docs, c.ids)

        def search(qid):
            v = retrieve_sources(
                c.queries[qid], retriever, sources, c.index.blocks, c.index.tokenizer
            )
            return v["sources"], dict(status=v["status"], witness=v["sources"])
    else:
        from four_retrievers_graphs import Encoder, build_mg, build_ngm

        search = {"mgrag": build_mg, "ngmrag": build_ngm}[method](c, Encoder())

    def run(qid):
        candidates, info = search(qid)
        return dict(
            **transfer(
                c.index, ranker, c.queries[qid]["question"], candidates, witness=method == "simgrag"
            ),
            **info,
        )

    write_arm("confirmation/" + method, run, ids)


def evaluate():
    results = {m: score("confirmation/" + m) for m in METHODS}
    adjusted = holm(
        {m: r["comparisons"]["pair_vs_selected"]["joint"]["exact_p"] for m, r in results.items()}
    )
    for m, r in results.items():
        r["primary_holm_p"] = adjusted[m]
    path = OUT / "summary.json"
    path.write_text(json.dumps(results, indent=2) + "\n")
    for m, r in results.items():
        print(
            m,
            [(k, v["joint"], v["em"], v["paid"]) for k, v in r["totals"].items()],
            r["primary_holm_p"],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "stage",
        choices=(
            "metadata",
            "gold-budget",
            "prime",
            "check-mgrag",
            "inspect-mgrag-unknown",
            "calibrate",
            "retrieve",
            "read",
            "score",
        ),
    )
    cli.add_argument("method", choices=METHODS, nargs="?")
    a = cli.parse_args()
    if a.stage in {"retrieve", "read"} and not a.method:
        cli.error("This stage requires a method")
    if a.stage == "metadata":
        metadata()
    elif a.stage == "gold-budget":
        gold_budget()
    elif a.stage == "prime":
        prime_embeddings()
    elif a.stage == "check-mgrag":
        check_mgrag()
    elif a.stage == "inspect-mgrag-unknown":
        inspect_mgrag_unknown()
    elif a.stage == "calibrate":
        calibrate("confirmation/simgrag")
    elif a.stage == "retrieve":
        retrieve(a.method)
    elif a.stage == "read":
        read_group("confirmation/" + a.method)
    else:
        evaluate()
