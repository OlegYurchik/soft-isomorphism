"""Short-circuit SimGRAG only with a whole-claim directed FactKG witness."""

import argparse
import ast
import hashlib
import importlib.util
import json
import pickle
import re
import subprocess
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from factkg_e1_pilot import HTTPS_CONTEXT, api_key_for, digest, read_jsonl, write_jsonl
from factkg_h11_semantic_proof import MODEL, grade, packet_item
from factkg_h11_third_sample import KG
from factkg_h11_two_conditions import load_split

OUT = Path("docs/benchmarks/simgrag-pareto")
WORK = Path("data/evaluation/simgrag-pareto")
AUTHOR = WORK.with_name("simgrag-author")
REV = "1dd95cc63240b19393f2527a775805c850a633a2"
RELATIONS = Path(
    "data/factkg/with_evidence/retrieve/model/relation_predict/relations_for_final.pickle"
)
# The identifiers always denote source -> target in DBpedia. Reverse forms
# swap the two noun phrases before graph lookup.
FORMS = (
    (r"was born in|is born in", ("birthPlace", "placeOfBirth"), False),
    (r"died in|passed away in", ("deathPlace", "placeOfDeath"), False),
    (
        r"is (?:actually )?located in|is (?:situated )?in",
        ("location", "locationCity", "locationCountry"),
        False,
    ),
    (r"is (?:actually )?part of|is a part of", ("isPartOf",), False),
    (r"is an ingredient (?:in|of)", ("ingredient", "mainIngredient"), True),
    (r"(?:contains|has as an ingredient)", ("ingredient", "mainIngredient"), False),
    (r"was published by|is published by", ("publisher",), False),
    (r"published", ("publisher",), True),
    (r"was written by|is written by", ("author", "writer"), False),
    (r"was directed by|is directed by", ("director",), False),
    (r"was founded by", ("founder", "foundedBy"), False),
    (r"is owned by", ("owner",), False),
    (r"is the capital of", ("capital",), True),
    (r"is the spouse of|was married to", ("spouse",), False),
    (r"has the publisher", ("publisher",), False),
)
EXISTS = {
    "spouse": ("spouse",),
    "child": ("child", "children"),
    "award": ("award", "awards"),
    "capital": ("capital",),
    "predecessor": ("predecessor",),
    "successor": ("successor",),
    "nickname": ("nickname",),
    "parent company": ("parentCompany",),
    "garrison": ("garrison",),
    "youthclub": ("youthclubs", "youthClubs"),
    "religion": ("religion",),
    "publisher": ("publisher",),
    "mascot": ("mascot",),
}
FORM = [
    (re.compile(rf"(?P<a>.+?) (?P<r>{pattern}) (?P<b>.+)", re.I), props, rev)
    for pattern, props, rev in FORMS
]
EXIST = re.compile(r"(.+?) (?:has|had) (?:a|an) (" + "|".join(EXISTS) + ")", re.I)
LEAD = re.compile(r"^(?:(?:well|yes|yep|yeah|actually),?\s+|i (?:know|understand) that )", re.I)
BAD = {"unknown", "none", "n/a", "yes", "no", "true", "false", "-", "0"}


def canonical(s):
    return " ".join(unicodedata.normalize("NFKC", s).replace("_", " ").casefold().split())


def parse(text):
    text = LEAD.sub("", text.strip(), count=1).rstrip(".!").strip()
    if "?" in text:
        return []
    out = []
    for pattern, props, reverse in FORM:
        m = pattern.fullmatch(text)
        if m:
            a, b = canonical(m["a"]), canonical(m["b"])
            out.append((b if reverse else a, props, a if reverse else b, m["r"].lower()))
    m = EXIST.fullmatch(text)
    if m:
        rel = m[2].lower()
        out.append((canonical(m[1]), EXISTS[rel], None, rel))
    return out


def literal(phrase, prop):
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", prop).lower()
    words = set(phrase.split()) - {
        "is",
        "was",
        "the",
        "a",
        "an",
        "as",
        "of",
        "by",
        "in",
        "has",
        "had",
        "actually",
    }
    return words == set(name.split()) - {"is", "was", "the", "a", "an", "of", "by", "in"}


def certificate(kg, names, parsed, allowed):
    for subject, props, obj, phrase in parsed:
        subjects = names.get(subject, ())
        if len(subjects) != 1 or (obj and len(names.get(obj, ())) != 1):
            continue
        s = subjects[0]
        target = names[obj][0] if obj else None
        for p in props:
            if p not in allowed:
                continue
            values = kg[s].get(p, ())
            if target:
                hits = [target] if target in values else []
            else:
                hits = sorted(
                    v
                    for v in values
                    if v and canonical(v.strip('"')) not in BAD and len(v.strip('"')) > 1
                )
            if hits:
                return (s, p, hits[0]), literal(phrase, p)
    return None, False


def split_paths(split):
    return OUT / f"{split}-ids.json", OUT / f"{split}-hits.jsonl"


def verify_claim(text, kg, names, allowed, simgrag):
    """Use a complete directed witness or delegate the original text to SimGRAG."""
    fact, lexical = certificate(kg, names, parse(text), allowed)
    if not fact:
        return simgrag(text)
    return dict(
        query=text,
        evidences=[[fact]],
        answer_llm_output="True",
        decision_source="directed_witness",
        literal=lexical,
    )


def name_index(kg, texts):
    wanted = {name for q in texts for a, _, b, _ in parse(q) for name in (a, b) if name}
    names = {}
    for node in kg:
        if not node.startswith('"'):
            key = canonical(node)
            if key in wanted:
                names.setdefault(key, []).append(node)
    return names


def freeze(reserve=False):
    parts = {s: load_split(s) for s in ("train", "dev", "test")}
    vocab = {s: {canonical(q) for q in rows} for s, rows in parts.items()}
    seen = set()
    for f in Path("configs/splits").glob("factkg-*.json"):
        data = json.loads(f.read_text())
        items = [r for seq in data.values() for r in seq] if isinstance(data, dict) else data
        seen.update(r["id"] if isinstance(r, dict) else r for r in items)
    with Path("data/evaluation/h11-fact-or-fiction/input/factkg_test.pickle").open("rb") as f:
        seen.update(digest(q) for q in pickle.load(f))
    seen_pairs = set()
    for s in ("dev", "test"):
        seen.update(sorted(digest(q) for q in parts[s])[:2000])
    for rows in parts.values():
        seen_pairs.update(
            tuple(sorted(r["Entity_set"])) for q, r in rows.items() if digest(q) in seen
        )
    for split, limit in (("dev", 1400), ("test", 3000)):
        other = set.union(*(v for s, v in vocab.items() if s != split))
        ids = []
        for q in sorted(parts[split], key=lambda q: digest("simgrag-certificate-v1/" + q)):
            pair = tuple(sorted(parts[split][q]["Entity_set"]))
            if digest(q) in seen or canonical(q) in other or pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            ids.append(digest(q))
            if len(ids) == limit:
                break
        f, _ = split_paths(split)
        if f.exists() and json.loads(f.read_text()) != ids:
            raise ValueError("Frozen cohort changed")
        f.write_text(json.dumps(ids, indent=2) + "\n")
        print(split, len(ids))
    if reserve:
        # Every eligible remaining test group is included; the grammar is frozen.
        used_subjects = {
            r["facts"][0][0] for s in ("dev", "test") for r in read_jsonl(split_paths(s)[1])
        }
        examples = {
            canonical(example["query"]).rstrip(".!? ")
            for kind in ("answer", "rewrite")
            for example in author_module(kind, f"prompts/{kind}_FactKG.py").examples
        }
        ids = []
        for q in sorted(parts["test"], key=lambda q: digest("simgrag-reserve-v1/" + q)):
            pair = tuple(sorted(parts["test"][q]["Entity_set"]))
            if (
                pair in seen_pairs
                or digest(q) in seen
                or used_subjects.intersection(pair)
                or canonical(q) in other
                or canonical(q).rstrip(".!? ") in examples
            ):
                continue
            seen_pairs.add(pair)
            ids.append(digest(q))
        f, _ = split_paths("reserve")
        if f.exists() and json.loads(f.read_text()) != ids:
            raise ValueError("Frozen reserve changed")
        f.write_text(json.dumps(ids, indent=2) + "\n")
        print("reserve", len(ids))


def search(split):
    f, out = split_paths(split)
    ids = json.loads(f.read_text())
    raw = {
        digest(q): (q, r) for q, r in load_split("test" if split == "reserve" else split).items()
    }
    with KG.open("rb") as stream:
        kg = pickle.load(stream)
    allowed = set(pickle.loads(RELATIONS.read_bytes()))
    start = time.monotonic()
    names = name_index(kg, (raw[i][0] for i in ids))
    build = time.monotonic() - start
    hits = []
    start = time.monotonic()
    for uid in ids:
        text, r = raw[uid]
        result = verify_claim(text, kg, names, allowed, lambda _: None)
        if result is not None:
            hits.append(
                dict(
                    id=uid,
                    claim=text,
                    facts=result["evidences"][0],
                    literal=result["literal"],
                    gold=r["Label"][0],
                )
            )
    elapsed = time.monotonic() - start
    write_jsonl(out, hits)
    (WORK / f"{split}-timing.json").write_text(
        json.dumps(dict(n=len(ids), lookup_build_seconds=build, online_seconds=elapsed))
    )
    print(
        split,
        "n/hits/distinct/false",
        len(ids),
        len(hits),
        len({tuple(r["facts"][0]) for r in hits}),
        sum(not r["gold"] for r in hits),
        flush=True,
    )


def author_module(name, path):
    if (
        subprocess.check_output(["git", "-C", str(AUTHOR), "rev-parse", "HEAD"], text=True).strip()
        != REV
    ):
        raise ValueError("Unexpected SimGRAG revision")
    spec = importlib.util.spec_from_file_location(name, AUTHOR / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def chat(prompt):
    key = api_key_for(SimpleNamespace(kilo_auth_provider="itmo_lab"))
    body = dict(
        model=MODEL,
        messages=[dict(role="user", content=prompt)],
        temperature=0.2,
        top_p=0.1,
        max_tokens=1024,
        seed=42,
        chat_template_kwargs=dict(enable_thinking=False),
    )
    req = urllib.request.Request(
        "https://api.duckduck.cloud/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "OpenAI/Python 1.0",
            "Authorization": "Bearer " + key,
        },
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=80, context=HTTPS_CONTEXT) as response:
                payload = json.load(response)
            return payload["choices"][0]["message"]["content"], payload["usage"]
        except (OSError, ValueError, KeyError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def rewrite(split):
    promptmod = author_module("rewrite_factkg", "prompts/rewrite_FactKG.py")
    _, f = split_paths(split)
    out = OUT / f"{split}-rewrite.jsonl"
    prior = {r["id"] for r in read_jsonl(out)} if out.exists() else set()

    def run(r):
        prompt = promptmod.get(r["claim"], shot=12)
        text, usage = chat(prompt)
        try:
            graph = ast.literal_eval(text[text.index("{") : text.rindex("}") + 1])["graph"]
        except (ValueError, SyntaxError, KeyError, TypeError):
            graph = []
        return dict(
            id=r["id"],
            prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
            output=text,
            graph=graph,
            usage=usage,
        )

    with out.open("a") as stream, ThreadPoolExecutor(max_workers=5) as executor:
        for result in executor.map(run, [r for r in read_jsonl(f) if r["id"] not in prior]):
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()


def judge(split):
    _, f = split_paths(split)
    items = [packet_item(r["claim"], r["facts"]) for r in read_jsonl(f)]
    with (OUT / f"{split}-judge.jsonl").open("a") as stream:
        grade({r["key"]: r for r in items}, stream)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("freeze", "search", "rewrite", "judge"))
    cli.add_argument("split", choices=("dev", "test", "reserve"), nargs="?", default="dev")
    args = cli.parse_args()
    if args.step == "freeze":
        freeze(reserve=args.split == "reserve")
    else:
        {"search": search, "rewrite": rewrite, "judge": judge}[args.step](args.split)
