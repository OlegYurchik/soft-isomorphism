"""Audit identity-grounded refutations after an H11 fallback on frozen FactKG claims."""

import argparse
import json
import math
import pickle
import re
import time
import urllib.error
from collections import Counter
from pathlib import Path

from factkg_e1_pilot import api_key_for, call_model, digest, read_jsonl, write_jsonl
from factkg_h11_cost_gate import DATA, FRESH, MODEL, by_id, collect, paired, tally

OUT = Path("docs/benchmarks/h11-contradiction")
HOLDOUT = DATA / "h11-contradiction-300"
MANIFEST = Path("configs/splits/factkg-h11-contradiction-300.json")
FACTKG = Path("data/factkg/data/factkg_unzip")
FAMILY = ("plain", "grounded")
TYPE_PREDICATES = {"type", "rdftype", "instanceof", "class", "occupation", "genre"}
IDENTIFIERS = {
    "isbn",
    "isbnnumber",
    "issn",
    "iata",
    "iataairportcode",
    "icao",
    "icaoairportcode",
    "imdbid",
    "imo",
    "imonumber",
    "casnumber",
    "registrationnumber",
}
STOP = set(
    "a an and as at be by for from had has he in is it of on or that the to was who with".split()
)
NEGATION = re.compile(r"\b(?:not|no|never|neither|without|none|cannot)\b|n['’]t\b", re.I)

COMMON = (
    "Judge whether the supplied knowledge graph facts refute the claim. Use only these facts. "
    "Absence of evidence alone is not a contradiction. Return one JSON object. "
)
PLAIN = COMMON + (
    'Answer {"decision":"REFUTE"} when the facts suffice to declare the claim false; '
    'otherwise answer {"decision":"ABSTAIN"}.'
)
GROUNDED = COMMON + (
    'Return {"decision":"ABSTAIN"} unless you can cite a contradiction about the same entity '
    "and property. A fact about another similar entity cannot disprove existence. If REFUTE, use "
    'these fields: decision, conflict, side ("source" or "target" of the conflict fact = focal '
    'entity), reason ("incompatible_value" for mutually exclusive values or "explicit_negation" '
    "for a fact directly denied in the text), property_quote (exact words in the claim). "
    'Specify identity ("named" for a literal focal name with name_quote, or "key" for an unnamed '
    "entity bound by a matching unique identifier such as an ISBN). Cite link (fact number) "
    "incident to that SAME entity, and other_quote (the linked other endpoint exactly as named "
    "in the claim). The link is distinct from the conflict except when an edge between explicitly "
    "named endpoints is directly negated. Different names, quantities or objects are not exclusive "
    'by default. Use type_status="supported", type_quote (literal kind word(s) in claim) and '
    "type_fact (incident fact establishing or characteristic of this kind). If the text specifies "
    'no kind for a named entity, type_status="unspecified" is allowed. Abstain on incompatible or '
    "unknown specified kind. Use 1-based fact numbers, literal quotes, no explanations."
)


def words(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def aliases(node):
    names = {words(node), words(re.sub(r"\s*\([^()]+\)$", "", node.replace("_", " ")))}
    return names - {""}


def mentioned(node, claim):
    phrase = f" {words(claim)} "
    return any(f" {name} " in phrase for name in aliases(node))


def predicate_key(triple):
    return words(triple["relation"]).replace(" ", "")


def panel(claim, evidence, candidates):
    entities = {t[k] for t in evidence for k in ("source", "target") if not t[k].startswith('"')}
    keys = ("source", "relation", "target")
    used = {tuple(t[k] for k in keys) for t in evidence}
    query = set(words(claim).split()) - STOP
    ranked = {}
    for t in candidates:
        key = tuple(t[k] for k in keys)
        if key in used:
            continue
        s, r, o = key
        neighbours = [v for focal, v in [(s, o), (o, s)] if focal in entities and v != focal]
        if not neighbours:
            continue
        rel_words = words(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", r))
        ranked[key] = (
            predicate_key(t) in TYPE_PREDICATES,
            any(mentioned(v, claim) for v in neighbours),
            len(query.intersection(rel_words.split())),
        )
    ordered = sorted(ranked, key=lambda k: (tuple(-x for x in ranked[k]), k))
    return evidence + [dict(zip(keys, k, strict=True)) for k in ordered[:4]]


def checked_reply(arm, reply, claim, facts):
    """Return whether to retain H11's FALSE and the reason for the decision."""
    if not isinstance(reply, dict) or reply.get("decision") not in ("REFUTE", "ABSTAIN"):
        return True, "format_error_keep_baseline"
    if reply["decision"] == "ABSTAIN":
        return False, "model_abstained"
    if arm == "plain":
        return True, "plain_refutation"

    def fact(key):
        n = reply.get(key)
        return facts[n - 1] if type(n) is int and 1 <= n <= len(facts) else None

    def quote(key):
        value = reply.get(key)
        return value if isinstance(value, str) and value.strip() and value in claim else ""

    c, link = fact("conflict"), fact("link")
    side, reason = reply.get("side"), reply.get("reason")
    if not c or not link or side not in ("source", "target") or not quote("property_quote"):
        return False, "missing_conflict_or_link"
    focal = c[side]
    if focal.startswith('"') or focal not in (link["source"], link["target"]):
        return False, "different_focus"
    other = link["target"] if focal == link["source"] else link["source"]
    if other == focal or words(quote("other_quote")) not in aliases(other):
        return False, "unbound_neighbour"
    if reason not in ("explicit_negation", "incompatible_value"):
        return False, "unsupported_conflict"
    if reason == "explicit_negation" and not NEGATION.search(claim):
        return False, "missing_negation"
    identity = reply.get("identity")
    if identity == "named":
        if words(quote("name_quote")) not in aliases(focal):
            return False, "unbound_name"
    elif identity == "key":
        if link["source"] != focal or predicate_key(link) not in IDENTIFIERS:
            return False, "unbound_key"
    else:
        return False, "unbound_focus"
    if c == link and (reason != "explicit_negation" or identity != "named"):
        return False, "no_independent_link"
    if reply.get("type_status") == "supported":
        typing = fact("type_fact")
        if (
            not typing
            or focal not in (typing["source"], typing["target"])
            or not quote("type_quote")
        ):
            return False, "unverified_type"
    elif reply.get("type_status") != "unspecified" or identity != "named":
        return False, "unverified_type"
    return True, "grounded_refutation"


def prepare():
    ids = json.loads(MANIFEST.read_text())
    with (FACTKG / "factkg_test.pickle").open("rb") as stream:
        texts = {digest(q): q for q in pickle.load(stream)}
    excluded = {r["id"] for r in read_jsonl(Path("docs/benchmarks/h11-cost-gate/cases.jsonl"))}
    for split in ("train", "dev"):
        with (FACTKG / f"factkg_{split}.pickle").open("rb") as stream:
            excluded.update(digest(q) for q in pickle.load(stream))
    expected = sorted(
        texts.keys() - excluded, key=lambda i: digest("h11-contradiction-v1\n" + texts[i])
    )
    if len(ids) != 300 or ids != expected[:300]:
        raise ValueError("Manifest does not reproduce the frozen disjoint sample")
    (HOLDOUT / "input").mkdir(parents=True, exist_ok=True)
    (HOLDOUT / "extract").mkdir(exist_ok=True)
    (HOLDOUT / "input/factkg_test.pickle").write_bytes(pickle.dumps({texts[i]: {} for i in ids}))
    (HOLDOUT / "extract/relations.json").write_text("[]")


def pack(split):
    run, n = (HOLDOUT, 300) if split == "holdout" else (FRESH, 100)
    cases = collect(split, run / "extract", run / "reader", run / "match/full.jsonl", "full", n)
    ids = {r["id"] for r in cases}
    if split == "holdout":
        old = {r["id"] for r in read_jsonl(Path("docs/benchmarks/h11-cost-gate/cases.jsonl"))}
        if ids != set(json.loads(MANIFEST.read_text())) or ids & old:
            raise ValueError("Unpaired or reused evaluation claims")
    match = by_id(run / "match/full.jsonl")
    graphs = by_id(run / "extract/extract.jsonl")
    required = {r["id"] for r in cases if r["b1"] == "UNKNOWN" and r["fallback"] == "FALSE"}
    with (run / "pools/candidate-pools.jsonl").open() as stream:
        pools = {p["id"]: p for p in map(json.loads, stream) if p["id"] in required}
    for r in cases:
        extraction = graphs[r["id"]]
        r["valid_extraction"] = bool(extraction["valid_views"])
        r["extraction_finish"] = extraction["usage"][0]["tokens"].get("finish_reason", "unknown")
        r["h11"] = r["fallback"] if r["b1"] == "UNKNOWN" else r["b1"]
        r["b1_tokens"] = r.pop("base_tokens")
        r["h11_tokens"] = r["b1_tokens"] + r.pop("extra_tokens")
        del r["cost"], r["fallback"]
        if r["id"] in required:
            p = pools[r["id"]]
            if digest(p["text"]) != r["id"] or p["text"] != match[r["id"]]["text"]:
                raise ValueError("Wrong pool or mapping")
            ev = match[r["id"]]["match"]["evidence"]
            r.update(
                claim=p["text"],
                original_facts=len(ev),
                facts=panel(p["text"], ev, p["pool_triples"]),
            )
    write_jsonl(OUT / f"{split}-cases.jsonl", cases)


def messages(arm, r):
    # Only the claim and KG panel may enter either prompt.
    body = json.dumps(
        {
            "claim": r["claim"],
            "facts": [
                [i, t["source"], t["relation"], t["target"]] for i, t in enumerate(r["facts"], 1)
            ],
        },
        ensure_ascii=False,
    )
    return (PLAIN if arm == "plain" else GROUNDED), body


def fingerprint(arm, r):
    return digest(json.dumps([MODEL, 256, *messages(arm, r)], ensure_ascii=False))


def request(arm, r, key):
    system, user = messages(arm, r)
    for attempt in range(3):
        try:
            raw, usage, _ = call_model(
                "https://api.duckduck.cloud",
                system,
                user,
                256,
                model=MODEL,
                api_key=key,
                json_mode="object",
                timeout=60,
            )
            break
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == 2 or (
                isinstance(exc, urllib.error.HTTPError) and exc.code < 500 and exc.code != 429
            ):
                raise
            time.sleep(2**attempt)
    return dict(id=r["id"], arm=arm, prompt_sha=fingerprint(arm, r), raw=raw, usage=usage)


def fetch(split):
    rows = read_jsonl(OUT / f"{split}-cases.jsonl")
    path = OUT / f"{split}-reader.jsonl"
    cached = audit_cache(path)
    tasks = [(r, arm) for r in rows if "facts" in r for arm in FAMILY]
    prompts = {(r["id"], a): fingerprint(a, r) for r, a in tasks}
    if any(record["prompt_sha"] != prompts.get(key) for key, record in cached.items()):
        raise ValueError("A previous response belongs to a different prompt or evidence panel")
    missing = [(r, a) for r, a in tasks if (r["id"], a) not in cached]
    if missing:
        key = api_key_for(argparse.Namespace(kilo_auth_provider="itmo_lab"))
        with path.open("a") as stream:
            for r, arm in missing:
                record = request(arm, r, key)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
    print(f"{split}: {len(tasks)} audit prompts, {len(missing)} new responses", flush=True)


def audit_cache(path):
    rows = read_jsonl(path) if path.exists() else []
    cache = {(r["id"], r["arm"]): r for r in rows}
    if len(cache) != len(rows):
        raise ValueError("Duplicate cached verifier response")
    return cache


def right_tail(n, errors, vetoes, prevented):
    # Conditional probability that random abstention prevents at least this many errors.
    return sum(
        math.comb(errors, x) * math.comb(n - errors, vetoes - x)
        for x in range(max(prevented, vetoes - (n - errors)), min(vetoes, errors) + 1)
    ) / math.comb(n, vetoes)


def score(split):
    cases = by_id(OUT / f"{split}-cases.jsonl")
    if split == "holdout" and cases.keys() != set(json.loads(MANIFEST.read_text())):
        raise ValueError("Holdout differs from the frozen manifest")
    rows = list(cases.values())
    cache = audit_cache(OUT / f"{split}-reader.jsonl")
    pending = {r["id"] for r in rows if r["b1"] == "UNKNOWN" and r["h11"] == "FALSE"}
    if pending != {r["id"] for r in rows if "facts" in r}:
        raise ValueError("Verifier panels differ from the eligible H11 refutations")
    if cache.keys() != {(i, a) for i in pending for a in FAMILY}:
        raise ValueError("Incomplete paired verification")
    gold = [r["gold"] for r in rows]
    valid = sum(r["gold"] == "FALSE" for r in rows if r["id"] in pending)
    errors = len(pending) - valid
    baseline = sum(r["h11_tokens"] for r in rows)
    stats = {}
    accepted = {}
    for arm in ("H11", "veto_all", *FAMILY):
        predictions = []
        kept = {}
        reasons = Counter()
        proposed_refutations = Counter()
        finishes = Counter()
        ins = outs = 0
        for r in rows:
            v = r["h11"]
            if r["id"] in pending:
                keep = arm == "H11"
                if arm in FAMILY:
                    record = cache[r["id"], arm]
                    if record["prompt_sha"] != fingerprint(arm, r):
                        raise ValueError("Prompt changed, old result cannot be reused")
                    usage = record["usage"]
                    finishes[usage.get("finish_reason", "unknown")] += 1
                    ins += usage["prompt_tokens"]
                    outs += usage["completion_tokens"]
                    if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
                        raise ValueError("Unreconciled token usage")
                    try:
                        reply = json.loads(record["raw"])
                    except ValueError:
                        reply = None
                    if isinstance(reply, dict) and reply.get("decision") == "REFUTE":
                        proposed_refutations["correct" if r["gold"] == "FALSE" else "wrong"] += 1
                    keep, why = checked_reply(arm, reply, r["claim"], r["facts"])
                    reasons[why] += 1
                kept[r["id"]] = keep
                if not keep:
                    v = "UNKNOWN"
            predictions.append(v)
        accepted[arm] = kept
        k = sum(not v for v in kept.values())
        avoided = sum(not kept[r["id"]] and r["gold"] == "TRUE" for r in rows if r["id"] in pending)
        lost = k - avoided
        p = right_tail(len(pending), errors, k, avoided)
        stats[arm] = dict(
            **tally(predictions, gold),
            prevented=avoided,
            lost=lost,
            refutations_retained=valid - lost,
            random_expected_prevented=k * errors / len(pending) if pending else 0,
            random_p=p,
            calls=len(pending) if arm in FAMILY else 0,
            extra_input=ins,
            extra_output=outs,
            total_tokens=baseline + ins + outs,
            reasons=dict(reasons),
            proposed_refutations=dict(proposed_refutations),
            finish_reasons=dict(finishes),
            passed=bool(
                errors
                and valid
                and avoided / errors >= 0.3
                and (valid - lost) / valid >= 0.8
                and (ins + outs) / baseline <= 0.05
                and p < 0.05
            ),
        )
    disagreements = Counter()
    for r in rows:
        i = r["id"]
        if i in pending and accepted["plain"][i] != accepted["grounded"][i]:
            which = "only_plain_kept" if accepted["plain"][i] else "only_grounded_kept"
            disagreements[which + "_" + ("correct" if r["gold"] == "FALSE" else "wrong")] += 1
    b1 = [r["b1"] for r in rows]
    h11 = [r["h11"] for r in rows]
    # TRUE was chosen on the earlier development split, before this experiment.
    binary_b1, binary_h11 = ([v if v != "UNKNOWN" else "TRUE" for v in arm] for arm in (b1, h11))
    summary = dict(
        n=len(rows),
        valid_extractions=sum(r["valid_extraction"] for r in rows),
        extraction_finishes=dict(Counter(r["extraction_finish"] for r in rows)),
        b1=dict(**tally(b1, gold), total_tokens=sum(r["b1_tokens"] for r in rows)),
        h11_vs_b1=paired(h11, b1, gold),
        binary_true_default=dict(
            b1_correct=tally(binary_b1, gold)["correct"],
            h11_correct=tally(binary_h11, gold)["correct"],
            **paired(binary_h11, binary_b1, gold),
        ),
        baseline_true_refutations=valid,
        baseline_false_refutations=errors,
        arms=stats,
        structured_vs_plain=dict(disagreements),
    )
    (OUT / f"{split}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("prepare", "pack", "fetch", "score"))
    cli.add_argument("--split", choices=("development", "holdout"), default="holdout")
    args = cli.parse_args()
    if args.step == "prepare":
        prepare()
    else:
        {"pack": pack, "fetch": fetch, "score": score}[args.step](args.split)
