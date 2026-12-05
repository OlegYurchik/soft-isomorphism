"""Test selective relaxation of relation similarity based on the endpoint value."""

import json
import pickle
import re
import time
from functools import lru_cache

from factkg_e1_pilot import write_jsonl
from factkg_e4_experiment import SIMILARITY_THRESHOLD, OnnxRelationEncoder, relation_text
from factkg_h11_cost_gate import by_id
from factkg_h11_shared_vertex import iso_date, rerank
from factkg_h11_type_sample import KG, OUT, WORK

LOOSE = 0.35
ARMS = ("strict", "loose", "typed", "typed-independent")
LOCATION_QUERY = re.compile(
    r"\b(?:in|at|from|place|birthplace|location|located|situated|country|city|town|capital|hometown|residence|headquarters|nationality)\b"
)
GEOGRAPHIC_ATTRIBUTES = {
    "populationTotal",
    "populationDensity",
    "postalCode",
    "areaCode",
    "capital",
    "isoCode",
    "subdivisionType",
    "latd",
    "latitude",
    "longd",
    "longitude",
}
GEO_CLASSES = {
    "city",
    "town",
    "village",
    "country",
    "capital",
    "place",
    "settlement",
    "island",
    "location",
    "municipality",
    "state",
    "province",
    "administrative region",
    "populated place",
}


@lru_cache(maxsize=16384)
def literal_type(label):
    s = label.strip('"').strip()
    if re.fullmatch(r"\d{4}(?:\.0+)?", s) and 1000 <= int(float(s)) <= 2099:
        return "temporal"
    if re.search(r"\d", s) and iso_date(s):
        return "temporal"
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", s):
        return "quantity"
    return None


def geo_value(entity, kg):
    if entity.startswith('"'):
        return False
    properties = kg.get(entity, {})
    return bool(GEOGRAPHIC_ATTRIBUTES.intersection(properties)) or any(
        relation_text(v) in GEO_CLASSES
        for k in ("type", "rdf:type", "class")
        for v in properties.get(k, ())
    )


@lru_cache(maxsize=4096)
def predicate_type(predicate):
    words = set(relation_text(predicate).split())
    if words & {"date", "year", "month", "time"} or predicate in {
        "built",
        "established",
        "founded",
        "retired",
        "opened",
    }:
        return "temporal"
    if words & {
        "location",
        "place",
        "city",
        "country",
        "state",
        "town",
        "region",
        "capital",
        "residence",
        "nationality",
        "headquarters",
        "hometown",
    }:
        return "place"
    if words & {
        "number",
        "count",
        "total",
        "population",
        "density",
        "length",
        "height",
        "elevation",
        "weight",
        "capacity",
        "area",
        "width",
        "mass",
        "distance",
        "floors",
        "pages",
    }:
        return "quantity"
    return None


def accept_weak(query, label, anchor, predicate, outbound, kg):
    if not outbound:
        return False
    expected = predicate_type(predicate)
    if expected == "place":
        return bool(LOCATION_QUERY.search(relation_text(query))) and geo_value(anchor, kg)
    return (
        expected is not None
        and literal_type(label) == expected
        and literal_type(anchor) == expected
    )


def variants(pool, facts, kg, encoder):
    results = {}
    for arm, threshold, rule in (
        ("strict", SIMILARITY_THRESHOLD, None),
        ("loose", LOOSE, None),
        ("typed", LOOSE, accept_weak),
    ):
        picks, trace = rerank(pool, facts, kg, encoder, threshold=threshold, accept_weak=rule)
        results[arm] = dict(**picks["shared"], trace=trace)
        if arm == "typed":
            results["typed-independent"] = dict(**picks["independent"], trace=trace)
    return results


def retrieve():
    full = by_id(WORK / "match/full.jsonl")
    start = time.monotonic()
    with KG.open("rb") as stream:
        kg = pickle.load(stream)
    encoder = OnnxRelationEncoder()
    ready = time.monotonic()
    outputs = {a: [] for a in ARMS}
    with (WORK / "pools/candidate-pools.jsonl").open() as stream:
        for line in stream:
            pool = json.loads(line)
            i = pool["id"]
            if i not in full:
                continue
            if full[i]["text"] != pool["text"]:
                raise ValueError("Wrong baseline for claim")
            for a, r in variants(pool, full[i]["match"]["evidence"], kg, encoder).items():
                outputs[a].append(dict(id=i, text=pool["text"], **r))
    for a, rows in outputs.items():
        if len(rows) != len(full) or {r["id"] for r in rows} != full.keys():
            raise ValueError("Incomplete paired retrieval")
        write_jsonl(WORK / f"match/{a}.jsonl", rows)
    (OUT / "timing.json").write_text(
        json.dumps(
            dict(
                kg_and_encoder_load_s=ready - start,
                all_variants_and_pool_io_s=time.monotonic() - ready,
            ),
            indent=2,
        )
        + "\n"
    )
    example = json.loads((OUT.parent / "h11-shared-vertex/development-example.json").read_text())
    (OUT / "development-example.json").write_text(
        json.dumps(variants(example, example["h11_facts"], kg, encoder), indent=2) + "\n"
    )
    # Keep the same KG and encoder in memory for the separate controlled retrieval check.
    from factkg_h11_type_probe import run_probe

    run_probe(kg, encoder, variants)


if __name__ == "__main__":
    retrieve()
