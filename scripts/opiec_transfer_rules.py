"""Compile signed, bounded subproperty and inverse paths from two pinned public schemas."""

import hashlib
import re
from collections import defaultdict, deque
from pathlib import Path
from xml.etree import ElementTree

DBO = "http://dbpedia.org/ontology/"
DUL = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#"
OWL = "http://www.w3.org/2002/07/owl#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
PREFIX = {DBO: "dbo:", DUL: "dul:", OWL: "owl:", RDF: "rdf:", RDFS: "rdfs:"}
SCHEMA_FILES = {
    "ontology-2018.owl": "e390f41ffc978cd4b1e5fc7e29e93ff692dccd7450bd9a7bf8d6666de1701b41",
    "dul.n3": "34cfcbc9579e1e5881cf8f2014b131dbe14b0c98a2c37e1838e0094938e36fce",
}


def compact(iri):
    for base, prefix in PREFIX.items():
        if iri.startswith(base):
            return prefix + iri[len(base) :]
    return iri


def flip(prop):
    return prop.removeprefix("~") if prop.startswith("~") else "~" + prop


def axioms(folder: Path):
    for filename, expected in SCHEMA_FILES.items():
        if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected schema bytes in {filename}")
    for node in ElementTree.parse(folder / "ontology-2018.owl").getroot():
        source = node.get("{" + RDF + "}about")
        if not source:
            continue
        if node.tag == "{" + OWL + "}SymmetricProperty":
            yield compact(source), "owl:inverseOf", compact(source)
        for prop in node:
            target = prop.get("{" + RDF + "}resource")
            if target:
                namespace, local = prop.tag[1:].split("}", 1)
                yield compact(source), compact(namespace + local), compact(target)
    for line in (folder / "dul.n3").read_text().splitlines():
        match = re.fullmatch(r"<([^>]+)>\s+<([^>]+)>\s+<([^>]+)>\s*\.", line.strip())
        if match:
            yield tuple(compact(value) for value in match.groups())


def schema_edges(triples):
    """Signed predicates denote the argument order of the textual relation."""
    edges = set()
    for source, rel, target in triples:
        if rel == "rdf:type" and target == "owl:SymmetricProperty":
            target, rel = source, "owl:inverseOf"
        if rel not in ("rdfs:subPropertyOf", "owl:equivalentProperty", "owl:inverseOf"):
            continue
        dest = flip(target) if rel == "owl:inverseOf" else target
        for a, b in ((source, dest), (flip(source), flip(dest))):
            edges.add((a, rel, b))
            if rel != "rdfs:subPropertyOf":
                edges.add((b, rel, a))
    return sorted(edges)


def lookup(goal, edges, mode, limit=4):
    incoming = defaultdict(list)
    for a, relation, b in edges:
        if relation == "rdfs:subPropertyOf":
            if mode == "equivalent":
                continue
            if mode == "reverse":
                a, b = b, a
                relation = "reverse(subPropertyOf)"
        incoming[b].append((a, relation))
    paths = {goal: ()}
    queue = deque([goal])
    while queue:
        destination = queue.popleft()
        if len(paths[destination]) >= limit:
            continue
        for source, label in sorted(incoming[destination]):
            if source not in paths:
                paths[source] = ((source, label, destination),) + paths[destination]
                queue.append(source)
    return {
        k.replace("dbo:", "", 1): v for k, v in paths.items() if k.lstrip("~").startswith("dbo:")
    }


def compile_rules(goals, edges):
    catalog = {}
    for name, (_, root, direct) in goals.items():
        arms = {"direct": {prop: () for prop in direct}}
        for mode in ("equivalent", "directed", "reverse"):
            from_schema = lookup(root, edges, mode)
            arms[mode] = {**from_schema, **arms["direct"]}
        # Two separate traversals: no path can rise to a common ancestor and descend a sibling.
        arms["symmetric"] = dict(arms["directed"])
        for prop, path in arms.pop("reverse").items():
            other = arms["symmetric"].get(prop)
            if other is None or (len(path), path) < (len(other), other):
                arms["symmetric"][prop] = path
        catalog[name] = arms
    return catalog
