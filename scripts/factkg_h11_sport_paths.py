"""Audit explicit sports evidence at distances one to three from a known player."""

import json
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

from factkg_e1_pilot import digest, read_jsonl, write_jsonl
from factkg_h11_role_evidence import OUT as ROLES
from factkg_h11_role_evidence import ROLE
from factkg_h11_third_sample import FACTKG, KG, OUT, solutions

RESULTS = Path("docs/benchmarks/h11-sport-paths")
SPORTS = {
    "soccer player": ("association football", "soccer"),
    "ice hockey player": ("ice hockey",),
    "basketball player": ("basketball",),
}
PERSON_TYPES = {
    "soccer player": {"soccer player", "association football player", "association footballer"},
    "ice hockey player": {"ice hockey player", "ice hockey defenceman", "ice hockey goaltender"},
    "basketball player": {"basketball player"},
}
TEAM = {"team", "clubs", "club", "youthclubs", "youthClubs", "nationalteam", "nationalTeam"}
LEAGUE = {"league", "leagues"}
BIOGRAPHY = TEAM | {
    "birthPlace",
    "placeOfBirth",
    "birthDate",
    "dateOfBirth",
    "birthYear",
    "nationality",
    "height",
    "Person/height",
    "weight",
    "Person/weight",
    "college",
    "draftYear",
    "managerClubs",
    "managerclubs",
    "position",
}


def role(claim):
    match = ROLE.match(claim)
    if match and match[1].casefold() in SPORTS:
        return match[1].casefold()
    return None


def label(value):
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value.strip('"').replace("_", " ")).casefold()


def witnesses(kg, person):
    paths = {}
    frontier = [(person, ())]
    for level, onward in enumerate((TEAM, LEAGUE, set())):
        next_paths = []
        for node, prefix in frontier:
            for prop, values in kg.get(node, {}).items():
                terminal = prop in {"sport", "sports", "type", "rdf:type"} or (
                    level == 0 and prop in {"occupation", "profession"}
                )
                if prop not in onward and not terminal:
                    continue
                for value in values:
                    if not value or value == person or any(t[2] == value for t in prefix):
                        continue
                    path = (*prefix, (node, prop, value))
                    if prop in onward:
                        next_paths.append((value, path))
                        continue
                    term = label(value)
                    for target, names in SPORTS.items():
                        if prop in {"sport", "sports"}:
                            matches = term in names
                        elif level == 0:
                            matches = term in PERSON_TYPES[target]
                        else:
                            kinds = ("team", "club") if level == 1 else ("league",)
                            matches = any(
                                term == f"{name} {kind}" for name in names for kind in kinds
                            )
                        if matches and (
                            target not in paths
                            or (len(path), path) < (len(paths[target]), paths[target])
                        ):
                            paths[target] = path
        frontier = next_paths
    return paths


def cohort(kg):
    groups = {"previous": defaultdict(list), "additional": defaultdict(list)}
    blocked_people = set()
    blocked_ids = set()
    skipped = Counter()
    candidate_pairs = []
    files = [OUT / f"{name}-cases.jsonl" for name in ("dev", "train", "normalized", "local")]
    for file in [*files, ROLES / "cases.jsonl"]:
        for r in read_jsonl(file):
            centres = r.get("solutions", r.get("annotated_centres", []))
            blocked_people.update(centres)
            blocked_ids.add(r["id"])
            text = r.get("text") or r["claim"]
            if not r["gold"] or not role(text):
                continue
            if len(centres) != 1:
                skipped["previous_not_unique"] += 1
                continue
            groups["previous"][centres[0]].append((text, file.stem))
    for split in ("dev", "train"):
        with (FACTKG / f"factkg_{split}.pickle").open("rb") as f:
            source = pickle.load(f)
        for text, r in source.items():
            if not r["Label"][0] or digest(text) in blocked_ids:
                continue
            ev = r.get("Evidence", {})
            if len(ev) not in (2, 3) or set(ev) != set(r["Entity_set"]):
                continue
            if split == "dev" and len(ev) == 2:
                a, b = sorted(ev)
                if has_two_relation_path(ev[a], ev[b]):
                    candidate_pairs.append((a, b))
            if not role(text):
                continue
            spec = {}
            for anchor, routes in ev.items():
                if not routes or any(len(p) != 2 for p in routes):
                    break
                props = {p[0] for p in routes}
                if len(props) != 1:
                    break
                prop = props.pop()
                if not prop.startswith("~") or prop[1:] not in BIOGRAPHY:
                    break
                spec[anchor] = prop
            if len(spec) != len(ev):
                continue
            people = solutions(kg, spec)
            if len(people) == 1:
                person = people.pop()
                if person not in blocked_people:
                    groups["additional"][person].append((text, split))
    inventory = dict(
        positive_dev_texts=len(candidate_pairs), endpoint_pairs=len(set(candidate_pairs))
    )
    return groups, skipped, inventory


def has_two_relation_path(forward, backward):
    """Count a path only if its inverse appears in the other anchor's annotation."""
    for path in forward:
        if len(path) != 2 or path[0].lstrip("~") == path[1].lstrip("~"):
            continue
        reverse = [p[1:] if p.startswith("~") else "~" + p for p in reversed(path)]
        if reverse in backward:
            return True
    return False


def main():
    with KG.open("rb") as stream:
        kg = pickle.load(stream)
    groups, skipped, inventory = cohort(kg)
    rows = []
    summary = {}
    for group, people in groups.items():
        for person, entries in sorted(people.items()):
            roles = {role(text) for text, _ in entries}
            if len(roles) != 1:
                skipped[group + "_multiple_sports"] += 1
                continue
            paths = witnesses(kg, person)
            rows.append(
                dict(
                    group=group,
                    person=person,
                    role=roles.pop(),
                    claims=sorted(set(entries)),
                    paths=paths,
                )
            )
        current = [r for r in rows if r["group"] == group]
        summary[group] = dict(
            people=len(current),
            roles=dict(Counter(r["role"] for r in current)),
            claims=sum(len(r["claims"]) for r in current),
            supported_by_depth=[
                sum(
                    r["role"] in r["paths"] and len(r["paths"][r["role"]]) <= depth for r in current
                )
                for depth in (1, 2, 3)
            ],
            alternative_sport_found=sum(bool(set(r["paths"]) - {r["role"]}) for r in current),
        )
    summary["excluded"] = dict(skipped)
    summary["followup_inventory"] = inventory
    write_jsonl(RESULTS / "cases.jsonl", rows)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
