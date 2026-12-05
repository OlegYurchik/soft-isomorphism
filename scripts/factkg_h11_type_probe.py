"""Controlled exact-pair recovery on disjoint KG people, independent of the language model."""

import json
import pickle
import re

from factkg_e1_pilot import digest, write_jsonl
from factkg_h11_shared_sample import MANIFEST as PRIOR_180
from factkg_h11_type_sample import FACTKG, MANIFEST, OUT, joint_centres

EVENTS = {
    "birth": ("birthDate", "birthPlace", "born"),
    "death": ("deathDate", "deathPlace", "died"),
}
DATE = re.compile(r'^"\d{4}-\d{2}-\d{2}"$')


def exclude(kg):
    cohort = json.loads(MANIFEST.read_text())
    ids = {r["id"] for r in cohort} | set(json.loads(PRIOR_180.read_text()))
    omitted = {c for r in cohort for c in r["centres"]}
    with (FACTKG / "factkg_dev.pickle").open("rb") as stream:
        for q, a in pickle.load(stream).items():
            if digest(q) in ids:
                omitted.update(a["Entity_set"])
                omitted.update(joint_centres(a, kg))
    old = json.loads((OUT.parent / "h11-shared-vertex/structural-diagnosis.json").read_text())
    for r in [*old["holdout"].values(), old["development_example"]]:
        for hit in r["best_joint_pair"]:
            omitted.update((hit["fact"][0], hit["fact"][2]))
    return omitted


def people_at(kg, event, date, place):
    date_pred, place_pred, _ = EVENTS[event]
    d_alias, p_alias = (
        ("dateOfBirth", "placeOfBirth") if event == "birth" else ("dateOfDeath", "placeOfDeath")
    )
    dates = kg.get(date, {})
    places = kg.get(place, {})
    candidates = set(dates.get("~" + date_pred, [])) | set(dates.get("~" + d_alias, []))
    return candidates.intersection(
        (*places.get("~" + place_pred, ()), *places.get("~" + p_alias, ()))
    )


def select(kg):
    reserved = exclude(kg)
    design = []
    for event, (dp, pp, _) in EVENTS.items():
        subjects = sorted(
            (s for s, p in kg.items() if dp in p and pp in p and s not in reserved),
            key=lambda v: digest("h11-value-probe-v1\n" + event + "\n" + v),
        )
        chosen = []
        for subject in subjects:
            props = kg[subject]
            human_fields = {
                "occupation",
                "surname",
                "givenName",
                "birthName",
                "spouse",
                "almaMater",
            }
            human_classes = {"Person", "Athlete", "Politician", "Scientist", "OfficeHolder"}
            if not (
                human_fields.intersection(props)
                or human_classes.intersection(props.get("type", ()))
            ):
                continue
            if props.get("species") and not set(props["species"]).intersection(
                {"Human", "Homo_sapiens"}
            ):
                continue
            dates = sorted(d for d in props[dp] if DATE.fullmatch(d) and d not in reserved)
            places = sorted(
                p
                for p in props[pp]
                if p
                and not p.startswith('"')
                and p in kg
                and p != subject
                and 0 < len(kg[p].get("~" + pp, ())) <= 2000
            )
            pair = next(
                ((d, p) for d in dates for p in places if people_at(kg, event, d, p) == {subject}),
                None,
            )
            if pair is None:
                continue
            d, p = pair
            chosen.append(dict(event=event, subject=subject, date=d, place=p))
            reserved.update((subject, d))
            if len(chosen) == 60:
                break
        for i, r in enumerate(chosen):
            for offset in range(1, len(chosen)):
                place = chosen[(i + offset) % len(chosen)]["place"]
                if place != r["place"] and not people_at(kg, event, r["date"], place):
                    design.append(dict(**r, alternative_place=place))
                    break
            else:
                raise ValueError("No verifiable crossed control")
    return design


def run_probe(kg, encoder, variants):
    design = select(kg)
    path = OUT / "probe-manifest.json"
    if path.exists() and json.loads(path.read_text()) != design:
        raise ValueError("Controlled object cohort changed")
    path.write_text(json.dumps(design, ensure_ascii=False, indent=2) + "\n")
    records = []
    # Only the length sets the budget. The probe evaluates selected supports, never these fillers.
    budget = [dict(source="?", relation="?", target=str(j)) for j in range(2)]
    for r in design:
        event = r["event"]
        dp, pp, verb = EVENTS[event]
        for positive in (True, False):
            place = r["place"] if positive else r["alternative_place"]
            d = r["date"].strip('"')
            name = place.replace("_", " ")
            pool = dict(
                text=f"A person {verb} on {d} in {name}.",
                candidate_ids={},
                graph=dict(
                    nodes=[
                        dict(id="f", label="person"),
                        dict(id="d", label=d),
                        dict(id="p", label=name),
                    ],
                    edges=[
                        dict(source="f", target="d", relation=verb + " on"),
                        dict(source="f", target="p", relation=verb + " in"),
                    ],
                ),
            )
            expect = {(r["subject"], dp, r["date"]), (r["subject"], pp, place)}
            arms = {}
            for arm, x in variants(pool, budget, kg, encoder).items():
                hits = x["supports"]
                arms[arm] = dict(
                    exact=positive and {tuple(h["fact"]) for h in hits} == expect,
                    joined=len(hits) == 2 and len({h["centre"] for h in hits}) == 1,
                    facts=[h["fact"] for h in hits],
                )
            records.append(dict(subject=r["subject"], event=event, positive=positive, arms=arms))
    write_jsonl(OUT / "probe-cases.jsonl", records)
