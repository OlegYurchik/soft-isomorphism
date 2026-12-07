"""Enumerate the seven published 'text more specific' cases in the fixed Light snapshot."""

import json
import pickle
import re
from zipfile import ZipFile

from factkg_h11_type_sample import KG
from opiec_missing_inputs import OUT, WORK
from opiec_singleton_inputs import OUT as PREVIOUS
from opiec_witness_experiment import load_articles, published
from opiec_witness_extract import RAW

# Additional named places or works required to interpret the seven audited extractions.
ANCHORS = {
    "Sonnefeld": ["Coburg_(district)", "Bavaria"],
    "Biloli": ["Nanded_district"],
    "Nunatak_Gongamur": ["Teimo"],
}
SCHEMA = {
    "type",
    "settlementType",
    "governmentType",
    "genre",
    "series",
    "seriesLink",
    "show",
    "televisionSeries",
    "format",
    "country",
    "state",
    "district",
    "locationCountry",
    "municipality",
    "isPartOf",
    "administrativeDistrict",
    "subdivisionName",
    "partOf",
    "previousWork",
    "subsequentWork",
    "debut",
    "albumType",
    "recorded",
    "artist",
    "creator",
}


def main():
    human = published()
    _, targets = load_articles()
    rows = [json.loads(line) for line in (PREVIOUS / "external.jsonl").read_text().splitlines()]
    with ZipFile(RAW / "study.zip") as archive:
        blocks = archive.read("dsa/dsa_OPIEC_sample_labels_full.txt").decode().split("\n\n")
    sentences = {
        m[1]: b.splitlines()[0].removeprefix("Sentence: ")
        for b in blocks
        if (m := re.search(r"ID:(Wiki_\d+_\d+_\d+)", b))
    }
    with KG.open("rb") as f:
        graph = pickle.load(f)
    cases = []
    raw_subjects = {}
    for row in rows:
        answer = row["results"]["fr"]
        if not answer or human[row["id"]].get(tuple(answer[0])) != 2:
            continue
        uid = row["id"]
        h, role, t, _, _ = targets[uid]
        nodes = [h, t, *ANCHORS.get(h, [])]
        first = graph.get(h, {})
        raw_subjects[h] = {p: sorted(vs) for p, vs in sorted(first.items())}
        # Review every incident property and value at the subject. Also inspect every incident
        # edge at named anchors and every immediate neighbor of the subject for relevant links.
        neighbors = {v for vs in first.values() for v in vs if not v.startswith('"')}
        review = {}
        for node in sorted(set(nodes) | neighbors):
            adjacent = graph.get(node, {})
            info = {}
            for p, vs in sorted(adjacent.items()):
                named = set(nodes).intersection(vs)
                if node == h:
                    info[p] = sorted(vs)
                elif named:
                    info[p] = sorted(named)
                if node in nodes and not p.startswith("~") and p in SCHEMA:
                    info[p] = sorted(vs)
            review[node] = info
        case = dict(
            id=uid,
            subject=h,
            role=role,
            object=t,
            sentence=sentences[uid],
            seed=answer[0],
            context_label=2,
            inspected_nodes=len(review),
            incident_counts={
                node: {p: len(v) for p, v in sorted(graph.get(node, {}).items())}
                for node in sorted(set(nodes))
            },
            facts=review,
        )
        cases.append(case)
    if len(cases) != 7:
        raise ValueError(f"Expected seven author-labeled cases, found {len(cases)}")
    annotations = {r["id"]: r for r in json.loads((OUT / "seven.json").read_text())}
    if set(annotations) != {case["id"] for case in cases}:
        raise ValueError("The audit must include exactly the seven published selections")
    for case in cases:
        assessment = annotations[case["id"]]
        if assessment["seed"] != case["seed"] or assessment["role"] != case["role"]:
            raise ValueError(f"Audit target mismatch at {case['id']}")
        for h, p, t in [assessment["seed"], *assessment["additional_evidence"]]:
            if t not in case["facts"].get(h, {}).get(p, ()):
                raise ValueError(f"Evidence missing in the snapshot: {(h, p, t)}")
    WORK.mkdir(exist_ok=True, parents=True)
    (WORK / "audit-neighborhoods.json").write_text(json.dumps(cases, ensure_ascii=False))
    (OUT / "audit-subjects.json").write_text(
        json.dumps(raw_subjects, ensure_ascii=False, indent=2) + "\n"
    )
    for c in cases:
        print(
            c["subject"],
            c["inspected_nodes"],
            {
                p: (len(vs), vs[:8])
                for p, vs in c["facts"][c["subject"]].items()
                if p.startswith("~")
            },
        )


if __name__ == "__main__":
    main()
