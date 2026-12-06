"""Extract complete preregistered OPIEC articles from the released Avro corpus."""

import argparse
import gzip
import io
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

RAW = Path("data/evaluation/opiec-witness")
OUT = Path("docs/benchmarks/opiec-disjoint-witness")
MARK = re.compile(
    rb"\x02\x16MinIE-SpaTe\x02\x08Wiki\x02.Wiki_https://en.wikipedia.org/wiki\?curid=(\d+)", re.S
)


def dsa_text():
    with ZipFile(RAW / "study.zip") as archive:
        return archive.read("dsa/dsa_OPIEC_sample_labels.txt").decode()


def endpoint(tokens, canonical):
    links = {t["w_link"]["wiki_link"] for t in tokens if t.get("w_link")}
    links.discard("")
    if len(links) != 1:
        return None
    link = links.pop()
    identity = canonical.get(link, link).replace(" ", "_")
    return identity, " ".join(t["word"] for t in tokens)


def compact(row):
    if row["polarity"] != "POSITIVE" or row["modality"] != "CERTAINTY":
        return None
    if row["attribution_linked"] or row["time_linked"]:
        return None
    for side in ("subj", "rel", "obj"):
        t = row[side + "_time_linked"] or {}
        info = t.get("time_linked") or {}
        if t.get("modified_word") or any(info.get(k) for k in ("id", "all_words", "core_words")):
            return None
    canonical = row["canonical_links"] or {}
    s, o = (endpoint(row[key], canonical) for key in ("subject", "object"))
    relation = " ".join((t["lemma"] or t["word"]).lower() for t in row["relation"]).strip()
    if not s or not o or s[0] == o[0] or not relation:
        return None
    return [s[0], relation, o[0], s[1], o[1]]


def scan_selected_batch(job):
    import fastavro

    names, dsa, buckets, sentences = job
    seen = Counter()
    kept = []
    with ZipFile(RAW / "linked.zip") as archive:
        for name in names:
            blocks = fastavro.block_reader(io.BytesIO(archive.read(name)))
            for block in blocks:
                buf = block.bytes_
                markers = list(MARK.finditer(buf.getvalue()))
                seen["all_records"] += block.num_records

                def store(record):
                    uid = record["triple_id"]
                    aid = int(uid.split("_")[1])
                    if record["article_id"].rsplit("=", 1)[-1] != str(aid):
                        raise ValueError(f"Inconsistent source article {uid}")
                    if aid in dsa or aid % 251 in buckets:
                        item = [aid, uid, compact(record)]
                        if sentences and item[2]:
                            item.append(
                                " ".join(t["word"] for t in record["sentence_linked"]["tokens"])
                            )
                        kept.append(item)

                if len(markers) != block.num_records:
                    seen["fallback_blocks"] += 1
                    for record in block:
                        store(record)
                    continue
                for m in markers:
                    aid = int(m[1])
                    if aid in dsa or aid % 251 in buckets:
                        buf.seek(m.start())
                        record = fastavro.schemaless_reader(buf, block.writer_schema)
                        if not record["triple_id"].startswith(f"Wiki_{aid}_"):
                            raise ValueError("Avro offset mismatch")
                        store(record)
    return seen, kept


def scan_batch(job):
    names, dsa = job
    return scan_selected_batch((names, dsa, (31, 157), False))


def main(workers):
    dsa = {int(i) for i in re.findall(r"ID:Wiki_(\d+)_", dsa_text())}
    with ZipFile(RAW / "linked.zip") as archive:
        names = sorted(n for n in archive.namelist() if n.endswith(".avro"))
    totals = Counter()
    path = RAW / "sample.jsonl.gz"
    tmp = path.with_suffix(".tmp")
    with ProcessPoolExecutor(workers) as executor, gzip.open(tmp, "wt", encoding="utf-8") as out:
        for counts, rows in executor.map(
            scan_batch, ((names[i : i + 64], dsa) for i in range(0, len(names), 64))
        ):
            totals.update(counts)
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            totals["sample_records"] += len(rows)
    tmp.replace(path)
    totals["avro_files"] = len(names)
    (OUT / "extraction.json").write_text(json.dumps(totals, indent=2) + "\n")
    print(dict(totals))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=6)
    main(cli.parse_args().workers)
