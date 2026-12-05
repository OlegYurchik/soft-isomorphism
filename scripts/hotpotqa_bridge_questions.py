"""One fixed question decomposition per item, shared by the semantic arms."""

import hashlib
import json
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

from factkg_e1_pilot import call_model
from hotpotqa_evidence_slots import literal_mentions
from hotpotqa_graph_aware_extract import grouped_paragraphs
from hotpotqa_graph_pilot import append_jsonl, auth_key, read_jsonl

PROMPT = (
    "Decompose a multi-hop question into two short evidence-search questions. "
    "One article title is given. The field anchor should ask what must be verified "
    "in that article. The field other should ask what must be verified in the other article. "
    "In other, refer to the unknown intermediary by its type (e.g. this company). "
    "Preserve dates and distinctive clues. Do not guess missing names or answers. "
    'Return exactly {"anchor":"...","other":"..."}.'
)


def decompose(args, examples):
    path = args.out_dir / "decomposition.jsonl"
    cached = {r["key"]: r for r in read_jsonl(path)}
    keys, missing = {}, {}
    for e in examples:
        title = literal_mentions(e.question, grouped_paragraphs(e))[0][3]
        user = json.dumps(dict(question=e.question, article=title), ensure_ascii=False)
        key = hashlib.sha256(json.dumps([args.model, PROMPT, user, 192]).encode()).hexdigest()
        keys[e.id] = key
        if key not in cached:
            missing[key] = (e, user)
    if missing and not args.fetch:
        raise ValueError(f"{len(missing)} absent decompositions, use --fetch")
    if missing:
        token = auth_key(args)

        def ask(key):
            e, user = missing[key]
            for attempt in range(3):
                try:
                    raw, usage, seconds = call_model(
                        args.server_url,
                        PROMPT,
                        user,
                        192,
                        model=args.model,
                        api_key=token,
                        json_mode="object",
                        timeout=args.request_timeout,
                    )
                    break
                except (ConnectionError, TimeoutError, urllib.error.URLError) as exc:
                    if attempt == 2 or (
                        isinstance(exc, urllib.error.HTTPError)
                        and exc.code < 500
                        and exc.code != 429
                    ):
                        raise
                    time.sleep(2**attempt)
            try:
                pair = json.loads(raw)
                if not all(
                    isinstance(pair[k], str) and pair[k].strip() for k in ("anchor", "other")
                ):
                    raise ValueError("Empty subquestion")
                valid = True
            except (KeyError, ValueError, TypeError):
                pair = {"anchor": e.question, "other": e.question}
                valid = False
            return dict(
                id=e.id, key=key, pair=pair, valid=valid, raw=raw, usage=usage, seconds=seconds
            )

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            jobs = [executor.submit(ask, k) for k in missing]
            try:
                for future in as_completed(jobs):
                    row = future.result()
                    append_jsonl(path, row)
                    cached[row["key"]] = row
            finally:
                for future in jobs:
                    future.cancel()
    return {qid: cached[k] for qid, k in keys.items()}
