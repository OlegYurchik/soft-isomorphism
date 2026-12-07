"""Loopback-only human review of the frozen, blinded FactKG evidence pairs."""

import argparse
import csv
import fcntl
import hmac
import io
import json
import os
import secrets
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from string import Template
from tempfile import NamedTemporaryFile
from urllib.parse import parse_qs, urlsplit

from factkg_h11_semantic_proof import OUT, digest, human_score, inputs, tsv, validate_result

PACKET = OUT / "local-vs-words-review.tsv"
STATE = Path("data/evaluation/h11-independent-human/primary-review.tsv")
TEMPLATE = Path(__file__).with_name("templates") / "factkg_h11_review.html"
REASON = "decisive_clause_or_gap"
LABELS = {"S": "Подтверждает всё", "I": "Недостаточно фактов", "U": "Неоднозначно"}


def export(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=rows[0].keys(),
        delimiter="\t",
        quoting=csv.QUOTE_ALL,
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


class Review:
    def __init__(self, path):
        self.path = path
        self.packet = tsv(PACKET)
        groups_by_claim = {}
        for idx, r in enumerate(self.packet):
            groups_by_claim.setdefault(r["claim"], []).append(idx)
        self.groups = list(groups_by_claim.values())
        if len(self.groups) != 22 or any(len(group) != 2 for group in self.groups):
            raise ValueError("Unexpected blinded packet")

    def load(self):
        rows = tsv(self.path) if self.path.exists() else self.packet
        if len(rows) != len(self.packet):
            raise ValueError("Invalid saved review")
        for r, original in zip(rows, self.packet, strict=True):
            if any(r[k] != original[k] for k in ("key", "claim", "evidence")):
                raise ValueError("Invalid saved evidence")
            if r["label"] or r[REASON]:
                validate_result({"label": r["label"], "reason": r[REASON]})
        return [r.copy() for r in rows]

    def card(self, rows, n):
        if not 1 <= n <= len(self.groups):
            raise ValueError("Неизвестный номер карточки")
        return [rows[i] for i in self.groups[n - 1]]

    def next(self, rows):
        return next(
            (
                n
                for n in range(1, len(self.groups) + 1)
                if any(not r["label"] for r in self.card(rows, n))
            ),
            1,
        )

    @staticmethod
    def version(card):
        return digest(json.dumps(card, ensure_ascii=False, sort_keys=True))

    def save(self, n, version, answers):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            rows = self.load()
            card = self.card(rows, n)
            if version != self.version(card):
                raise ValueError(
                    "Оценки этой карточки уже изменились. Обнови страницу перед повторной записью."
                )
            for row, (label, reason) in zip(card, answers, strict=True):
                if label not in LABELS or not reason.strip():
                    raise ValueError("Для каждого набора нужны оценка и основание.")
                row.update(label=label, decisive_clause_or_gap=reason.strip())
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=self.path.parent, delete=False
            ) as tmp:
                try:
                    tmp.write(export(rows))
                    tmp.flush()
                    os.fsync(tmp.fileno())
                    tmp.close()
                    os.replace(tmp.name, self.path)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
            return rows


def evidence_panel(row, side):
    facts = json.loads(row["evidence"])
    trs = "".join(
        "<tr>" + "".join(f"<td>{escape(v)}</td>" for v in fact) + "</tr>" for fact in facts
    )
    options = "".join(
        f'<label class="option"><input type="radio" name="label_{side}" value="{code}" required'
        + (" checked" if row["label"] == code else "")
        + f"> <b>{code}</b> {name}</label>"
        for code, name in LABELS.items()
    )
    return f"""<fieldset><legend>Набор {side}</legend>
    <table><thead><tr><th>Субъект</th><th>Связь</th><th>Объект / значение</th></tr>
    </thead><tbody lang="en">{trs}</tbody></table>
    {options}<label class="reason">Решающее условие или пробел
    <textarea name="reason_{side}" required maxlength="2000">{escape(row[REASON])}</textarea>
    </label></fieldset>"""


def serve(review, port):
    template = Template(TEMPLATE.read_text())
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def parse_request(self):
            if not super().parse_request():
                return False
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.send_error(400)
                return False
            return True

        def send(self, body, mime="text/html; charset=utf-8", status=200):
            payload = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            path = urlsplit(self.path)
            if path.path not in ("/", "/export.tsv"):
                self.send_error(404)
                return
            rows = review.load()
            if path.path == "/export.tsv":
                self.send(export(rows), "text/tab-separated-values; charset=utf-8")
                return
            params = parse_qs(path.query)
            try:
                n = int(params.get("n", [review.next(rows)])[0])
                card = review.card(rows, n)
            except ValueError:
                self.send_error(400)
                return
            done = sum(bool(r["label"]) for r in rows)
            note = (
                "Все оценки сохранены."
                if done == len(rows)
                else "Обе оценки сохранены."
                if "saved" in params
                else ""
            )
            options = "".join(
                f'<option value="{i}"'
                + (" selected" if i == n else "")
                + ">"
                + str(i)
                + (" · готово" if all(r["label"] for r in review.card(rows, i)) else "")
                + "</option>"
                for i in range(1, len(review.groups) + 1)
            )
            self.send(
                template.substitute(
                    done=done,
                    total=len(rows),
                    count=len(review.groups),
                    number=n,
                    options=options,
                    notice=f'<p class="notice" role="status">{note}</p>' if note else "",
                    claim=escape(card[0]["claim"]),
                    version=review.version(card),
                    token=token,
                    sets="".join(evidence_panel(r, s) for r, s in zip(card, "AB", strict=True)),
                )
            )

        def do_POST(self):
            if self.path != "/save":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("Некорректный размер формы.")
                fields = parse_qs(
                    self.rfile.read(size).decode(), keep_blank_values=True, max_num_fields=10
                )
                if not hmac.compare_digest(fields["token"][0], token):
                    raise ValueError("После перезапуска формы обнови страницу.")
                n = int(fields["n"][0])
                rows = review.save(
                    n,
                    fields["version"][0],
                    [(fields[f"label_{s}"][0], fields[f"reason_{s}"][0]) for s in "AB"],
                )
            except (KeyError, ValueError) as err:
                self.send(f'<p>{escape(str(err))}</p><a href="/">Открыть форму</a>', status=400)
                return
            self.send_response(303)
            self.send_header("Location", f"/?n={review.next(rows)}&saved=1")
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8766)
    cli.add_argument("--state", type=Path, default=STATE)
    cli.add_argument("--score", action="store_true")
    args = cli.parse_args()
    if args.score:
        pool, links, local = inputs()
        print(
            json.dumps(
                human_score(args.state if args.state.exists() else PACKET, pool, links, local)[
                    "words"
                ],
                indent=2,
            )
        )
    else:
        serve(Review(args.state), args.port)
