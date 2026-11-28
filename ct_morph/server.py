"""HTTP API разборщика (28.11): чтобы приложения не на Python (Лугъат для телефона на Flutter, сервер Qırım Tilim,
сайт, бот) могли спрашивать разборщик по сети. Только стандартная библиотека; ответы — JSON (UTF-8).

  python -m ct_morph.server                 # http://127.0.0.1:8765  (только с этого компьютера)
  python -m ct_morph.server --host 0.0.0.0 --port 8765   # доступ из локальной сети / с сервера

Запросы (GET, параметры в адресе; для длинного текста — POST с JSON {"text": "..."}):
  /health                       → {"ok": true, "version": ...}
  /analyze?w=китапларымдан[&top=5]  → разборы слова: лемма, корень, аффиксы, глоссы, перевод корня
  /lemma?w=китапларымдан        → {"lemma": "китап", "known": true} — для поиска в словаре по любой форме
  /lemmas?text=...              → лемма каждого слова текста с учётом соседей (контекстный выбор разбора)
  /sentence?text=...            → разбор каждого слова в предложении с учётом соседей
  /syntax?text=...              → синтаксический разбор: части предложения, вид придаточного, члены предложения
  /cyr2lat?text=...  /lat2cyr?text=...   → перевод письма

Доступ по ключу (необязательно): если задана переменная окружения CT_MORPH_API_KEY, все адреса, кроме /health,
требуют заголовок X-API-Key: <ключ> (в адресе ключ не принимается — адреса пишутся в журналы). Порт берётся из --port или PORT (Render).
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

MAX_TEXT = 20_000          # символов в одном запросе


def _version() -> str:
    try:
        from importlib.metadata import version
        return version("ct_morph")
    except Exception:
        return "dev"


def _word(w) -> dict:
    a = w.a
    return {"i": w.i, "text": w.text, "lemma": w.lemma, "pos": w.pos, "form": w.form, "case": w.case,
            "role": w.role, "detail": w.detail, "head": w.head, "unsure": w.unsure,
            "gloss": a.gloss if a else None}


def handle(path: str, q: dict) -> tuple[int, dict]:
    """Маршрут → (код, ответ). Отдельно от HTTP — чтобы проверять тестами без сервера."""
    from .analyzer import default, is_known
    text = (q.get("text") or q.get("w") or "").strip()
    if len(text) > MAX_TEXT:
        return 413, {"error": f"текст длиннее {MAX_TEXT} символов"}
    if path == "/health":
        return 200, {"ok": True, "version": _version()}
    if not text:
        return 400, {"error": "нужен параметр w или text"}
    if path == "/analyze":
        try:
            top = max(1, min(int(q.get("top") or 5), 20))
        except ValueError:
            return 400, {"error": "top — число"}
        return 200, {"word": text, "analyses": [a.as_dict() for a in default().analyze(text, top)]}
    if path == "/lemma":
        r = default().analyze(text, 1)
        return 200, {"word": text, "lemma": (r[0].lemma or r[0].root) if r else None,
                     "known": bool(r) and is_known(r[0])}
    if path in ("/sentence", "/lemmas"):
        from .sentence import analyze_sentence
        s = analyze_sentence(text)
        toks = [{"word": t.word, "lemma": (t.best.lemma or t.best.root) if t.best else None,
                 **({} if path == "/lemmas" else {"best": t.best.as_dict() if t.best else None,
                                                  "changed_by_context": t.changed})} for t in s.tokens]
        return 200, {"text": text, "tokens": toks}
    if path == "/syntax":
        from .syntax import parse_text
        out = []
        for p in parse_text(text):
            out.append({"text": p.text, "purpose": p.purpose, "structure": p.structure, "schema": p.schema,
                        "notes": p.notes, "words": [_word(w) for w in p.words],
                        "clauses": [{"kind": c.kind, "sub_type": c.sub_type, "link": c.link, "coord": c.coord,
                                     "text": c.text, "predicate": c.predicate, "subject": c.subject,
                                     "speech": c.speech, "notes": c.notes} for c in p.clauses]})
        return 200, {"sentences": out}
    if path == "/cyr2lat":
        from .cyrlat import cyr2lat
        return 200, {"text": cyr2lat(text)}
    if path == "/lat2cyr":
        from .latcyr import lat2cyr
        return 200, {"text": lat2cyr(text)}
    return 404, {"error": "нет такого адреса", "paths": ["/health", "/analyze", "/lemma", "/lemmas", "/sentence",
                                                          "/syntax", "/cyr2lat", "/lat2cyr"]}


class Handler(BaseHTTPRequestHandler):
    timeout = 30                        # медленный клиент не держит поток бесконечно

    def _send(self, code: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def _run(self, path: str, q: dict) -> None:
        key = os.environ.get("CT_MORPH_API_KEY")
        if key and path != "/health":
            given = self.headers.get("X-API-Key") or ""   # только заголовок: адрес попадает в журналы
            if not hmac.compare_digest(str(given).encode(), key.encode()):
                return self._send(401, {"error": "нужен ключ доступа (X-API-Key)"})
        try:
            self._send(*handle(path, q))
        except Exception as e:          # ошибка разбора не должна ронять сервер
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def do_GET(self):
        u = urlparse(self.path)
        self._run(u.path.rstrip("/") or "/health", {k: v[0] for k, v in parse_qs(u.query).items()})

    def do_POST(self):
        u = urlparse(self.path)
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self._send(400, {"error": "неверный Content-Length"})
        if n < 0:
            return self._send(400, {"error": "неверный Content-Length"})
        if n > MAX_TEXT * 4:
            return self._send(413, {"error": "слишком большой запрос"})
        try:
            q = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._send(400, {"error": "тело запроса — не JSON"})
        if not isinstance(q, dict):
            return self._send(400, {"error": "тело запроса — JSON-объект {\"text\": ...}"})
        self._run(u.path.rstrip("/"), {k: str(v) for k, v in q.items()})

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-API-Key")
        self.end_headers()

    def log_message(self, format, *args):  # noqa: A002
        sys.stderr.write("%s %s\n" % (self.address_string(), format % args))


def main(argv=None):
    ap = argparse.ArgumentParser(description="HTTP API разборщика ct_morph")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT") or 8765))
    a = ap.parse_args(argv)
    from .analyzer import default
    default()                           # загрузить словарь и модели до первого запроса
    print(f"ct_morph API: http://{a.host}:{a.port}/  (Ctrl+C — остановить)", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
