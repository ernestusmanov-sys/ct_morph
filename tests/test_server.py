"""HTTP API разборщика (ct_morph/server.py, 28.11): маршруты без запуска сервера + один живой запрос."""
import json
import threading
import urllib.request
from urllib.parse import quote
from http.server import ThreadingHTTPServer

from ct_morph.server import Handler, handle


def test_lemma_any_form():
    code, r = handle("/lemma", {"w": "китапларымдан"})
    assert code == 200 and r["lemma"] == "китап" and r["known"]


def test_analyze_and_errors():
    code, r = handle("/analyze", {"w": "кетем", "top": "3"})
    assert code == 200 and r["analyses"] and len(r["analyses"]) <= 3
    assert handle("/analyze", {})[0] == 400
    assert handle("/nope", {"w": "x"})[0] == 404
    assert handle("/lemma", {"w": "а" * 30_000})[0] == 413


def test_syntax_and_translit():
    code, r = handle("/syntax", {"text": "Эгер ягъмур ягъса, биз эвде отурырмыз."})
    roles = {w["text"]: w["role"] for w in r["sentences"][0]["words"]}
    assert code == 200 and roles["биз"] == "муптеда" and roles["отурырмыз"] == "хабер"
    assert handle("/cyr2lat", {"text": "Бугунь ава гузель."})[1]["text"] == "Bugün ava güzel."
    assert handle("/lemmas", {"text": "Мен китап окъуйым."})[1]["tokens"][1]["lemma"] == "китап"


def test_live_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_address[1]
        r = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/lemma?w=" + quote("эвлерде")).read())
        assert r["lemma"] == "эв"
        req = urllib.request.Request(f"http://127.0.0.1:{port}/syntax", data=json.dumps({"text": "Мен кетем."}).encode(),
                                     headers={"Content-Type": "application/json"})
        assert json.loads(urllib.request.urlopen(req).read())["sentences"]
    finally:
        srv.shutdown()


def test_bad_post_rejected():
    import http.client
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_address[1]
        for body, length in ((b"[1, 2]", None), (b"", "-5"), (b"", "abc")):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            c.putrequest("POST", "/syntax")
            c.putheader("Content-Length", length or str(len(body)))
            c.endheaders()
            c.send(body)
            assert c.getresponse().status == 400
            c.close()
        assert handle("/analyze", {"w": "кетем", "top": "x"})[0] == 400
    finally:
        srv.shutdown()
