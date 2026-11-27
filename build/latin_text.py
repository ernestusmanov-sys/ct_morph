"""Текстовый слой PDF на крымскотатарской латинице → кириллица → data/raw/books/latin/<книга>.txt.

Раньше латиница в корпус не попадала совсем (orth.words берёт только кириллицу), а это ~0,5 млн слов:
Шамиль Алядин, «Günsel», уроки Сейрана оджа (lat), «Бир заманда бар экен», сказки, учебник 6 кл. и др.
(решение владельца 23.11: брать и латиницу).

Как отбирается текст (по кускам ~8 предложений):
* в куске ≥ 85% латинских слов и их ≥ 15 (смешанные русские/кириллические страницы — не здесь);
* не турецкий: доля турецких форм (merge_latin.TR_FORM) ≤ 2,5%;
* после перевода в кириллицу (ct_morph.latcyr) анализатор знает ≥ 60% слов (азербайджанский, древнекыпчакский,
  немецкий словарь и мусор отсеиваются; дальше build/corpus.py ещё раз отбирает предложения с порогом 75%).
Одинаковые куски из разных файлов (дубли книг 3629=3528 и т. п.) берутся один раз.
«Günsel» набран сломанным шрифтом (² = ı, ⁿ = ü, ≡ = ğ, ■ = ş, ± = ñ, τ = ç, ÷ = ö) — чиним до перевода.

python build/latin_text.py [--dry]
"""
from __future__ import annotations

import hashlib
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "build" / "ocr"))
from ct_morph.analyzer import default, is_known  # noqa: E402
from ct_morph.latcyr import lat2cyr  # noqa: E402
from merge_latin import TR_FORM  # noqa: E402

BOOKS = ROOT / "data" / "raw" / "books"
CT_TEXT = Path("D:/Claude/ct_mt/sources/text")
OUT = BOOKS / "latin"
LAT_W = re.compile(r"[A-Za-zÇĞİIÑÖŞÜÂçğıñöşüâ]+(?:['’][a-zçğıñöşüâ]+)?")
CYR_W = re.compile(r"[А-Яа-яЁё]{2,}")
CYR_OUT = re.compile(r"[а-яё]+")
BROKEN = str.maketrans({"²": "ı", "ⁿ": "ü", "≡": "ğ", "■": "ş", "±": "ñ", "τ": "ç", "÷": "ö", "û": "–", "Æ": "'", "▌": "İ", "ô": "«"})
MIN_LAT, LAT_SHARE, TR_MAX, KNOWN = 15, 0.85, 0.025, 0.60
CHUNK = 8
Q_MIN = 0.03          # в настоящей КТ-латинице q/ñ есть в 8–20% слов; меньше — турецкий алфавит
DOTS = re.compile(r"\.{5,}")

_AN = default()


@lru_cache(maxsize=1_000_000)
def known(w: str) -> bool:
    a = _AN.analyze(w, 1)
    return bool(a) and is_known(a[0])


def chunks(text: str):
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    sents = re.split(r"(?<=[.!?…])\s+", re.sub(r"\s*\n\s*", " ", text))
    for i in range(0, len(sents), CHUNK):
        yield " ".join(sents[i:i + CHUNK])


def judge(chunk: str):
    """→ (кириллица | None, причина)."""
    lat = LAT_W.findall(chunk)
    cyr = CYR_W.findall(chunk)
    if len(lat) < MIN_LAT or len(lat) / (len(lat) + len(cyr)) < LAT_SHARE:
        return None, "не латиница"
    low = [w.lower() for w in lat]
    if sum(bool(TR_FORM.search(w)) for w in low) / len(low) > TR_MAX:
        return None, "турецкий"
    if DOTS.search(chunk):
        return None, "незнакомо"   # оглавление
    cy = lat2cyr(chunk)
    # КТ, набранный турецким алфавитом (без q/ñ: kuş, olganı, sizin — сказки 3402): починка к/г/н по словарю
    # (merge_latin.repair) пробовалась 23.11 — остаются сон/чукур, появляются окълунын; неверное написание
    # корпусу вреднее, чем нехватка 59 тыс. слов, — такие куски не берём.
    if sum(1 for w in low if "q" in w or "ñ" in w) / len(low) < Q_MIN:
        return None, "тур. алфавит"
    ws = [w for w in CYR_OUT.findall(cy.lower()) if len(w) > 2]
    if len(ws) < 10 or sum(map(known, ws)) / len(ws) < KNOWN:
        return None, "незнакомо"
    return cy, "ok"


def sources():
    skip = {"crhwiki_cyr.txt"}   # уже переведена build/crhwiki.py (ct_mt)
    for f in sorted(CT_TEXT.glob("*.txt")) + sorted(BOOKS.glob("*.txt")) + sorted(BOOKS.glob("*/*.txt")):
        if f.name in skip or f.parent.name in ("latin", "tess"):   # tess/ — латиница уже в merge_latin
            continue
        yield f


def main(dry: bool):
    seen: set[str] = set()
    total = {"ok": 0, "не латиница": 0, "турецкий": 0, "тур. алфавит": 0, "незнакомо": 0, "дубль": 0}
    words_out = 0
    report = []
    if not dry:
        OUT.mkdir(exist_ok=True)
    for f in sources():
        t = open(f, encoding="utf-8", errors="replace").read()
        if len(LAT_W.findall(t)) < 300:
            continue
        if t.count("²") > 50:
            t = t.translate(BROKEN)
        kept, stat = [], {"ok": 0, "турецкий": 0, "тур. алфавит": 0, "незнакомо": 0}
        for ch in chunks(t):
            cy, why = judge(ch)
            if cy is None:
                total[why] += 1
                if why in stat:
                    stat[why] += 1
                continue
            h = hashlib.md5(re.sub(r"\W+", "", cy.lower()).encode()).hexdigest()
            if h in seen:
                total["дубль"] += 1
                continue
            seen.add(h)
            kept.append(cy)
            stat["ok"] += 1
            total["ok"] += 1
        if kept:
            n = sum(len(CYR_OUT.findall(k.lower())) for k in kept)
            words_out += n
            report.append((n, f.name, stat))
            if not dry:
                (OUT / f.name).write_text("\n".join(kept) + "\n", encoding="utf-8")
    report.sort(reverse=True)
    for n, name, stat in report:
        print(f"{n:8d}  {name}  {stat}")
    print("куски:", total, " слов в кириллице:", words_out)
    # результаты, у которых больше нет исходника (источник исключён: speak.tatar — казахский и т. п., 27.11),
    # иначе они остаются в корпусе
    if not dry:
        names = {f.name for f in sources()}
        for p in OUT.glob("*.txt"):
            if p.name not in names:
                p.unlink()
                print("удалён устаревший:", p.name)


if __name__ == "__main__":
    main("--dry" in sys.argv)
