"""
Какие слова теряют узкую гласную второго слога перед аффиксом на гласную (бурун → бурну, вакъыт → вакъты),
а какие нет (къуюн → ?). Учебник Меметова и Аджимуратовой («Земаневий къырымтатар тили. Фонетика», КФУ 2020,
с. 60): в двусложных словах — названиях частей тела и арабских заимствованиях — выпадение обязательно.

Решение по корпусу (data/corpus.tsv): для двусложного имени с узкой гласной (ы, и, у, ю) во втором слоге
считаются слова корпуса «основа без гласной + гласная» (бурн-у…) и «полная основа + гласная» (бурун-у…).
Перевес вдвое и не меньше 3 употреблений — решение; слова из учебника — всегда «выпадает».

Выход: data/syncope.json — {корень (внутренняя запись): true | false}. Анализатор (analyzer.py):
true — выпадение без штрафа, а полная основа перед гласной — со штрафом; false — выпадение со штрафом выше.
Запуск:  python build/syncope.py
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph.orth import VOWELS, to_internal, to_surface  # noqa: E402

BOOK = """бенъиз бурун къоюн къарын гонъюль боюн кокюс огъул къайын фикир акъыл сабыр вакъыт омюр ресим ариф
агъыз сыныф багъыр илим исим ауз
девир шекиль""".split()   # девир, шекиль — монография Меметова 2013, с. 251 (24.11)
NARROW = set("ыиую")
# корпус обманывает: «основа без гласной» — другое слово (айыр → айры «отдельный», форум → формы)
EXCLUDE = set("айыр айин мартин парик форум битик корюк корюм месит сююр".split())
# в корпусе живы обе формы, а «Правопис» 2025 (§38) даёт выпадение: къабри/къабири 25/65, метни/метини 16/29,
# бейти/бейити 3/9 — не решаем ни «выпадает», ни «не выпадает» (обычный штраф, обе формы разбираются). 23.11
BOTH = set("къабир метин бейит эмир".split())   # эмир: КРУ 2017 «эмир (эмри)» приказ; эмири 278 / эмри 116 — омоним «эмир» (титул). 27.11


def candidates(lexicon):
    for e in lexicon:
        r = e["root"]
        if e["cat"] != "N" or len(r) < 4 or r[-1] in VOWELS or r[-2] not in NARROW or r[-3] in VOWELS:
            continue        # r[-3] — гласная: саип, реис (выпадать нечему)
        if sum(c in VOWELS for c in r) != 2:
            continue
        yield e["lemma"], r


def main():
    lexicon = json.load(open(ROOT / "data" / "lexicon.json", encoding="utf-8"))
    corpus = collections.Counter()
    for line in open(ROOT / "data" / "corpus.tsv", encoding="utf-8"):
        w, n = line.rstrip("\n").split("\t")
        corpus[to_internal(w)] += int(n)
    # точные формы: основа + аффикс принадлежности на гласную (+ падеж) — бурну, бурнум, бурнунда, бурнуны…
    ends = set()
    for v in "ыиую":
        for tail in ("", "м", "нъ", "мыз", "миз", "муз", "мюз", "нъыз", "нъиз", "нда", "нде", "ндан", "нден",
                     "ны", "ни", "на", "не", "нынъ", "нинъ"):
            ends.add(v + tail)

    def count(stem):
        return sum(corpus.get(stem + t, 0) for t in ends)

    out, book = {}, {to_internal(w) for w in BOOK}
    stats = collections.Counter()
    from ct_morph.analyzer import Analyzer
    an = Analyzer()
    inflected = {e["root"] for es in an.lex.values() for e in es if e.get("inflected")}
    verbs = {e["root"] for es in an.lex.values() for e in es if e["cat"] == "V"}
    for lemma, r in candidates(lexicon):
        if (r in inflected or to_surface(r) in EXCLUDE) and r not in book:
            continue
        # «кечит → кечти» совпадает с прошедшим временем глагола кеч-ти: такие слова корпус не различит
        if r[-1] in "тд" and verbs & {r[:-2], r[:-2] + "ь"} and r not in book:
            continue
        if to_surface(r) in BOTH:
            stats["обе формы"] += 1
            continue
        syn, full = count(r[:-2] + r[-1]), count(r)
        if r in book:
            out[r] = True
            stats["учебник"] += 1
        elif syn >= 3 and syn >= 2 * full:
            out[r] = True
            stats["выпадает (корпус)"] += 1
        elif full >= 3 and full >= 2 * syn:
            out[r] = False
            stats["не выпадает (корпус)"] += 1
    for r in book:
        out.setdefault(r, True)
    json.dump(out, open(ROOT / "data" / "syncope.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(dict(stats), "всего", len(out))


if __name__ == "__main__":
    main()
