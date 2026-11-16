"""
Первое значение каждого слова по крымскотатарско-русским словарям (phase0/parsed/krt-rus: 2017 → 2017-prev → 2012)
→ data/first_sense.json: лемма → список омонимов, у каждого — переводы его первого значения (первое значение с
переводами) и пометка, основное ли это значение (без «разг./диал./устар./перен./груб./прост.»).

Зачем: выбор слова (ct_morph/corpus_choice.py) — брать слово, у которого нужный смысл стоит ПЕРВЫМ (татлы —
1. сладкий, «вкусный» только у татлы2 с пометкой разг. → лезетли). Слитый список значений Qırım Tilim для этого
не годится: его первая строка — не первое значение статьи.

  python build/first_sense.py [путь к phase0/parsed/krt-rus]
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PHASE0_KRT_RUS", r"D:\новая темка\phase0\parsed\krt-rus"))
EDITIONS = ["2017", "2017-prev", "2012"]
MINOR = ("разг", "диал", "устар", "перен", "груб", "прост", "ирон", "шутл", "бран", "обл")


def entries(o):
    if isinstance(o, dict):
        if "headword_raw" in o:
            yield o
        for v in o.values():
            yield from entries(v)
    elif isinstance(o, list):
        for v in o:
            yield from entries(v)


def clean(t: str) -> str:
    t = re.sub(r"^\s*(\d+\s+|[а-д]\)\s*)", "", t)          # «3 ага», «а) эй»
    return re.sub(r"\s+", " ", t).strip(" .,;")


def main():
    out: dict[str, list[dict]] = {}
    for ed in EDITIONS:
        seen_here: dict[str, list[dict]] = {}
        for f in sorted(glob.glob(str(SRC / ed / "*.json"))):
            for e in entries(json.load(open(f, encoding="utf-8"))):
                h = e.get("headword")
                lemma = (h.get("lemma") if isinstance(h, dict) else None) or re.sub(r"\d+$", "", e["headword_raw"].strip())
                lemma = lemma.strip().lower()
                if not lemma or lemma in out:                    # старшее издание уже дало это слово
                    continue
                for s in e.get("senses") or []:
                    tr = [clean(x) for x in s.get("translations") or [] if clean(x)]
                    if not tr:
                        continue
                    labels = " ".join(s.get("labels") or []).lower() + " " + e.get("body_raw", "")[:12].lower()
                    minor = any(labels.strip().startswith(m) or f" {m}" in " " + " ".join(s.get("labels") or []).lower()
                                for m in MINOR)
                    seen_here.setdefault(lemma, []).append({"tr": tr, "main": not minor, "src": ed})
                    break                                         # только первое значение с переводами
        for k, v in seen_here.items():
            out.setdefault(k, v)
    # обратное направление: русское слово → КТ слова первого значения (рус.-КТ словари 2015 → 2008-2014)
    ru_out: dict[str, list[str]] = {}
    rk = SRC.parent / "rus-krt"
    for ed in ("2015", "2008-2014"):
        here: dict[str, list[str]] = {}
        for f in sorted(glob.glob(str(rk / ed / "*.json"))):
            for e in entries(json.load(open(f, encoding="utf-8"))):
                h = e.get("headword")
                lemma = ((h.get("lemma") if isinstance(h, dict) else None) or e["headword_raw"]).strip().lower()
                lemma = re.sub(r"\d+$", "", lemma).replace("ё", "е")
                if not lemma or lemma in ru_out:
                    continue
                for s in e.get("senses") or []:
                    tr = [re.sub(r"\([^)]*\)", "", t.get("text", "") if isinstance(t, dict) else t).strip(" .,;")
                          for t in s.get("translations") or []]
                    tr = [t.lower() for t in tr if t]
                    if not tr:
                        continue
                    if not any(l.lower().startswith(MINOR) for l in s.get("labels") or []):
                        here.setdefault(lemma, []).extend(x for x in tr if x not in here.get(lemma, []))
                    break
        for k, v in here.items():
            ru_out.setdefault(k, v)
    p = ROOT / "data" / "first_sense.json"
    json.dump({"kt": out, "ru": ru_out}, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=0, sort_keys=True)
    print(f"КТ-рус: {len(out)} слов, рус-КТ: {len(ru_out)} слов → {p}")
    for w in ("мороз", "сила", "печать", "дорогой", "усы", "сесть"):
        print(" ", w, ru_out.get(w))
    for w in ("татлы", "лезетли", "агъа", "эв", "урба", "отурмакъ", "аят"):
        print(" ", w, out.get(w))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
