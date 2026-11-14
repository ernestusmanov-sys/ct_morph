"""Буквенные тройки надёжных слов → data/trigrams.json (проверка правдоподобия незнакомых слов).

Источники: слова data/corpus.tsv с частотой ≥ MINFREQ, которые анализатор разобрал по словарю, и все леммы
словаря (data/lexicon.json). Тройки — с границами слова (^ и $). Тройки, которой нет ни в одном надёжном слове,
в нормальном крымскотатарском слове почти не бывает: «къарьпш» (пш$), «манасьшда» (сьш), «эншгмеди» (ншг) —
следы ошибок распознавания. Частота сама по себе мусор не отделяет: «арасьшда» (OCR вместо «арасында») в корпусе
41 раз, настоящее «мемнун» — 21.

python build/build_trigrams.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph.analyzer import DATA, default  # noqa: E402

MINFREQ = 3
WORD = re.compile(r"^[а-яёъь]+(?:-[а-яёъь]+)*$")


def add(cnt: Counter, w: str, f: int) -> None:
    s = "^" + w + "$"
    for i in range(len(s) - 2):
        cnt[s[i:i + 3]] += f


an = default()
cnt: Counter = Counter()
for ln in (DATA / "corpus.tsv").open(encoding="utf-8"):
    p = ln.rstrip("\n").split("\t")
    if len(p) < 2 or not p[1].isdigit() or int(p[1]) < MINFREQ or not WORD.match(p[0]):
        continue
    a = an.analyze(p[0], 1)
    if a and a[0].lemma is not None:
        add(cnt, p[0], int(p[1]))
for e in json.load((DATA / "lexicon.json").open(encoding="utf-8")):
    w = (e.get("lemma") or "").lower()
    if WORD.match(w):
        add(cnt, w, 1)
json.dump(dict(sorted(cnt.items())), (DATA / "trigrams.json").open("w", encoding="utf-8"), ensure_ascii=False)
print(len(cnt), "троек →", DATA / "trigrams.json")
