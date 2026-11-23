"""Сверка разборщика с примерами «Правопису кримськотатарської мови» (2025), §1–12 (гармония, аффиксы, элизия,
сужение) и §35–41 (конечные согласные, узкие гласные, согласные в заимствованиях, удвоение).

Примеры в «Правописе» на латинице: переводим в кириллицу (ct_morph.latcyr) и разбираем. Печатаются слова, которых
разборщик не знает, — их надо смотреть вручную (опечатка OCR, редкое слово или пробел в грамматике/словаре).
Результат: eval/local/pravopis/check.tsv (слово лат., кириллица, параграф, разбор, знает ли).

python eval/pravopis_check.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph.analyzer import default, is_known  # noqa: E402
from ct_morph.latcyr import lat2cyr  # noqa: E402

SRC = ROOT / "data" / "raw" / "ref" / "pravopis_2025_ua.txt"
OUT = ROOT / "eval" / "local" / "pravopis"
PARAS = set(range(1, 13)) | set(range(35, 42))
SEC = re.compile(r"^§\s*(\d+)\.")
# слово КТ-латиницы: хотя бы одна буква, которой нет в украинском/английском обиходе, или длинное латинское слово
LAT = re.compile(r"(?<![\w-])[a-zçğıñöşüâ]{3,}(?:-[a-zçğıñöşüâ]+)?(?![\w])")
STOP = {"the", "and", "for", "with"}


def main():
    an = default()
    para = None
    seen: dict[str, int] = {}
    for line in open(SRC, encoding="utf-8"):
        m = SEC.match(line.strip())
        if m:
            para = int(m.group(1))
        if para not in PARAS:
            continue
        for w in LAT.findall(line.lower()):
            if w not in STOP and w not in seen:
                seen[w] = para
    OUT.mkdir(parents=True, exist_ok=True)
    unknown = []
    with open(OUT / "check.tsv", "w", encoding="utf-8") as f:
        f.write("lat\tcyr\tpara\tparse\tknown\n")
        for w, p in seen.items():
            cy = lat2cyr(w)
            a = an.analyze(cy, 1)
            ok = bool(a) and is_known(a[0])
            parse = " + ".join(f"{s.text}:{s.gloss}" for s in a[0].segments) if a else ""
            f.write(f"{w}\t{cy}\t{p}\t{parse}\t{int(ok)}\n")
            if not ok:
                unknown.append((p, w, cy))
    print(f"слов {len(seen)}, незнакомых {len(unknown)}")
    for p, w, cy in sorted(unknown):
        print(f"§{p}\t{w}\t{cy}")


if __name__ == "__main__":
    main()
