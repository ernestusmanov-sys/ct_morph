"""
«Ойконимы Крыма» (архив С. М. Усеинова; PDF без текстового слоя → Tesseract, build/ocr/tess_oikonimy.sh)
→ data/toponyms.tsv: название<TAB>район<TAB>нынешнее название (из «см. …»).

Статья: «Аблеш тат. (Совет.) см. Лихово ♦ аблеш ср. кртат ИЛМ Аблез» — название (с пометками тат./нем./
новый/старый, звёздочкой), район в скобках, «см.» + нынешнее название, после ромба — этимология.
Строка без «Название (…)» в начале — продолжение предыдущей статьи.
Запуск:  python build/build_toponyms.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "books" / "tess" / "oikonimy"
HEAD = re.compile(r"^\s*([А-ЯЁ][А-ЯЁа-яёъь\-*’'.\s]{1,60}?)\s*\(([^()]{0,40})\)\s*(.*)$")
QUAL = re.compile(r"\s+(тат|нем|рус|эст|болг|греч|арм|евр|нов|стар|ниж|верх)[а-я]*\.?$|\s+(новый|старый|нижний|верхний|малый|большой)$", re.I)
MODERN = re.compile(r"\bсм\.\s+([А-ЯЁ][а-яё]+(?:-[А-ЯЁа-яё][а-яё]+)?)")


def clean_name(s: str) -> str:
    s = s.replace("*", "").strip(" .,-")
    prev = None
    while prev != s:
        prev, s = s, QUAL.sub("", s).strip(" .,-")
    return re.sub(r"\s+", " ", s)


def main():
    rows, seen = [], set()
    files = sorted(f for f in SRC.glob("*.txt") if "терминов" not in f.name)
    for f in files:
        cur = None
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip() or re.fullmatch(r"\s*\d+\s*|\s*[А-ЯЁ]\s*", line):
                continue
            m = HEAD.match(line)
            if m and not m.group(1).strip().startswith(("см", "ср")):
                full = re.sub(r"\s+", " ", m.group(1).replace("*", "")).strip(" .,-")
                cur = {"name": clean_name(full), "full": full, "district": m.group(2).strip(" -"), "text": m.group(3)}
                rows.append(cur)
            elif cur:
                cur["text"] += " " + line.strip()
    out = []
    for r in rows:
        name = r["name"]
        if len(name) < 3 or not re.fullmatch(r"[А-ЯЁ][а-яёъь]+(?:[\- ][А-ЯЁа-яё][а-яёъь]+)*", name):
            continue
        mod = MODERN.search(r["text"])      # ромб ♦ распознаётся как «4», «Ф», «+» — первое «см.» и есть
        key = (r["full"], r["district"])
        if key in seen:
            continue
        seen.add(key)
        out.append(f"{name}\t{r['full']}\t{r['district']}\t{mod.group(1) if mod else ''}")
    (ROOT / "data" / "toponyms.tsv").write_text(
        "# Ойконимы Крыма (архив С. М. Усеинова, распознано Tesseract). "
        "название<TAB>полностью (с пометками)<TAB>район<TAB>нынешнее название\n" +
        "\n".join(out) + "\n", encoding="utf-8")
    print(f"страниц {len(files)}, статей {len(rows)}, названий {len(out)}, с нынешним названием "
          f"{sum(1 for o in out if o.split(chr(9))[3])}")


if __name__ == "__main__":
    sys.exit(main())
