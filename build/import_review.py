"""
Правки филолога из таблицы вычитки (xlsx: «Русский текст», «Перевод ИИ…», «Правка филолога», «Оценка»,
«Комментарий») → данные для дообучения переводчика.

  data/reviewed.json — [{ru, ai, fixed, rating, comment, source}] — проверенные пары РУ → КТ: идут в запрос
      переводчика как образцы (как разговорник) и в проверочный набор переводов;
  печатает замены слов «было → стало» — кандидаты в data/nonstandard.tsv и dict_overrides.tsv
      (вносить вручную, глядя на комментарий филолога).

Запуск:  python build/import_review.py <таблица.xlsx> [метка источника]
"""
from __future__ import annotations

import difflib
import json
import re
import sys
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "reviewed.json"


def main(path: str, source: str = ""):
    ws = load_workbook(path, data_only=True)["Перевод"]
    head = [str(c.value or "") for c in ws[1]]
    col = {name: head.index(name) for name in head}
    ai_col = next(i for i, h in enumerate(head) if h.startswith("Перевод ИИ"))
    old = json.load(open(OUT, encoding="utf-8")) if OUT.exists() else []
    src = source or Path(path).stem
    old = [x for x in old if x.get("source") != src]
    new, swaps = [], []
    for row in ws.iter_rows(min_row=2, values_only=True):
        ru, ai = row[col["Русский текст"]], row[ai_col]
        fixed = (row[col["Правка филолога"]] or "").strip()
        rating = (row[col["Оценка"]] or "").strip()
        comment = (row[col["Комментарий"]] or "").strip()
        if not ru or not ai or not (fixed or rating):
            continue
        new.append({"ru": ru, "ai": ai, "fixed": fixed or ai, "rating": rating or ("верно" if not fixed else ""),
                    "comment": comment, "source": src})
        if fixed and fixed != ai:
            a, b = re.findall(r"[А-Яа-яЁёЪъЬь-]+", ai), re.findall(r"[А-Яа-яЁёЪъЬь-]+", fixed)
            for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b).get_opcodes():
                if op == "replace":
                    swaps.append(f"{' '.join(a[i1:i2])} → {' '.join(b[j1:j2])}   ({comment})" if comment else
                                 f"{' '.join(a[i1:i2])} → {' '.join(b[j1:j2])}")
    json.dump(old + new, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    changed = sum(1 for x in new if x["fixed"] != x["ai"])
    print(f"{src}: проверено реплик {len(new)}, исправлено {changed}; всего в reviewed.json {len(old) + len(new)}")
    if swaps:
        print("\nЗамены слов (кандидаты в nonstandard.tsv / dict_overrides.tsv):")
        print("\n".join(dict.fromkeys(swaps)))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:3])
