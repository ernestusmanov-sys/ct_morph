"""
Командная строка:  python -m ct_morph слово [слово …] [-n 3] [--json]
Без слов — читает слова построчно из ввода.
"""
from __future__ import annotations

import argparse
import json
import sys

from .analyzer import analyze


def main():
    p = argparse.ArgumentParser(prog="ct_morph", description="Морфологический разбор крымскотатарских слов")
    p.add_argument("words", nargs="*")
    p.add_argument("-n", type=int, default=3, help="сколько разборов показать")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    words = a.words or [w.strip() for w in sys.stdin if w.strip()]
    for w in words:
        res = analyze(w, a.n)
        if a.json:
            print(json.dumps({"word": w, "analyses": [r.as_dict() for r in res]}, ensure_ascii=False))
            continue
        print(w)
        if not res:
            print("  (разбора нет)")
        for i, r in enumerate(res, 1):
            g = f" — {r.root_gloss[:60]}" if r.root_gloss else ""
            print(f"  {i}. {r.lemma or '?'}{g}")
            print(f"     {r.morphs}   {r.gloss}" + (f"   [{'; '.join(r.notes)}]" if r.notes else ""))


if __name__ == "__main__":
    main()
