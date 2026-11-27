"""
Командная строка:  python -m ct_morph слово [слово …] [-n 3] [--json]
Без слов — читает слова построчно из ввода.
"""
from __future__ import annotations

import argparse
import json
import sys

from .analyzer import analyze, composition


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
        comp = composition(w) if res else None
        if a.json:
            d = {"word": w, "analyses": [r.as_dict() for r in res]}
            if comp is not None:   # разбор по составу: корень, а не словарная основа (якъын + лаш + ты), 27.11
                d["composition"] = {"root": comp.root, "root_gloss": comp.root_gloss,
                                    "parts": [s.text for s in comp.segments]}
            print(json.dumps(d, ensure_ascii=False))
            continue
        print(w)
        if not res:
            print("  (разбора нет)")
        for i, r in enumerate(res, 1):
            g = f" — {r.root_gloss[:60]}" if r.root_gloss else ""
            print(f"  {i}. {r.lemma or '?'}{g}")
            print(f"     {r.morphs}   {r.gloss}" + (f"   [{'; '.join(r.notes)}]" if r.notes else ""))
            if i == 1 and comp is not None:
                base = r.segments[0].text if r.segments else r.root
                rg = f" «{comp.root_gloss[:40]}»" if comp.root_gloss else ""
                print(f"     основа: {base}-   по составу: {' + '.join(s.text for s in comp.segments)}   "
                      f"корень: {comp.root}{rg}")


if __name__ == "__main__":
    main()
