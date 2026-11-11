"""
Новые леммы для словаря корней — из словарей Сейрана оджа (phase0, разобраны в ct_mt/sources/parsed/seyran_*.tsv;
разрешение владельца 2026-11-10: phase0 можно брать для переводчика и анализатора).

Берётся однословная КТ-сторона статьи, если анализатор её ещё не разбирает (иначе это форма известного слова:
«бутюни», «кредитке»). Множественное -лар/-лер без известного корня → лемма без окончания («суккулентлер» →
«суккулент»). Короче 4 букв — нет (короткие корни дают ложные разборы).

Выход: data/extra_lemmas.tsv — лемма<TAB>толкование<TAB>источник; читает build/build_lexicon.py.
Запуск:  python build/extra_lemmas.py   (после — build_lexicon.py и train.py)
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph.analyzer import Analyzer, is_known  # noqa: E402

SRC = Path("D:/Claude/ct_mt/sources/parsed")
FILES = ["seyran_krt_rus", "seyran_rus_krt", "seyran_terminology"]


def main():
    an = Analyzer(model_path=None)
    lemmas = {e["lemma"] for e in json.load(open(ROOT / "data" / "lexicon.json", encoding="utf-8"))}

    def parsed(w):
        a = an.analyze(w, 1)
        return bool(a) and is_known(a[0])

    out: dict[str, tuple[str, str]] = {}
    for name in FILES:
        for r in csv.DictReader(open(SRC / f"{name}.tsv", encoding="utf-8"), delimiter="\t"):
            parts = [p.strip().lower().strip(".!?()") for p in re.split(r"[;,]\s*", r["kt"])]
            for w in parts:
                if not re.fullmatch(r"[а-яё][а-яёъь]+(?:-[а-яёъь]+)?", w) or len(w) < 4 or w in lemmas or w in out:
                    continue
                m = re.fullmatch(r"(.{4,}?)(лар|лер)", w)
                if m and m.group(1) not in lemmas and not w.endswith(("ляр",)):
                    w = m.group(1)
                if len(re.findall("[аеёиоуыэюя]", w)) < len(w) / 4:  # «грджва» — ошибка разбора
                    continue
                if w in lemmas or w in out or parsed(w):
                    continue
                out[w] = (r["ru"].strip()[:80], name)
    with open(ROOT / "data" / "extra_lemmas.tsv", "w", encoding="utf-8", newline="") as f:
        f.write("# лемма\tтолкование\tисточник — build/extra_lemmas.py (словари Сейрана оджа)\n")
        for w, (g, s) in sorted(out.items()):
            f.write(f"{w}\t{g}\t{s}\n")
    print(f"новых лемм: {len(out)}")


if __name__ == "__main__":
    main()
