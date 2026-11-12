"""
Проверка синтеза форм (ct_morph/generate.py) «туда и обратно»: слово → разбор анализатора → синтез по лемме и
цепочке аффиксов → совпало ли с исходным словом. Частоты корпуса при синтезе отключены — проверяются правила.

  python eval/generate_eval.py           # проверочный набор eval/gold.tsv
  python eval/generate_eval.py corpus N  # N случайных слов корпуса с частотой ≥ 5 (seed 0)
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph import generate as G  # noqa: E402
from ct_morph.analyzer import DATA, analyze, is_known  # noqa: E402


def words_gold():
    for line in open(ROOT / "eval" / "gold.tsv", encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            yield line.split("\t")[0].strip()


def words_corpus(n: int):
    ws = [l.split("\t")[0] for l in open(DATA / "corpus.tsv", encoding="utf-8")
          if l.rstrip().split("\t")[-1].isdigit() and int(l.rstrip().split("\t")[-1]) >= 5]
    random.seed(0)
    return random.sample(ws, min(n, len(ws)))


def main():
    G._corpus_freq = lambda: {}
    words = words_corpus(int(sys.argv[2])) if len(sys.argv) > 2 and sys.argv[1] == "corpus" else words_gold()
    ok = tot = 0
    bad = []
    for w in words:
        a = analyze(w, 1)
        if not a or not is_known(a[0]) or len(a[0].segments) < 2 or a[0].segments[1].id in ("irr", "") \
                or any(s.id.startswith("aux") for s in a[0].segments):
            continue
        a = a[0]
        ids = [i for _, i in a.path]
        tot += 1
        g = G.generate(a.lemma, ids, top=3)
        if g and g[0].form == w:
            ok += 1
        else:
            bad.append(f"{w:28} {a.lemma} {'+'.join(ids):30} → {', '.join(x.form for x in g) or '—'}")
    print(f"синтез: {ok}/{tot} ({100 * ok / max(tot, 1):.1f}%)")
    print("\n".join(bad))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
