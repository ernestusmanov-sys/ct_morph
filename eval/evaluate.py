"""
Проверка на eval/gold.tsv: доля слов, где лучший разбор дал верную лемму, и где совпал весь разбор.
Запуск:  python eval/evaluate.py [--no-model] [-v]
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph.analyzer import DATA, Analyzer  # noqa: E402


def load_gold():
    for line in open(ROOT / "eval" / "gold.tsv", encoding="utf-8"):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.rstrip("\n").split("\t")
        word, lemmas = parts[0], set(parts[1].split("|"))
        seg = parts[2] if len(parts) > 2 and parts[2] else None
        yield word, lemmas, seg


def main():
    use_model = "--no-model" not in sys.argv
    verbose = "-v" in sys.argv
    a = Analyzer(model_path=DATA / "model.json" if use_model else None)
    n = ok_lemma = n_seg = ok_seg = 0
    misses = []
    for word, lemmas, seg in load_gold():
        res = a.analyze(word, 1)
        best = res[0] if res else None
        n += 1
        lemma_ok = bool(best) and best.lemma in lemmas
        ok_lemma += lemma_ok
        if seg:
            n_seg += 1
            seg_ok = bool(best) and best.morphs == seg
            ok_seg += seg_ok
        else:
            seg_ok = True
        if not (lemma_ok and seg_ok):
            misses.append((word, "|".join(sorted(lemmas)), seg, best.lemma if best else None, best.morphs if best else None,
                           best.gloss if best else None))
    print(f"{'с моделью' if use_model and a.model else 'без модели'}: лемма {ok_lemma}/{n} ({100 * ok_lemma / n:.0f}%), "
          f"разбор {ok_seg}/{n_seg} ({100 * ok_seg / n_seg:.0f}%)")
    if verbose:
        for m in misses:
            print("  ✗", m)
    return ok_lemma / n, ok_seg / n_seg


if __name__ == "__main__":
    main()
