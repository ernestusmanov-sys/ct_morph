"""Проверка выбора разбора с учётом соседей: eval/context_dev.tsv (размечено вручную).
Запуск:  python eval/context_eval.py [λ …]   — без аргументов: без соседей и λ = 0.5, 1, 2."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph.sentence import analyze_sentence  # noqa: E402


def run(lam):
    ok = n = 0
    for line in open(ROOT / "eval" / "context_dev.tsv", encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        text, word, lemma, gloss = line.rstrip("\n").split("\t")
        s = analyze_sentence(text, lam)
        t = next(t for t in s.tokens if t.word == word)
        n += 1
        if lam == 0:
            best = max(t.analyses, key=lambda a: a.score)
        else:
            best = t.best
        good = best.lemma == lemma and best.gloss == gloss
        ok += good
        if not good and "-v" in sys.argv:
            print(f"   {word}: {best.lemma}:{best.gloss}  ожидалось {lemma}:{gloss}")
    return ok, n


for lam in [float(x) for x in sys.argv[1:] if x != "-v"] or [0, 0.5, 1.0, 2.0]:
    ok, n = run(lam)
    print(f"{'без соседей' if lam == 0 else f'λ={lam}'}: {ok}/{n}")
