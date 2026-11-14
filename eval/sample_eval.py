"""Выборка случайных слов корпуса для ручной оценки разбора (в контексте предложения).

python eval/sample_eval.py [N] [seed] > eval/local/acc/sample.txt

Берётся случайное предложение из data/sentences.txt (3–40 слов, кириллица), в нём случайное слово
(кириллица, длина ≥ 2). Разбор — analyze_sentence (с соседями). Печатается: номер, слово, предложение,
выбранный разбор и до двух альтернатив. Оценка вручную: + верно, ~ верна лемма, но не признаки, − неверно,
? незнакомое слово (OOV).
"""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ct_morph.sentence import analyze_sentence  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1
# третий аргумент — только редкие слова: частота в data/corpus.tsv не больше этого числа (проверка незнакомых форм)
MAXFREQ = int(sys.argv[3]) if len(sys.argv) > 3 else 0
FREQ = {}
if MAXFREQ:
    for ln in Path(__file__).resolve().parents[1].joinpath("data/corpus.tsv").open(encoding="utf-8"):
        p = ln.rstrip("\n").split("\t")
        if len(p) > 1 and p[1].isdigit():
            FREQ[p[0]] = int(p[1])
WORD = re.compile(r"^[а-яёА-ЯЁ]+(?:-[а-яёА-ЯЁ]+)*$")

lines = Path(__file__).resolve().parents[1].joinpath("data/sentences.txt").read_text(encoding="utf-8").splitlines()
rnd = random.Random(SEED)
done, seen = 0, set()
while done < N:
    s = rnd.choice(lines).strip()
    words = s.split()
    if not 3 <= len(words) <= 40 or sum(len(w) == 1 for w in words) > 3:
        continue
    sent = analyze_sentence(s)
    idx = [i for i, t in enumerate(sent.tokens) if WORD.match(t.word) and len(t.word) >= 2
           and (not MAXFREQ or 0 < FREQ.get(t.word.lower(), 0) <= MAXFREQ)]
    if not idx:
        continue
    i = rnd.choice(idx)
    t = sent.tokens[i]
    if t.word.lower() in seen:
        continue
    seen.add(t.word.lower())
    done += 1
    ctx = " ".join(x.word if j != i else f"[{x.word}]" for j, x in enumerate(sent.tokens))
    print(f"#{done} {t.word}\n   {ctx[:220]}")
    if not t.analyses:
        print("   (нет разбора)")
    for k, a in enumerate(t.analyses[:3]):
        mark = "=>" if k == 0 else "  "
        print(f"   {mark} {a.lemma or a.root} [{a.cat}] {a.morphs}  {a.gloss}  ({a.root_gloss or ''})"[:200])
    print()
