"""
Обучение анализатора на корпусе (EM).

На каждом круге каждое слово корпуса разбирается текущей моделью; разборы с корнем из словаря получают
вероятности (softmax оценок), и по ним считаются ожидаемые частоты: переход «позиция → аффикс», конец слова в
позиции, употребление корня. Новые счётчики — модель следующего круга. Слово с частотой c вносит c.

Проверка без подглядывания: 10% разных слов корпуса откладываются (каждое 10-е по хэшу) и не участвуют в
обучении; на них считается средняя лог-правдоподобность лучшего разбора на слово — она должна расти.

Выход: data/model.json.   Запуск:  python build/train.py [кругов=4]
"""
from __future__ import annotations

import json
import math
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph.analyzer import DATA, Analyzer  # noqa: E402

TOP = 8           # разборов на слово
MIN_SCORE_GAP = 12.0  # разборы хуже лучшего больше чем на столько — не в счёт


def load_corpus():
    train, held = [], []
    for line in open(DATA / "corpus.tsv", encoding="utf-8"):
        w, c = line.rstrip("\n").split("\t")
        (held if zlib.crc32(w.encode()) % 10 == 0 else train).append((w, int(c)))
    return train, held


def log_sum_exp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def e_step(an: Analyzer, data):
    trans: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    roots: dict[str, float] = defaultdict(float)
    covered = total = 0
    ll = 0.0
    for w, c in data:
        total += c
        res = [a for a in an.analyze(w, TOP) if a.lemma is not None]
        if not res:
            continue
        covered += c
        best = res[0].score
        res = [a for a in res if a.score >= best - MIN_SCORE_GAP]
        z = log_sum_exp([a.score for a in res])
        ll += c * z
        for a in res:
            p = c * math.exp(a.score - z)
            state = "V0" if a.cat == "V" else "N0"
            for st, mid in a.path:
                trans[st][mid] += p
                state = next(m.to for m in _MORPHS if m.id == mid)
            trans[state]["$end"] += p
            roots[a.root_key] += p
    # Частоты корней не обучаются: целая словарная статья (онынъ, олсун) забирала бы счётчик себе и вытесняла
    # разбор (о-нынъ, ол-сун) — богатый богатеет. Корни берут частоту из словаря (word_frequency Qırım Tilim).
    return {"trans": {k: dict(v) for k, v in trans.items()}, "roots": {}}, covered / max(total, 1), ll


def held_ll(an: Analyzer, data):
    """Средняя лог-правдоподобность (по словоупотреблениям) отложенных слов с найденным корнем."""
    ll = n = 0.0
    for w, c in data:
        res = [a for a in an.analyze(w, TOP) if a.lemma is not None]
        if res:
            ll += c * log_sum_exp([a.score for a in res])
            n += c
    return ll / max(n, 1)


def main(rounds: int):
    train, held = load_corpus()
    print(f"корпус: обучение {len(train)} разных слов ({sum(c for _, c in train)} употреблений), "
          f"отложено {len(held)} ({sum(c for _, c in held)})")
    an = Analyzer(model_path=None)
    print(f"круг 0 (без обучения): отложенные — {held_ll(an, held):.3f} на слово")
    model = None
    for r in range(1, rounds + 1):
        t = time.time()
        model, cov, ll = e_step(an, train)
        an = Analyzer(model=model)
        print(f"круг {r}: покрытие {100 * cov:.1f}% употреблений, обучающие {ll / sum(c for _, c in train):.3f}, "
              f"отложенные {held_ll(an, held):.3f} на слово  ({time.time() - t:.0f} с)")
    assert model is not None
    model["meta"] = {"rounds": rounds, "train_types": len(train), "held_types": len(held),
                     "built": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(model, open(DATA / "model.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("модель: data/model.json")


from ct_morph.grammar import MORPHS as _MORPHS  # noqa: E402

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
