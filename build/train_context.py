"""
Обучение модели соседних слов (data/context.json) на data/sentences.txt без разметки — EM вперёд-назад.

Скрытое состояние слова — один из его разборов (до 5), наблюдение — само слово. «Выход» разбора — его оценка
анализатором (exp), переходы — между тегами разборов (ct_morph/sentence.py: tag). На каждом круге ожидаемые
числа переходов собираются по апостериорным вероятностям (вперёд-назад) и дают новые вероятности переходов.

Запуск:  python build/train_context.py [кругов=3] [λ=1.0]
10% строк (каждая десятая) откладываются для проверки: печатается средняя лог-вероятность на слово.
"""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph import sentence as S  # noqa: E402
from ct_morph.analyzer import default  # noqa: E402

N_LEXICAL = 60     # самые частые несклоняемые слова получают собственный тег


def logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def load(lex):
    an = default()
    train, held = [], []
    for n, line in enumerate(open(ROOT / "data" / "sentences.txt", encoding="utf-8")):
        for seg in S.segments(line):
            cands = [an.analyze(w, S.TOP) for w in seg]
            cands = [c for c in cands if c]
            if len(cands) < 2:
                continue
            item = [([a.score for a in c], [S.tag(a, lex) for a in c]) for c in cands]
            (held if n % 10 == 0 else train).append(item)
    return train, held


def lexical_words() -> list[str]:
    an, out = default(), []
    for line in open(ROOT / "data" / "corpus.tsv", encoding="utf-8"):
        w = line.split("\t")[0]
        res = an.analyze(w, 1)
        if res and res[0].lemma == w and len(res[0].segments) == 1 and res[0].segments[0].gloss != "AUX":
            out.append(w)
        if len(out) >= N_LEXICAL:
            break
    return out


def trans_fn(model, lam):
    cache = {}

    def lt(p, t):
        k = (p, t)
        if k not in cache:
            cache[k] = lam * S._lp_trans(model, p, t)
        return cache[k]
    return lt


def forward_backward(item, lt):
    """Апостериорные вероятности переходов; возвращает (лог-правдоподобие, [(prev_tag, tag, p)])."""
    n = len(item)
    fw = [[sc + lt("<s>", t) for sc, t in zip(*item[0])]]
    for i in range(1, n):
        sc_i, tg_i = item[i]
        prev_t = item[i - 1][1]
        fw.append([sc_i[j] + logsumexp([fw[i - 1][k] + lt(prev_t[k], tg_i[j]) for k in range(len(prev_t))])
                   for j in range(len(tg_i))])
    bw = [None] * n
    bw[n - 1] = [lt(t, "</s>") for t in item[n - 1][1]]
    for i in range(n - 2, -1, -1):
        sc_n, tg_n = item[i + 1]
        bw[i] = [logsumexp([lt(item[i][1][k], tg_n[j]) + sc_n[j] + bw[i + 1][j] for j in range(len(tg_n))])
                 for k in range(len(item[i][1]))]
    z = logsumexp([f + b for f, b in zip(fw[n - 1], bw[n - 1])])
    out = []
    for j, t in enumerate(item[0][1]):
        out.append(("<s>", t, math.exp(fw[0][j] + bw[0][j] - z)))
    for i in range(1, n):
        for k, pt in enumerate(item[i - 1][1]):
            for j, t in enumerate(item[i][1]):
                p = math.exp(fw[i - 1][k] + lt(pt, t) + item[i][0][j] + bw[i][j] - z)
                if p > 1e-4:
                    out.append((pt, t, p))
    for j, t in enumerate(item[n - 1][1]):
        out.append((t, "</s>", math.exp(fw[n - 1][j] + bw[n - 1][j] - z)))
    return z, out


def main(rounds: int = 3, lam: float = 1.0, use_lam: float | None = None):
    lex = lexical_words()
    train, held = load(frozenset(lex))
    print(f"отрезков: обучение {len(train)}, проверка {len(held)}; служебных слов с тегом: {len(lex)}")
    # нулевое приближение: переходов нет (все равновероятны) — только оценки анализатора
    model = {"unigram": {}, "bigram": {}, "lexical": frozenset(lex), "total": 0}
    for r in range(rounds + 1):
        uni, bi = collections.Counter(), collections.defaultdict(collections.Counter)
        lt = trans_fn(model, lam) if r else (lambda p, t: 0.0)
        ll = 0.0
        for item in train:
            z, edges = forward_backward(item, lt)
            ll += z
            for p, t, w in edges:
                bi[p][t] += w
                if t != "</s>":
                    uni[t] += w
        held_ll = sum(forward_backward(item, lt)[0] for item in held)
        n_held = sum(len(x) for x in held)
        print(f"круг {r}: проверка {held_ll / n_held:.3f} на слово")
        model = {"unigram": dict(uni), "bigram": {p: dict(c) for p, c in bi.items()}, "lexical": frozenset(lex),
                 "total": sum(uni.values())}
    # use_lam — сила соседей при разборе (по eval/context_eval.py), может отличаться от силы при обучении
    out = {"lambda": lam if use_lam is None else use_lam, "lexical": lex,
           "unigram": {t: round(c, 3) for t, c in model["unigram"].items() if c >= 0.05},
           "bigram": {p: {t: round(c, 3) for t, c in row.items() if c >= 0.05} for p, row in model["bigram"].items()}}
    json.dump(out, open(ROOT / "data" / "context.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"тегов {len(out['unigram'])}, пар {sum(len(r) for r in out['bigram'].values())}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3, float(sys.argv[2]) if len(sys.argv) > 2 else 1.0,
         float(sys.argv[3]) if len(sys.argv) > 3 else None)
