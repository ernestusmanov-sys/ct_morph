"""
Память переводов: похожие пары «русский — крымскотатарский» из параллельного корпуса ct_mt
(D:/Claude/ct_mt/data/pairs_v2.tsv, переменная CT_PAIRS) как образцы для перевода.

Поиск — по леммам: русские через pymorphy3, крымскотатарские через анализатор (разбор каждого слова корпуса
один раз, кэш data/tm_index.pkl пересобирается при изменении файла пар). Оценка — вес редкости (idf) общих
лемм + бонус за совпавшие пары соседних лемм; выбор жадный: каждый следующий образец должен покрывать
ещё не покрытые слова запроса, чтобы образцы не повторяли друг друга.

В память идут только пары split=train, и не идут группы, у которых есть пары в dev/test, — иначе замеры
на отложенных предложениях будут нечестными.

  python -m ct_morph.tm ru-kt "эта вещь не впитывает влагу"
"""
from __future__ import annotations

import csv
import math
import os
import pickle
import re
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from .analyzer import DATA, default

# Кэш — pickle, который пишет только этот модуль на этой машине (data/ в .gitignore), не чужие данные.
PAIRS = Path(os.environ.get("CT_PAIRS", "D:/Claude/ct_mt/data/pairs_v2.tsv"))
CACHE = DATA / "tm_index.pkl"
VERSION = 1
RU_WORD = re.compile(r"[а-яё]+(?:-[а-яё]+)?")
KT_WORD = re.compile(r"[а-яёъь]+(?:-[а-яёъь]+)?")
CAND_DF = 15000      # слишком частые леммы не порождают кандидатов (но в оценке участвуют)
# Служебные слова весят вчетверо меньше: совпадение «это … не …» не делает пару похожей.
STOP = {"и", "а", "но", "в", "на", "с", "к", "у", "о", "по", "за", "из", "от", "до", "не", "ни", "же", "ли", "бы",
        "то", "что", "как", "этот", "это", "так", "вот", "ну", "я", "ты", "он", "она", "мы", "вы", "они", "быть",
        "да", "нет", "для", "весь", "свой", "который", "тот", "такой",
        "ве", "бу", "о", "шу", "бир", "да", "де", "иле", "ичюн", "мы", "ми", "му", "мю", "эди", "экен", "олмакъ",
        "мен", "сен", "биз", "сиз", "олар", "эм", "амма", "лякин", "киби", "эр", "дегиль", "ёкъ", "бар"}


@lru_cache(maxsize=1)
def _morph():
    import pymorphy3
    return pymorphy3.MorphAnalyzer()


class _Lemmatizer:
    def __init__(self):
        self.ru_cache: dict[str, str] = {}
        self.kt_cache: dict[str, str] = {}

    def ru(self, text: str) -> tuple[str, ...]:
        out = []
        for w in RU_WORD.findall(text.lower().replace("ё", "е")):
            if w not in self.ru_cache:
                self.ru_cache[w] = _morph().parse(w)[0].normal_form.replace("ё", "е")
            out.append(self.ru_cache[w])
        return tuple(out)

    def kt(self, text: str) -> tuple[str, ...]:
        out = []
        for w in KT_WORD.findall(text.lower()):
            if w not in self.kt_cache:
                a = default().analyze(w, 1)
                self.kt_cache[w] = a[0].lemma if a and a[0].lemma else w
            out.append(self.kt_cache[w])
        return tuple(out)


_LEM = _Lemmatizer()


def build() -> dict:
    rows = list(csv.DictReader(open(PAIRS, encoding="utf-8"), delimiter="\t"))
    held = {r["group"] for r in rows if r["split"] in ("dev", "test")}
    pairs, seen = [], set()
    for r in rows:
        if r["split"] != "train" or r["group"] in held:
            continue
        key = (r["kt"].strip(), r["ru"].strip())
        if key in seen or not all(key):
            continue
        seen.add(key)
        pairs.append((key[0], key[1], r["source"]))
    idx = {"version": VERSION, "mtime": PAIRS.stat().st_mtime, "pairs": pairs, "held_groups": len(held)}
    for side, fn, col in (("ru", _LEM.ru, 1), ("kt", _LEM.kt, 0)):
        lem = [fn(p[col]) for p in pairs]
        post = defaultdict(list)
        for i, ls in enumerate(lem):
            for l in set(ls):
                post[l].append(i)
        idx[side] = {"lem": lem, "post": dict(post)}
    idx["ru_cache"], idx["kt_cache"] = _LEM.ru_cache, _LEM.kt_cache
    with open(CACHE, "wb") as f:
        pickle.dump(idx, f, protocol=pickle.HIGHEST_PROTOCOL)
    return idx


@lru_cache(maxsize=1)
def index() -> dict:
    if CACHE.exists() and PAIRS.exists():
        with open(CACHE, "rb") as f:
            idx = pickle.load(f)
        if idx.get("version") == VERSION and idx.get("mtime") == PAIRS.stat().st_mtime:
            _LEM.ru_cache.update(idx.get("ru_cache", {}))
            _LEM.kt_cache.update(idx.get("kt_cache", {}))
            return idx
    print("память переводов: строю указатель (один раз, несколько минут)…", file=sys.stderr, flush=True)
    return build()


def search(text: str, direction: str = "ru-kt", k: int = 6) -> list[dict]:
    """Образцы для перевода text. direction: ru-kt (ищем по русской стороне) или kt-ru."""
    idx = index()
    side = "ru" if direction == "ru-kt" else "kt"
    lem, post, n = idx[side]["lem"], idx[side]["post"], len(idx["pairs"])
    q = (_LEM.ru if side == "ru" else _LEM.kt)(text)
    if not q:
        return []
    idf = {l: math.log(1 + n / (1 + len(post.get(l, ())))) * (0.25 if l in STOP else 1) for l in set(q)}
    qbig = {(a, b) for a, b in zip(q, q[1:])}
    cand = set()
    for l in set(q):
        p = post.get(l, ())
        if 0 < len(p) <= CAND_DF:
            cand.update(p)

    def base(i):
        ls = lem[i]
        common = set(ls) & idf.keys()
        s = sum(idf[l] for l in common)
        big = qbig & set(zip(ls, ls[1:]))
        s += sum(0.5 * (idf[a] + idf[b]) for a, b in big)
        extra = max(0, len(ls) - len(q))
        s /= 1 + 0.08 * extra
        if len(ls) == 1 and len(q) > 2:
            s *= 0.6        # словарная статья из одного слова — слабее фразы
        return s, common, big

    scored = sorted(((base(i), i) for i in cand), key=lambda x: -x[0][0])[:300]
    covered, chosen = set(), []
    while scored and len(chosen) < k:
        best, best_gain = None, 0.0
        for j, ((s, common, _), i) in enumerate(scored):
            new = common - covered
            if not new - STOP:
                continue
            gain = sum(idf[l] for l in new) + 0.3 * s
            if new and gain > best_gain:
                best, best_gain = j, gain
        if best is None:
            break
        (s, common, _), i = scored.pop(best)
        covered |= common
        kt, ru, src = idx["pairs"][i]
        chosen.append({"ru": ru, "kt": kt, "source": src, "score": round(s, 2),
                       "match": sorted(common, key=lambda l: q.index(l))})
    return chosen


def format_examples(ex: list[dict], direction: str = "ru-kt") -> list[str]:
    return [f"{e['ru']} — {e['kt']}" if direction == "ru-kt" else f"{e['kt']} — {e['ru']}" for e in ex]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "build":
        i = build()
        print(len(i["pairs"]), "пар; групп из dev/test исключено:", i["held_groups"])
    else:
        for e in search(" ".join(sys.argv[2:]), sys.argv[1], k=8):
            print(f"{e['score']:6.1f}  {e['ru']} — {e['kt']}   [{e['source']}; {', '.join(e['match'])}]")
