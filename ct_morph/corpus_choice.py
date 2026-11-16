"""
Выбор слова по корпусу: для каждого знаменательного слова перевода — какие ещё словарные переводы есть у слова
оригинала, у кого из них нужный смысл — ПЕРВОЕ значение, и как каждый вариант живёт в корпусе рядом с другими
словами реплики (совместная встречаемость в предложении + живые примеры).

Зачем: слово подбиралось «на глаз», а корпус (1 млн предложений) смотрелся только для написания. 16.11 «татлы шей»
(«что-нибудь вкусненькое»): татлы — 1. сладкий, «вкусный» — лишь разг. 2-е значение; в корпусе «татлы шей» —
«сладкое / самое приятное на свете», «лезетли шей» — про еду. Голая частота тут обманывает (43 против 19 в пользу
татлы), поэтому решают первое значение и примеры, а числа — подсказка.

Индекс: каждая словоформа корпуса (data/sentences.txt) разбирается анализатором один раз (лучший разбор без
контекста), лемма → номера предложений; кэш data/corpus_lemmas.pkl, пересобирается при изменении sentences.txt.
"""
from __future__ import annotations

import pickle
import re
from array import array
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
CORPUS = DATA / "sentences.txt"
CACHE = DATA / "corpus_lemmas.pkl"   # свой локальный кэш (как tm_index.pkl), не из чужих источников
RARE = 2                                   # словоформа встречается не больше стольких раз — «почти нет в корпусе»
WORD = re.compile(r"[а-яёъь]+(?:-[а-яёъь]+)?")


# ------------------------------------------------------------------ индекс

def _tokens(line: str) -> list[str]:
    return WORD.findall(line.lower())


def _lemmatize_chunk(forms: list[str]) -> list[str | None]:
    from .analyzer import default
    an = default()
    out = []
    for f in forms:
        try:
            a = an.analyze(f, 1)
            out.append(a[0].lemma if a and a[0].lemma else None)
        except Exception:
            out.append(None)
    return out


def build(workers: int = 3, verbose: bool = True) -> dict:
    """Читает корпус, лемматизирует словоформы (в workers процессов), пишет кэш."""
    import time
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    offsets = array("Q")
    form_sents: dict[str, list[int]] = {}
    with open(CORPUS, "rb") as fh:
        pos, i = 0, 0
        for raw in fh:
            offsets.append(pos)
            pos += len(raw)
            for w in set(_tokens(raw.decode("utf-8", "ignore"))):
                form_sents.setdefault(w, []).append(i)
            i += 1
    forms = sorted(form_sents)
    if verbose:
        print(f"предложений {len(offsets)}, словоформ {len(forms)} ({time.time() - t0:.0f} с); лемматизация…", flush=True)
    step = 5000
    chunks = [forms[k:k + step] for k in range(0, len(forms), step)]
    lemmas: list[str | None] = []
    with ProcessPoolExecutor(workers) as ex:
        for n, res in enumerate(ex.map(_lemmatize_chunk, chunks), 1):
            lemmas.extend(res)
            if verbose and n % 10 == 0:
                print(f"  {n * step}/{len(forms)} ({time.time() - t0:.0f} с)", flush=True)
    lem_sents: dict[str, set[int]] = {}
    form_lemma = {}
    for f, l in zip(forms, lemmas):
        key = l or f                                 # неразобранное — сама форма
        form_lemma[f] = key
        lem_sents.setdefault(key, set()).update(form_sents[f])
    idx = {
        "mtime": CORPUS.stat().st_mtime,
        "offsets": offsets,
        "lemma": {k: np.array(sorted(v), dtype=np.uint32) for k, v in lem_sents.items()},
        "form_lemma": form_lemma,
        "form_n": {f: len(v) for f, v in form_sents.items()},   # в скольких предложениях словоформа
    }
    with open(CACHE, "wb") as fh:
        pickle.dump(idx, fh, protocol=pickle.HIGHEST_PROTOCOL)
    if verbose:
        print(f"готово: лемм {len(idx['lemma'])}, {time.time() - t0:.0f} с → {CACHE}")
    return idx


@lru_cache(maxsize=1)
def index() -> dict:
    if CACHE.exists():
        with open(CACHE, "rb") as fh:
            idx = pickle.load(fh)
        if abs(idx.get("mtime", 0) - CORPUS.stat().st_mtime) < 1:
            return idx
    return build()


def sents(lemma: str) -> np.ndarray:
    return index()["lemma"].get(lemma, np.empty(0, dtype=np.uint32))


def freq(lemma: str) -> int:
    return len(sents(lemma))


def cooc(a: str, b: str) -> np.ndarray:
    return np.intersect1d(sents(a), sents(b), assume_unique=True)


def line(i: int, width: int = 160, around: str | None = None) -> str:
    off = index()["offsets"]
    with open(CORPUS, "rb") as fh:
        fh.seek(off[int(i)])
        s = fh.readline().decode("utf-8", "ignore").strip()
    if len(s) > width and around:
        p = s.lower().find(around[:max(3, len(around) - 3)])
        if p > width // 2:
            s = "…" + s[p - width // 2:]
    return s[:width] + ("…" if len(s) > width else "")


def examples(lemma: str, ctx: tuple[str, ...] | list[str] = (), k: int = 3, width: int = 160) -> list[str]:
    """Примеры с леммой; сначала — где рядом есть слова контекста. Чистые строки (без мусора OCR) вперёд."""
    pool = []
    for c in ctx:
        pool.extend(int(x) for x in cooc(lemma, c)[:50])
    pool.extend(int(x) for x in sents(lemma)[:200])
    seen, seen_txt, out = set(), set(), []
    fl = index()["form_lemma"]
    for i in pool:
        if i in seen:
            continue
        seen.add(i)
        s = line(i, 400)
        bad = sum(ch in "0123456789|\\/_=<>@#$%^&*[]{}" or ("a" <= ch.lower() <= "z") for ch in s)
        if bad > len(s) * 0.05 or len(s) < 15:
            continue
        form = next((w for w in _tokens(s) if fl.get(w) == lemma), lemma)
        ex = line(i, width, around=form)
        key = "".join(_tokens(ex))         # в корпусе есть повторы строк (переиздания, дубли страниц)
        if key in seen_txt:
            continue
        seen_txt.add(key)
        out.append(ex)
        if len(out) >= k:
            break
    return out


# ------------------------------------------------------------------ выбор слова

def _ru_keys(r: str) -> list[str]:
    """Слово оригинала → ключи ru2kt: само, без уменьшительности (вкусненький → вкусный), без приставки."""
    from .translator import _deprefix
    out = [r]
    for pat, rep in ((r"(е|о)нький$", "ый"), (r"(е|о)нький$", "ный"), (r"(е|о)нький$", "ий"), (r"еньк(о|ое)$", "о")):
        x = re.sub(pat, rep, r)
        if x != r:
            out.append(x)
    d = _deprefix(r)
    if d != r:
        out += [d, re.sub(r"ить$", "ять", d), re.sub(r"ить$", "ать", d)]
    return list(dict.fromkeys(out))


@lru_cache(maxsize=1)
def _first_sense_dict() -> dict:
    """data/first_sense.json (build/first_sense.py): первое значение каждого омонима по КТ-рус. словарям."""
    import json
    p = DATA / "first_sense.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else {"kt": {}, "ru": {}}


@lru_cache(maxsize=100_000)
def _first_sense(lemma: str) -> frozenset:
    """Леммы русских слов ПЕРВОГО значения: по статье КТ-рус. словаря (первое значение каждого омонима, кроме
    помеченных разг./диал./устар./перен.); слова нет в словаре — первая запись словарей основы."""
    from .translator import GLOSS_LABELS, RU_STOP, _kt_meanings, _morph
    hs = _first_sense_dict()["kt"].get(lemma)
    if hs is not None:
        text = " ".join(t for h in hs if h["main"] for t in h["tr"])
    else:
        ms = _kt_meanings().get(lemma, [])
        text = ms[0] if ms else ""
    m = _morph()
    ws = re.findall(r"[а-яё]+", text.lower().replace("ё", "е"))
    return frozenset(m.parse(w)[0].normal_form.replace("ё", "е") for w in ws) - RU_STOP - GLOSS_LABELS


@lru_cache(maxsize=1)
def in_dicts() -> frozenset:
    """Все слова КТ-рус. словарей и все КТ соответствия рус.-КТ (огъланчыкъ — «мальчик», гуталин): слово из словаря
    не помечается как «редкое», даже если разборщик считает его формы под другой леммой."""
    fs = _first_sense_dict()
    return frozenset(fs["kt"]) | frozenset(w for v in fs["ru"].values() for w in v)


def _ru_first(r: str) -> set[str]:
    """Головное КТ соответствие русского слова по рус.-КТ словарю — первое слово первого значения (мороз → сувукъ,
    вкусный → лезетли). Только первое: у «вкусный» дальше в перечне стоит и татлы, а оно здесь не годится."""
    ru = _first_sense_dict()["ru"]
    return {ru[k][0] for k in _ru_keys(r) if ru.get(k)}


def _first_has(lemma: str, r: str) -> bool:
    """Нужный смысл — первое значение хотя бы в одном направлении: КТ-рус. (у слова) или рус.-КТ (у оригинала)."""
    from .translator import _same_root
    if lemma in _ru_first(r):
        return True
    fs = _first_sense(lemma)
    return any(k in fs for k in _ru_keys(r)) or any(_same_root(x, r) for x in fs)


@dataclass
class Choice:
    word: str
    lemma: str
    ru: str                                    # слово оригинала, которому отвечает
    first_ok: bool                             # нужный смысл — первое значение
    stats: list[tuple[str, int, int, bool]]    # (лемма, частота, вместе с контекстом, первое значение)
    flag: str = ""                             # почему стоит посмотреть ("" — вариант лучше не найден)
    ex: dict[str, list[str]] = field(default_factory=dict)


def choices(kt: str, ru: str, n_alt: int = 6, n_ex: int = 2) -> list[Choice]:
    from .sentence import analyze_sentence
    from .translator import KT_PRON, MEANING_SKIP, _dict, _gloss_lemmas, _kt_meanings, _ru_lemmas, _same_root
    d = _dict()["ru2kt"]
    ru_l = sorted(_ru_lemmas(ru))
    toks = []
    out = []
    lower_words = set(WORD.findall(kt))           # слова, написанные в реплике со строчной (не имена)
    for t in analyze_sentence(kt).tokens:
        a = t.best
        # слово (лемма), которого в корпусе почти нет (быйыкъ — 1, мыйыкъ — 480): выдумано или ошибка. Смотрим
        # лемму, не словоформу: длинные формы (къуйругъынъызда) редки сами по себе. Имена (с заглавной) — мимо.
        w = t.word.lower()
        lem0 = a.lemma if a is not None and a.lemma else w
        if (len(w) > 3 and w in lower_words and freq(lem0) <= RARE and lem0 not in in_dicts()
                and not (a is not None and a.lemma in MEANING_SKIP | KT_PRON)):
            leads = sorted({x for r in ru_l for x in _ru_first(r) if x[:2] == lem0[:2]}
                           | {x for r in ru_l for x in d.get(r, ())[:4] if x[:2] == lem0[:2] and x != lem0})
            out.append(Choice(t.word, lem0, "", False, [(x, freq(x), 0, True) for x in leads],
                              f"слово «{lem0}» в корпусе {freq(lem0)} раз"
                              + (f"; словарные слова с тем же началом: {', '.join(leads)}" if leads else "")))
        if a is None or not a.lemma or a.lemma in MEANING_SKIP | KT_PRON or (a.root_gloss or "") == "местоимение":
            continue
        if not _kt_meanings().get(a.lemma):
            continue
        toks.append((t.word, a.lemma))
    for pos, (word, lem) in enumerate(toks):
        # какому слову оригинала отвечает: прямая словарная связь, иначе — по значениям
        link = None
        for r in ru_l:
            alts = [x for k in _ru_keys(r) for x in d.get(k, ())]
            if lem in alts:
                link = (r, alts)
                break
        if link is None:
            gl = _gloss_lemmas(lem)
            for r in ru_l:
                if any(k in gl for k in _ru_keys(r)) or any(_same_root(g, r) for g in gl):
                    link = (r, [x for k in _ru_keys(r) for x in d.get(k, ())])
                    break
        if link is None or not link[1]:
            continue
        r, alts = link
        alts = list(dict.fromkeys(a for a in alts if a != lem and _kt_meanings().get(a)))[:n_alt]
        # контекст — другие знаменательные слова реплики, ближние соседи первыми (для примеров важнее «шей», чем «тез»)
        # при равном расстоянии — тот сосед, с которым слово чаще встречается (шей, а не ошибочно разобранное имя)
        ctx = list(dict.fromkeys(l for _, _, l in sorted(
            (abs(j - pos), -len(cooc(lem, tk[1])), tk[1]) for j, tk in enumerate(toks) if tk[1] != lem)))
        stats = []
        for x in [lem] + alts:
            co = sum(len(cooc(x, c)) for c in ctx)
            stats.append((x, freq(x), co, _first_has(x, r)))
        me = stats[0]
        flag = ""
        better = [s for s in stats[1:] if s[3] and s[1] >= 20]
        if not me[3] and better:
            flag = f"«{r}» у {lem} не первое значение; первое — у {', '.join(s[0] for s in better[:3])}"
        else:
            strong = [s for s in stats[1:] if s[3] and s[2] >= max(5, 3 * me[2]) and s[1] >= 3 * max(me[1], 1) // 2]
            if strong and me[1] < 50:
                flag = f"в корпусе с этими словами чаще {strong[0][0]} ({strong[0][2]} против {me[2]})"
        c = Choice(word, lem, r, me[3], stats, flag)
        if flag:
            show = [lem] + [s[0] for s in sorted(stats[1:], key=lambda s: (-s[3], -s[2], -s[1]))[:2]]
            c.ex = {x: examples(x, ctx, n_ex) for x in show}
        out.append(c)
    return out


def format_choice(c: Choice) -> list[str]:
    st = ", ".join(f"{x} {f}/{co}{'¹' if fs else ''}" for x, f, co, fs in c.stats)
    lines = [f"◇ {c.word} ({c.lemma} ← «{c.ru}»): {c.flag}", f"    корпус (всего/с контекстом, ¹ — первое значение): {st}"]
    for x, ex in c.ex.items():
        for e in ex:
            lines.append(f"    [{x}] {e}")
    return lines


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["build"]:
        build()
