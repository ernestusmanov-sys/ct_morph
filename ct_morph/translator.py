"""
Переводчик КТ ↔ РУ: Claude + морфологический анализатор + словарь Qırım Tilim.

КТ → РУ: каждое слово разбирается анализатором (лемма, аффиксы с их значениями), к лемме — переводы из словаря,
к предложению — подходящие фразеологизмы. Всё это Claude получает вместе с текстом.

РУ → КТ: к русским словам (pymorphy3) — кандидаты из словаря РУ→КТ с переводами обратно, фразеологизмы.
Готовый перевод проверяется анализатором: слово без корня в словаре или с нарушением гармонии отправляется
Claude на перепроверку (один круг).

Ядро грамматики (data/grammar_ref.md) входит в системную подсказку и кэшируется. К каждому запросу добавляются
параграфы методического пособия по признакам текста и строки разбора ошибок из уроков Сейрана оджи
(ct_morph/grammar_index.py, данные — build/build_grammar.py).

Ключ: переменная ANTHROPIC_API_KEY или файл .env в корне проекта (в git не попадает).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache

import anthropic

from . import grammar_index as gi
from .analyzer import DATA, default, is_known
from .orth import to_surface, words as kt_words

ROOT = DATA.parent
MODEL = "claude-opus-5-5"

INSTRUCTIONS = """Ты — переводчик с крымскотатарского на русский и с русского на крымскотатарский (кириллица,
современная литературная норма). Тебе дают текст и справку к нему: морфологический разбор каждого слова,
переводы из словаря Qırım Tilim и фразеологизмы, параграфы учебной грамматики, относящиеся к этому тексту
(<грамматика>, примеры в них латиницей), и разбор типичных ошибок из уроков (<типичные ошибки>: «неверно —
верно», неверный вариант часто в скобках или с пометкой «дегиль», «янълыш»).

Как работать:
- Справка надёжнее твоей памяти о крымскотатарском: опирайся на разбор и словарные переводы. Если в справке
  несколько разборов или значений, выбери подходящий по смыслу предложения.
- Слова без корня в словаре (имена, редкие слова, опечатки) переводи по смыслу или оставляй как есть
  (имена — в русской записи).
- Перевод на русский — естественный русский текст, а не подстрочник: переставь слова, передай причастные и
  деепричастные обороты придаточными, если так звучит лучше.
- Перевод на крымскотатарский — по грамматике из справочника и параграфов: порядок SOV, гармония гласных,
  правильные аффиксы, литературная норма (не турецкие и не казанско-татарские формы). Слова бери из словарных
  кандидатов; если подходящего нет — бери известное тебе слово и отметь это. Не повторяй ошибок из
  <типичные ошибки>.
- Ответ: только перевод, без пояснений. Если что-то в оригинале непонятно или спорно, после перевода добавь
  строку «Примечание: …» (коротко)."""


def _load_env():
    env = ROOT / ".env"
    if env.exists() and not os.environ.get("ANTHROPIC_API_KEY"):
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


@lru_cache(maxsize=1)
def _dict() -> dict:
    return json.load(open(DATA / "dict.json", encoding="utf-8"))


@lru_cache(maxsize=1)
def _grammar() -> str:
    return (DATA / "grammar_ref.md").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _morph():
    import pymorphy3
    return pymorphy3.MorphAnalyzer()


@dataclass
class Translation:
    source: str
    direction: str
    text: str
    context: str
    sections: list[str] = field(default_factory=list)   # параграфы пособия, поданные в запрос
    checked: list[str] = field(default_factory=list)   # слова перевода, которые анализатор не узнал (РУ→КТ)
    revised: bool = False
    usage: dict = field(default_factory=dict)


# ------------------------------------------------------------------ справка к тексту

def kt_context(text: str) -> str:
    from .sentence import analyze_sentence
    d = _dict()
    sent = analyze_sentence(text)            # разбор с учётом соседей: выбранный вариант — первый
    lines, lemmas, seen = [], set(), set()
    for tok in sent.tokens:
        w, res = tok.word, tok.analyses[:3]
        if w in seen:
            continue
        seen.add(w)
        if not res:
            lines.append(f"{w}: разбора нет")
            continue
        parts = []
        for a in res[:2] if res[0].lemma else res[:1]:
            affixes = ", ".join(f"-{s.text} ({s.ru})" for s in a.segments[1:]) or "без аффиксов"
            if a.segments and a.segments[0].gloss == "AUX":     # эди, экен: не «эмек» (труд)
                tr = "вспом. глагол «быть»: эди — был, экен — оказывается"
            else:
                tr = "; ".join(d["kt2ru"].get(a.lemma or "", [])[:5]) or a.root_gloss or "в словаре нет"
            parts.append(f"{a.lemma or '?'} [{affixes}] — {tr}" + (f" ⚠ {'; '.join(a.notes)}" if a.notes else ""))
            if a.lemma:
                lemmas.add(a.lemma)
        lines.append(f"{w}: " + "  |  ".join(parts))
    phrases = [p for p in d["phrases"] if len(p["kt_lemmas"]) >= 2 and set(p["kt_lemmas"]) <= lemmas][:8]
    out = "Разбор слов (лемма [аффиксы] — переводы леммы; первый вариант выбран с учётом соседних слов):\n" + \
        "\n".join(lines)
    if sent.compounds:
        out += "\n\nСоставные формы (два слова — одно сказуемое):\n" + "\n".join(c.text for c in sent.compounds)
    if phrases:
        out += "\n\nФразеологизмы из словаря:\n" + "\n".join(f"{p['kt']} — {p['ru']}" for p in phrases)
    return out


def ru_context(text: str) -> str:
    d, m = _dict(), _morph()
    lines, lemmas = [], set()
    for w in dict.fromkeys(re.findall(r"[а-яё]+(?:-[а-яё]+)?", text.lower())):
        p = m.parse(w)[0]
        lemma = p.normal_form
        lemmas.add(lemma)
        cands = d["ru2kt"].get(lemma, [])[:5]
        if not cands:
            continue
        desc = "; ".join(f"{c} ({', '.join(d['kt2ru'].get(c, [])[:3])})" for c in cands)
        lines.append(f"{w} → {lemma} [{p.tag.POS or '?'}]: {desc}")
    phrases = [p for p in d["phrases"] if len(p["ru_lemmas"]) >= 2 and set(p["ru_lemmas"]) <= lemmas][:8]
    out = "Словарные кандидаты (русское слово → лемма [часть речи]: крымскотатарские слова (их переводы)):\n" + \
          ("\n".join(lines) or "—")
    if phrases:
        out += "\n\nФразеологизмы из словаря:\n" + "\n".join(f"{p['ru']} — {p['kt']}" for p in phrases)
    return out


def ru_lemma_set(text: str) -> set[str]:
    m = _morph()
    return {m.parse(w)[0].normal_form for w in re.findall(r"[а-яё]+(?:-[а-яё]+)?", text.lower()) if len(w) > 2}


def kt_lemma_set(text: str) -> set[str]:
    an = default()
    return {a[0].lemma for w in kt_words(text) if (a := an.analyze(w, 1)) and a[0].lemma and len(a[0].lemma) > 2}


def materials(text: str, direction: str) -> tuple[str, list[str]]:
    """Блоки <грамматика> и <типичные ошибки> к тексту; второе значение — ключи параграфов."""
    if direction == "kt-ru":
        secs = gi.pick_sections(gi.kt_features(text), direction)
        corr = gi.pick_corrections(kt_lemmas=kt_lemma_set(text), limit=5)
    else:
        secs = gi.pick_sections(gi.ru_features(text), direction)
        corr = gi.pick_corrections(ru_lemmas=ru_lemma_set(text))
    out = ""
    if secs:
        out += f"<грамматика>\n{gi.format_sections(secs)}\n</грамматика>\n\n"
    if corr:
        out += "<типичные ошибки>\n" + "\n".join(corr) + "\n</типичные ошибки>\n\n"
    ex = phrase_examples(text, direction)
    if ex:
        out += "<примеры из разговорника>\n" + "\n".join(ex) + "\n</примеры из разговорника>\n\n"
    try:
        from . import tm
        tm_ex = tm.format_examples(tm.search(text, direction, k=8), direction)
    except FileNotFoundError:          # нет файла пар ct_mt — работаем без памяти переводов
        tm_ex = []
    if tm_ex:
        out += "<похожие пары из корпуса>\n" + "\n".join(tm_ex) + "\n</похожие пары из корпуса>\n\n"
    return out, [s["key"] for s in secs]


@lru_cache(maxsize=1)
def _phrasebook() -> list[dict]:
    p = DATA / "phrasebook.json"
    return [x for x in json.load(open(p, encoding="utf-8")) if x.get("checked")] if p.exists() else []


def phrase_examples(text: str, direction: str, limit: int = 6) -> list[str]:
    """Фразы разговорника Меметова (data/phrasebook.json, подтверждённые словарём) с общими словами:
    не меньше двух общих лемм или вся фраза-образец из одного слова совпала."""
    if direction == "ru-kt":
        key, lemmas = "ru_lemmas", ru_lemma_set(text)
    else:
        key, lemmas = "kt_lemmas", kt_lemma_set(text)
    scored = []
    for p in _phrasebook():
        common = lemmas & set(p[key])
        if len(common) >= 2 or (common and len(p[key]) == 1 and len(p["ru"].split()) > 1):
            scored.append((-len(common), len(p["ru"]), f"{p['ru']} — {p['kt']}"))
    return [s for *_, s in sorted(scored)[:limit]]


@lru_cache(maxsize=1)
def _nonstandard() -> list[tuple[re.Pattern, str, str]]:
    """data/nonstandard.tsv: образец<TAB>как правильно<TAB>пояснение."""
    out = []
    for line in (DATA / "nonstandard.tsv").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            pat, right, note = (line.split("\t") + ["", ""])[:3]
            out.append((re.compile(rf"(?<![а-яёъь]){pat}(?![а-яёъь])"), right, note))
    return out


def nonstandard(text: str) -> list[tuple[str, str, str]]:
    """Ненормативные формы в тексте: (найдено, как правильно, пояснение)."""
    low, hits = text.lower(), []
    for rx, right, note in _nonstandard():
        for m in rx.finditer(low):
            hits.append((m.group(0), right, note))
    return list(dict.fromkeys(hits))


def russian_name(word: str) -> bool:
    """Русское имя, фамилия, отчество или название места из словаря pymorphy (Фёдор, Печкин, Москва).
    Только словарные слова: для незнакомых pymorphy достраивает «имя» к чему угодно."""
    m = _morph()
    w = word.lower()
    if not m.word_is_known(w) and not m.word_is_known(w.replace("е", "ё")):
        return False
    for v in {w, w.replace("е", "ё")}:
        if m.word_is_known(v) and any({"Name", "Surn", "Patr", "Geox"} & set(p.tag.grammemes) for p in m.parse(v)):
            return True
    return False


# Словари основы проекта: Qırım Tilim (и его варианты написания), орфографический (imla) и орфоэпический словари,
# словари Сейрана оджа. Имена, топонимы и ручные добавки — вспомогательные списки, не словари: слово с такой леммой
# проходит только с заглавной буквы.
BASE_SRC = frozenset({"qt", "qt-variant", "imla", "orthoepic", "seyran"})
NAME_SRC = frozenset({"names", "toponyms", "places"})
# буквы соседних алфавитов, которых нет в крымскотатарской кириллице, → как пишется у нас
FOREIGN = {"қ": "къ", "ғ": "гъ", "ң": "нъ", "ә": "е", "ө": "ё", "ү": "ю", "ұ": "у", "һ": "х", "і": "и", "ї": "и",
           "є": "е", "ў": "у", "ҡ": "къ", "ҫ": "с", "ӓ": "е", "ӧ": "ё", "ӱ": "ю", "ҙ": "з", "ҹ": "дж", "ӊ": "нъ"}
# латиница, похожая на кириллицу (печать с подменой букв)
HOMO = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у", "k": "к", "m": "м", "h": "н", "t": "т",
        "b": "в", "i": "і"}
_TOKEN = re.compile(r"[A-Za-zА-Яа-яЁё" + "".join(FOREIGN) + "".join(FOREIGN).upper() + r"]+(?:-[A-Za-zА-Яа-яЁё"
                    + "".join(FOREIGN) + "".join(FOREIGN).upper() + r"]+)*")


@lru_cache(maxsize=1)
def base_lexicon() -> dict[str, tuple[set, int, str]]:
    """лемма → (источники, частота в корпусе, толкование) по data/lexicon.json."""
    out = {}
    for e in json.loads((DATA / "lexicon.json").read_text(encoding="utf-8")):
        src = set(e.get("src") or [])
        old = out.get(e["lemma"])
        if old:
            src |= old[0]
        out[e["lemma"]] = (src, max(e.get("freq") or 0, old[1] if old else 0), e.get("gloss") or (old[2] if old else ""))
    return out


def in_base(lemma: str | None) -> bool:
    """Лемма есть в словарях основы. Ручные междометия (эх, ха, фу — в словарях их нет) тоже проходят."""
    e = base_lexicon().get(lemma or "")
    return bool(e and (e[0] & BASE_SRC or ("manual" in e[0] and "междометие" in (e[2] or ""))))


def _lev(a: str, b: str, cap: int) -> int:
    """Расстояние Левенштейна с отсечкой: больше cap → cap + 1."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


@lru_cache(maxsize=1)
def _base_by_len() -> dict[int, list[tuple[str, int]]]:
    out: dict[int, list[tuple[str, int]]] = {}
    for lemma, (src, freq, _) in base_lexicon().items():
        if src & BASE_SRC and not lemma.startswith("-"):
            out.setdefault(len(lemma), []).append((lemma, freq))
    return out


def nearest_base(word: str, k: int = 3, cap: int | None = None) -> list[str]:
    """Ближайшие леммы словарей основы к слову: сначала по расстоянию, потом по частоте. Ищется и само слово,
    и его начала (слово с аффиксами: пенджереден → пенджере) — у начала расстояние считается до леммы целиком."""
    word = word.lower()
    cap = cap if cap is not None else (1 if len(word) <= 4 else 2 if len(word) <= 7 else 3)
    by_len = _base_by_len()
    best: dict[str, tuple] = {}
    probes = [word] + [word[:i] for i in range(len(word) - 1, 3, -1)]
    for n, probe in enumerate(probes):
        for L in range(len(probe) - cap, len(probe) + cap + 1):
            for lemma, freq in by_len.get(L, ()):
                d = _lev(probe, lemma, cap)
                if d <= cap:
                    key = (d + (1 if n else 0), -freq)       # отрезанный хвост — чуть дальше
                    if lemma not in best or key < best[lemma]:
                        best[lemma] = key
        if n >= 3:
            break
    return [l for l, _ in sorted(best.items(), key=lambda x: x[1])[:k]]


def _gloss(lemma: str) -> str:
    g = (base_lexicon().get(lemma) or (set(), 0, ""))[2] or ""
    return g.split(";")[0].strip()[:40]


def _foreign_fix(w: str) -> str | None:
    """Слово с буквами чужого алфавита или латиницей вперемешку с кириллицей → исправленное написание."""
    low = w.lower()
    has_cyr = any("а" <= c <= "я" or c == "ё" for c in low)
    if not any(c in FOREIGN for c in low) and not (has_cyr and any("a" <= c <= "z" for c in low)):
        return None
    out = "".join(FOREIGN.get(c, HOMO.get(c, c) if has_cyr else c) for c in low)
    return out


def check_kt(text: str, strict: bool = True) -> list[str]:
    """Слова крымскотатарского текста, которые надо проверить: ненормативные формы (data/nonstandard.tsv), буквы
    чужих алфавитов, слова, чьей леммы нет в словарях основы (strict; без strict — только без корня вовсе), и формы
    с нарушением гармонии/чередований. Догадки анализатора о незнакомых словах (сложное слово, заимствование,
    ошибка распознавания, склейка) при strict словарным словом не считаются — переводчик их выдумывает чаще всего."""
    an = default()
    hits = nonstandard(text)
    bad = [f"{w} — ненормативно, правильно: {right} ({note})" for w, right, note in hits]
    flagged = {x for w, _, _ in hits for x in w.split()}
    seen = set()
    # имена: с заглавной буквы не в начале предложения (Федор, Матроскин) — не ошибка, если корня нет
    mid_caps = {m.group(1) for m in re.finditer(r"(?<=[\s,;:«\"(—-])([А-ЯЁ][а-яёъь]+)", text)
                if not re.search(r"(^|[.!?…]\s*[«\"—-]?\s*)$", text[:m.start(1)])}
    for w in _TOKEN.findall(text):
        if w.lower() in flagged or w in seen:
            continue
        seen.add(w)
        fix = _foreign_fix(w)
        if fix is not None:
            bad.append(f"{w} — буквы не из крымскотатарского алфавита → {fix}")
            continue
        if not any("а" <= c <= "я" or c == "ё" for c in w.lower()):
            continue                                   # латинское слово целиком — не наша забота
        capital = w[0].isupper()
        res = an.analyze(w, 5)
        top = res[0] if res else None
        if top and top.segments and top.segments[0].id == "detached":
            bad.append(f"{w} — аффикс отдельно от слова ({top.segments[0].ru}): пишется слитно с предыдущим словом")
            continue
        if top and top.lemma is not None and any(
                n.startswith(("гармония", "звонкость", "без выпадения")) or "не выпадает" in n for n in top.notes):
            fx = _better_form(w, top, any_form=True)
            bad.append(f"{w} — {top.morphs}: {'; '.join(top.notes)}" + (f" → правильно: {fx}" if fx else ""))
            continue
        ok = [a for a in res[:3] if a.lemma is not None and (in_base(a.lemma) if strict else True)
              and not (strict and any("вероятно" in n or "сложное слово" in n or "склейка" in n for n in a.notes))]
        if ok:
            a = ok[0]
            if len(a.segments) > 1 and (fx := _better_form(w, a)):
                bad.append(f"{w} — {a.lemma} {a.gloss.split('-', 1)[-1]}: обычно пишется {fx}")
            continue
        if w not in mid_caps and (fx := _hard_g_k(w)) is not None:
            bad.append(f"{w} — «г»/«к» вместо «гъ»/«къ» перед а, о, у, ы → правильно: {fx}")
            continue
        # имена: только с заглавной буквы — само слово или основа перед аффиксом (Печкин-нен, Москвагъа)
        if capital and w in mid_caps:
            continue
        if capital:
            stems = [w.split("-")[0]] + [to_surface(a.root) for a in res if a.root]
            if any((base_lexicon().get(s.lower()) or (set(),))[0] & NAME_SRC or russian_name(s) for s in stems):
                continue
            if any((base_lexicon().get(a.lemma or "") or (set(),))[0] & NAME_SRC for a in res):
                continue
        sugg = []
        if (o := an.ocr_suggest(w, min_freq=3)) and (oa := an.analyze(o, 1)) and in_base(oa[0].lemma):
            sugg.append(o)
        sugg += [f"{l} ({g})" if (g := _gloss(l)) else l for l in nearest_base(w, k=4)]
        why = "корня нет в словаре" if not top or top.lemma is None else             f"разобрано как «{top.lemma}», но этого слова нет в словарях основы"
        bad.append(f"{w} — {why}" + (f"; ближе всего: {', '.join(dict.fromkeys(sugg))}" if sugg else ""))
    return bad


_G_K_BEFORE_BACK = re.compile(r"[гкГК](?=[аоуыАОУЫ])")


def _hard_g_k(w: str) -> str | None:
    """Частая ошибка по-русски: «г»/«к» вместо «гъ»/«къ» перед гласной заднего ряда (къалган → къалгъан,
    япкан → япкъан). Вставляем «ъ» в одно или все такие места; годится, если получилось словарное слово."""
    an = default()
    spots = [m.start() for m in _G_K_BEFORE_BACK.finditer(w)]
    if not spots or len(spots) > 4:
        return None
    variants = [w[:i + 1] + "ъ" + w[i + 1:] for i in spots]
    allx = w
    for i in reversed(spots):
        allx = allx[:i + 1] + "ъ" + allx[i + 1:]
    for v in dict.fromkeys(variants + [allx]):
        a = an.analyze(v, 1)
        if a and is_known(a[0]) and in_base(a[0].lemma) and not any("вероятно" in n for n in a[0].notes):
            return v
    return None


def _better_form(w: str, a, any_form: bool = False) -> str | None:
    """Синтез той же формы (лемма + те же аффиксы). any_form — для слов с нарушением: лучший синтез, если он
    другой; иначе — только когда синтезированная форма встречается в корпусе, а исходная нет (аякъы → аягъы)."""
    from .generate import _corpus_freq, generate
    if a.lemma is None or any(s.id in ("irr", "") or s.id.startswith("aux") for s in a.segments[1:]):
        return None
    try:
        g = generate(a.lemma, [i for _, i in a.path], top=1)
    except Exception:
        return None
    if not g or g[0].form == w.lower():
        return None
    if any_form:
        return g[0].form
    freq = _corpus_freq()
    return g[0].form if g[0].freq >= 3 and freq.get(w.lower(), 0) == 0 else None


# ------------------------------------------------------------------ вызов Claude

class Translator:
    def __init__(self, model: str = MODEL, effort: str = "medium"):
        _load_env()
        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort

    def _ask(self, messages: list[dict]) -> tuple[str, dict]:
        system = [
            {"type": "text", "text": INSTRUCTIONS},
            {"type": "text", "text": "Справочник грамматики:\n\n" + _grammar(), "cache_control": {"type": "ephemeral"}},
        ]
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"Модель отказалась переводить: {resp.stop_details}")
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        u = resp.usage
        usage = {"input": u.input_tokens, "output": u.output_tokens,
                 "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0}
        return text, usage

    def translate(self, text: str, direction: str = "kt-ru", task: str = "") -> Translation:
        if direction not in ("kt-ru", "ru-kt"):
            raise ValueError("direction: kt-ru или ru-kt")
        ctx = kt_context(text) if direction == "kt-ru" else ru_context(text)
        task = ("Переведи с крымскотатарского на русский." if direction == "kt-ru" else
                "Переведи с русского на крымскотатарский.") + (f"\n\n{task}" if task else "")
        mat, keys = materials(text, direction)
        user = f"{task}\n\n<справка>\n{ctx}\n</справка>\n\n{mat}<текст>\n{text}\n</текст>"
        messages = [{"role": "user", "content": user}]
        out, usage = self._ask(messages)
        if not out:
            raise RuntimeError("Модель вернула пустой ответ")
        result = Translation(text, direction, out, ctx, sections=keys, usage=usage)
        if direction == "ru-kt":
            bad = check_kt(out.split("Примечание:")[0])
            result.checked = bad
            if bad:
                draft_corr = [c for c in gi.pick_corrections(kt_lemmas=kt_lemma_set(out), limit=8) if c not in mat]
                extra = ("\n\nРазбор ошибок из уроков, где встречаются слова твоего перевода:\n" +
                         "\n".join(draft_corr)) if draft_corr else ""
                messages += [{"role": "assistant", "content": out},
                             {"role": "user", "content":
                              "Морфологический анализатор не узнал эти слова перевода:\n" + "\n".join(bad) + extra +
                              "\n\nПроверь их: если это ошибка (форма, гармония, неверное слово) — исправь; если "
                              "слово верное (имя, редкое слово, нет в словаре) — оставь. Ответь снова только "
                              "полным переводом в том же виде, что и раньше (и «Примечание:», если нужно)."}]
                out2, usage2 = self._ask(messages)
                if out2:  # пустой ответ на перепроверке — остаётся первый вариант
                    result.text, result.revised = out2, True
                result.usage = {k: usage[k] + usage2[k] for k in usage}
        return result


SUB_LINE = re.compile(r"^\s*([\d.]+\s*-->\s*[\d.]+)\s*\|\s*(.*)$")


def translate_subtitles(src, dst, direction: str = "ru-kt", chunk: int = 30, note: str = "", log=print):
    """Файл «начало --> конец | реплика» → тот же формат с переводом. Пишет dst по мере работы и продолжает
    с места остановки, если dst уже частично готов. Реплики, целиком набранные заглавными (ПЕСНЯ, МУЗЫКА), —
    ремарки: переводятся, но остаются заглавными."""
    from pathlib import Path
    rows = [m.groups() for line in Path(src).read_text(encoding="utf-8").splitlines() if (m := SUB_LINE.match(line))]
    done = []
    if Path(dst).exists():
        done = [m.groups() for line in Path(dst).read_text(encoding="utf-8").splitlines() if (m := SUB_LINE.match(line))]
    tr = Translator()
    task = ("Это реплики мультфильма для озвучивания (дубляжа). Переводи живой разговорной речью персонажей; длина "
            "перевода — примерно как у оригинала, чтобы уложиться во время реплики. Песни и стихи — по смыслу, "
            "стараясь сохранить ритм. Ремарки заглавными буквами переводи тоже заглавными. " + note +
            " Ответь строками в том же виде «номер| перевод», по одной на каждую реплику, все номера, без пропусков "
            "и без пояснений; «Примечание:» — только одно, в самом конце, если очень нужно.")
    out = open(dst, "a", encoding="utf-8")
    for start in range(len(done), len(rows), chunk):
        part = rows[start:start + chunk]
        prev = rows[max(0, start - 8):start]
        prev_tr = done[max(0, start - 8):start]
        ctx_prev = ""
        if prev_tr:
            ctx_prev = "Предыдущие реплики и их перевод (для связности, не переводить):\n" + "\n".join(
                f"{p[1]} → {q[1]}" for p, q in zip(prev, prev_tr)) + "\n\n"
        numbered = "\n".join(f"{i + 1}| {t}" for i, (_, t) in enumerate(part))
        r = tr.translate(numbered, direction, task=ctx_prev + task)
        got = {}
        for line in r.text.split("Примечание:")[0].splitlines():
            m = re.match(r"^\s*(\d+)\s*\|\s*(.*)$", line)
            if m:
                got[int(m.group(1))] = m.group(2).strip()
        for i, (ts, t) in enumerate(part):
            k = got.get(i + 1) or f"[нет перевода] {t}"
            out.write(f"{ts} | {k}\n")
            done.append((ts, k))
        out.flush()
        log(f"{start + len(part)}/{len(rows)}  пропущено {sum(1 for i in range(len(part)) if i + 1 not in got)}, "
            f"анализатор: {len(r.checked)}{' (перепроверено)' if r.revised else ''}, токены {r.usage}")
    out.close()


def main():
    """python -m ct_morph.translator [--ru-kt] "текст"   (по умолчанию КТ → РУ; -v — показать справку)"""
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    direction = "ru-kt" if "--ru-kt" in sys.argv else "kt-ru"
    text = " ".join(args) or sys.stdin.read()
    r = Translator().translate(text, direction)
    if "-v" in sys.argv:
        print(r.context, end="\n\n")
        print("[параграфы пособия: " + (", ".join(r.sections) or "—") + "]", end="\n\n")
    print(r.text)
    if r.checked:
        print(f"\n[анализатор не узнал: {'; '.join(r.checked)}" + ("; перевод перепроверен]" if r.revised else "]"))
    u = r.usage
    print(f"[токены: вход {u['input']}, из кэша {u['cache_read']}, выход {u['output']}]")


if __name__ == "__main__":
    main()


# ------------------------------------------------------------------ сверка значений с оригиналом

# служебные и «лёгкие» слова: их значение с русской репликой не сверяется
MEANING_SKIP = frozenset("""этмек олмакъ эмек экен эди иди бар ёкъ дегиль де да ве амма лякин я исе ичюн киби
сонъ эвель иле къадар бу шу о ол бир эр не ким насыл нечюн айды эбет энди даа пек ки мы ми эм эгер чюнки
иште ана мына яни эх ах ой эй ха фу хм ыхы шей чокъ мында анда шунда бойле ойле шойле""".split())
# вспомогательные глаголы: после деепричастия (алып кетти, айтып къойды, бара берди) — грамматика, не лексика
AUX_VERBS = frozenset("""кетмек къалмакъ алмакъ бермек кельмек къоймакъ чыкъмакъ юрьмек отурмакъ турмакъ бакъмакъ
башламакъ бильмек битирмек ташламакъ атмакъ тюшмек ятмакъ бармакъ корьмек""".split())
# послеложные имена с принадлежностью: устюнде «на», ичинде «в», алтында «под», огюнде «перед», арасында «между»
POSTP_NOUNS = frozenset("усть ич алт ог арт ара янъ орта тыш тёпе".split())


@lru_cache(maxsize=1)
def _kt_meanings() -> dict[str, list[str]]:
    """лемма КТ → значения из словарей основы: переводы Qırım Tilim (dict.json) и толкования лексикона
    (Qırım Tilim, орфографический/орфоэпический, Сейран оджа)."""
    out: dict[str, list[str]] = {}
    for k, v in _dict()["kt2ru"].items():
        out.setdefault(k, []).extend(v)
    for lemma, (src, _, gloss) in base_lexicon().items():
        if gloss and src & BASE_SRC:
            out.setdefault(lemma, []).extend(x.strip() for x in re.split(r"[;,]", gloss) if x.strip())
    return out


RU_STOP = frozenset("""и в во на с со к ко у о об от до за из по не ни же ли бы то а но да ну вот это как так что
или либо также тоже чем при для без над под про через он она оно они мы вы я ты себя свой тот этот кто который
кто-л что-л кем-л чем-л""".split())
# словарные пометки в толкованиях — не значения
GLOSS_LABELS = frozenset("""диал устар перен разг см ср напр книжн прост обл спец мед бот зоол церк ирон шутл бран
груб высок поэт уменьш ласк собир употр знач перен.""".split())
KT_PRON = frozenset("мен сен о биз сиз олар озь кендиси".split())


def _ru_lemmas(text: str) -> set[str]:
    m = _morph()
    out = set()
    for w in re.findall(r"[а-яё]+", text.lower().replace("ё", "е")):
        out |= {p.normal_form.replace("ё", "е") for p in m.parse(w)[:3]}
    return out - RU_STOP


@lru_cache(maxsize=200_000)
def _gloss_lemmas(lemma: str) -> frozenset:
    m = _morph()
    gl = set()
    for g in _kt_meanings().get(lemma, []):
        for w in re.findall(r"[а-яё]+", g.lower().replace("ё", "е")):
            gl.add(m.parse(w)[0].normal_form.replace("ё", "е"))
    return frozenset(w for w in gl - RU_STOP - GLOSS_LABELS if len(w) > 1)


RU_PREFIXES = ("пере", "при", "про", "под", "раз", "рас", "вы", "за", "на", "по", "от", "до", "об", "из", "вз", "у", "с")


def _deprefix(w: str) -> str:
    for p in RU_PREFIXES:
        if w.startswith(p) and len(w) - len(p) >= 4:
            return w[len(p):]
    return w


def _same_root(x: str, y: str) -> bool:
    """Общий корень: общее начало длиной в основу более короткого слова (без ь), от 3 до 5 букв — и то же
    без глагольной приставки (подумать — думать, подстрелить — стрелять)."""
    for a, b in ((x, y), (_deprefix(x), _deprefix(y)), (_deprefix(x), y), (x, _deprefix(y))):
        n = min(len(a.rstrip("ь")), len(b.rstrip("ь")), 5)
        if n >= 3 and a[:n] == b[:n] and min(len(a), len(b)) >= 4:
            return True
        # видовые пары глаголов: спасти — спасать, решить — решать, кончить — кончать (основа без окончания)
        sa, sb = _verb_stem(a), _verb_stem(b)
        if sa and sb and len(sa) >= 3 and (sa == sb or (len(sa) >= 4 and len(sb) >= 4 and sa[:4] == sb[:4])):
            return True
    return False


_VERB_END = re.compile(r"(?:ывать|ивать|ять|ать|ить|еть|уть|ыть|ти|чь)(?:ся|сь)?$")


def _verb_stem(w: str) -> str | None:
    m = _VERB_END.search(w)
    return w[:m.start()] if m else None


def check_meaning(kt: str, ru: str) -> list[str]:
    """Каждое знаменательное слово перевода — против русской реплики: хотя бы одно словарное значение его леммы
    (из словарей основы) должно совпасть со словом оригинала — прямо, по корню (жаль — жалко) или через словарь
    (слово оригинала → его переводы → их значения: пачкаться → булашмакъ → грязнить). Иначе — замечание со
    словарными значениями. Ловит слово «не по смыслу», которое проверка написания пропускает: ачынмакъ
    «раскрываться» вместо аджымакъ «жалеть», урмакъ «бить» вместо атмакъ «стрелять». Смотрятся три первых
    разбора слова (ич — «внутренность» и «пей!»). Замечание значит «проверить»: идиомы и вольный перевод
    сюда тоже попадут."""
    from .sentence import analyze_sentence
    d = _dict()
    ru_l = _ru_lemmas(ru)
    allowed = {k for r in ru_l for k in d["ru2kt"].get(r, ())}
    wide = set(ru_l)                                   # оригинал + значения словарных переводов его слов
    for k in allowed:
        wide |= _gloss_lemmas(k)
    bad = []
    prev = None
    for t in analyze_sentence(kt).tokens:
        p, prev = prev, t
        cands = [a for a in t.analyses[:3] if a.lemma]
        if not cands or t.best is None or t.best.lemma is None:
            continue
        lemmas = {a.lemma for a in cands}
        if lemmas & (MEANING_SKIP | KT_PRON) or (t.best.root_gloss or "") == "местоимение":
            continue
        pg = (p.best.gloss if p is not None and p.best is not None else "") or ""
        if t.best.lemma in AUX_VERBS and (pg.endswith("-CVB") or (pg.endswith("-PRS") and p.word[-1:] in "аеыийу")):
            continue
        if t.best.lemma in POSTP_NOUNS and "POSS" in (t.best.gloss or ""):
            continue
        if t.word.lower() == "коре" and "DAT" in pg:
            continue                    # послелог «согласно, по»: оларгъа коре
        if lemmas & allowed:
            continue
        if not any(_kt_meanings().get(l) for l in lemmas):
            continue                    # имя, междометие, слово без толкования — это дело check_kt
        gl = set().union(*(_gloss_lemmas(l) for l in lemmas))
        if gl & wide or any(_same_root(x, y) for x in gl for y in ru_l):
            continue
        a = t.best
        sugg = sorted({k for r in ru_l for k in d["ru2kt"].get(r, ())[:2]} - lemmas)[:6]
        bad.append(f"{t.word} ({a.lemma}: {'; '.join(_kt_meanings().get(a.lemma, [])[:3])}) — нет в оригинале по смыслу"
                   + (f"; словарные переводы слов оригинала: {', '.join(sugg)}" if sugg else ""))
    return bad
