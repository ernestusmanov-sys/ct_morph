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
from .analyzer import DATA, default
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


def check_kt(text: str) -> list[str]:
    """Слова крымскотатарского текста: ненормативные формы (data/nonstandard.tsv), слова, которые анализатор
    не узнал или разобрал с нарушением."""
    an = default()
    hits = nonstandard(text)
    bad = [f"{w} — ненормативно, правильно: {right} ({note})" for w, right, note in hits]
    flagged = {x for w, _, _ in hits for x in w.split()}
    # имена: с заглавной буквы не в начале предложения (Федор, Матроскин) — не ошибка, если корня нет
    names = {m.group(1).lower() for m in re.finditer(r"(?<![.!?…]\s)(?<!^)(?<=[\s,;:«\"(—-])([А-ЯЁ][а-яёъь]+)", text)}
    for w in dict.fromkeys(kt_words(text)):
        if w.lower() in flagged:
            continue
        res = an.analyze(w, 1)
        if not res or res[0].lemma is None:
            # основа без аффиксов из разбора незнакомого слова: Москва-гъа, Печкин-нен
            stems = [w] + [to_surface(a.root) for a in (res or []) if a.root]
            if not any(w.lower().startswith(n[:max(3, len(n) - 3)]) for n in names) and \
                    not any(russian_name(s) for s in stems):
                bad.append(f"{w} — корня нет в словаре")
        elif any(n.startswith(("гармония", "звонкость", "без выпадения")) or "не выпадает" in n for n in res[0].notes):
            fix = _better_form(w, res[0], any_form=True)
            bad.append(f"{w} — {res[0].morphs}: {'; '.join(res[0].notes)}" + (f" → правильно: {fix}" if fix else ""))
        elif len(res[0].segments) > 1 and (fix := _better_form(w, res[0])):
            bad.append(f"{w} — {res[0].lemma} {res[0].gloss.split('-', 1)[-1]}: обычно пишется {fix}")
    return bad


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
