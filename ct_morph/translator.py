"""
Переводчик КТ ↔ РУ: Claude + морфологический анализатор + словарь Qırım Tilim.

КТ → РУ: каждое слово разбирается анализатором (лемма, аффиксы с их значениями), к лемме — переводы из словаря,
к предложению — подходящие фразеологизмы. Всё это Claude получает вместе с текстом.

РУ → КТ: к русским словам (pymorphy3) — кандидаты из словаря РУ→КТ с переводами обратно, фразеологизмы.
Готовый перевод проверяется анализатором: слово без корня в словаре или с нарушением гармонии отправляется
Claude на перепроверку (один круг).

Справочник грамматики (data/grammar_ref.md) входит в системную подсказку и кэшируется — его можно пополнять
материалами учебников.

Ключ: переменная ANTHROPIC_API_KEY или файл .env в корне проекта (в git не попадает).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache

import anthropic

from .analyzer import DATA, default
from .orth import words as kt_words

ROOT = DATA.parent
MODEL = "claude-opus-5-5"

INSTRUCTIONS = """Ты — переводчик с крымскотатарского на русский и с русского на крымскотатарский (кириллица,
современная литературная норма). Тебе дают текст и справку к нему: морфологический разбор каждого слова,
переводы из словаря Qırım Tilim и фразеологизмы.

Как работать:
- Справка надёжнее твоей памяти о крымскотатарском: опирайся на разбор и словарные переводы. Если в справке
  несколько разборов или значений, выбери подходящий по смыслу предложения.
- Слова без корня в словаре (имена, редкие слова, опечатки) переводи по смыслу или оставляй как есть
  (имена — в русской записи).
- Перевод на русский — естественный русский текст, а не подстрочник: переставь слова, передай причастные и
  деепричастные обороты придаточными, если так звучит лучше.
- Перевод на крымскотатарский — по грамматике из справочника: порядок SOV, гармония гласных, правильные
  аффиксы. Слова бери из словарных кандидатов; если подходящего нет — бери известное тебе слово и отметь это.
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
    checked: list[str] = field(default_factory=list)   # слова перевода, которые анализатор не узнал (РУ→КТ)
    revised: bool = False
    usage: dict = field(default_factory=dict)


# ------------------------------------------------------------------ справка к тексту

def kt_context(text: str) -> str:
    an, d = default(), _dict()
    lines, lemmas = [], set()
    for w in dict.fromkeys(kt_words(text)):
        res = an.analyze(w, 3)
        if not res:
            lines.append(f"{w}: разбора нет")
            continue
        parts = []
        for a in res[:2] if res[0].lemma else res[:1]:
            affixes = ", ".join(f"-{s.text} ({s.ru})" for s in a.segments[1:]) or "без аффиксов"
            tr = "; ".join(d["kt2ru"].get(a.lemma or "", [])[:5]) or "в словаре нет"
            parts.append(f"{a.lemma or '?'} [{affixes}] — {tr}" + (f" ⚠ {'; '.join(a.notes)}" if a.notes else ""))
            if a.lemma:
                lemmas.add(a.lemma)
        lines.append(f"{w}: " + "  |  ".join(parts))
    phrases = [p for p in d["phrases"] if len(p["kt_lemmas"]) >= 2 and set(p["kt_lemmas"]) <= lemmas][:8]
    out = "Разбор слов (лемма [аффиксы] — переводы леммы):\n" + "\n".join(lines)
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


def check_kt(text: str) -> list[str]:
    """Слова крымскотатарского текста, которые анализатор не узнал или разобрал с нарушением."""
    an, bad = default(), []
    for w in dict.fromkeys(kt_words(text)):
        res = an.analyze(w, 1)
        if not res or res[0].lemma is None:
            bad.append(f"{w} — корня нет в словаре")
        elif any(n.startswith(("гармония", "звонкость")) for n in res[0].notes):
            bad.append(f"{w} — {res[0].morphs}: {'; '.join(res[0].notes)}")
    return bad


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

    def translate(self, text: str, direction: str = "kt-ru") -> Translation:
        if direction not in ("kt-ru", "ru-kt"):
            raise ValueError("direction: kt-ru или ru-kt")
        ctx = kt_context(text) if direction == "kt-ru" else ru_context(text)
        task = "Переведи с крымскотатарского на русский." if direction == "kt-ru" else \
            "Переведи с русского на крымскотатарский."
        user = f"{task}\n\n<справка>\n{ctx}\n</справка>\n\n<текст>\n{text}\n</текст>"
        messages = [{"role": "user", "content": user}]
        out, usage = self._ask(messages)
        if not out:
            raise RuntimeError("Модель вернула пустой ответ")
        result = Translation(text, direction, out, ctx, usage=usage)
        if direction == "ru-kt":
            bad = check_kt(out.split("Примечание:")[0])
            result.checked = bad
            if bad:
                messages += [{"role": "assistant", "content": out},
                             {"role": "user", "content":
                              "Морфологический анализатор не узнал эти слова перевода:\n" + "\n".join(bad) +
                              "\n\nПроверь их: если это ошибка (форма, гармония, неверное слово) — исправь; если "
                              "слово верное (имя, редкое слово, нет в словаре) — оставь. Ответь снова только "
                              "полным переводом (и «Примечание:», если нужно)."}]
                out2, usage2 = self._ask(messages)
                if out2:  # пустой ответ на перепроверке — остаётся первый вариант
                    result.text, result.revised = out2, True
                result.usage = {k: usage[k] + usage2[k] for k in usage}
        return result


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
    print(r.text)
    if r.checked:
        print(f"\n[анализатор не узнал: {'; '.join(r.checked)}" + ("; перевод перепроверен]" if r.revised else "]"))
    u = r.usage
    print(f"[токены: вход {u['input']}, из кэша {u['cache_read']}, выход {u['output']}]")


if __name__ == "__main__":
    main()
