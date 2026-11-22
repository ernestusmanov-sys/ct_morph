"""
Орфография крымскотатарской кириллицы — то, что нужно морфологии.

* Составные буквы гъ, къ, нъ, дж — одна буква (tokenize).
* Гармония гласных: суффикс берёт задний (а, ы, у, о) или передний (е, и, ю, ё) вариант по последней гласной
  основы. По кириллице «о»/«у» бывают и o/u, и ö/ü (оке = öke) — поэтому у слов словаря признак берётся из
  латиницы орфоэпического словаря (lexicon.json), а функция back_vowel() — запасная эвристика для незнакомых.
* я, ю, ё, е после гласной или в начале слова — это «й + гласная»: окъу-я = окъу-й-а. Для разбора слово
  переводится во внутреннюю запись (to_internal), где эти буквы разложены; обратно — to_surface.
"""
from __future__ import annotations

import re

COMPOSITE = ("гъ", "къ", "нъ", "дж")
VOWELS = set("аыоуэеиёюя")
BACK = set("аыоуя")
FRONT = set("эеиёю")
# Глухие (после них суффикс начинается с т/къ/к, а не с д/гъ/г).
VOICELESS_END = ("къ", "п", "ф", "к", "т", "с", "ш", "ч", "х", "ц", "щ")

_WORD = re.compile(r"[а-яёъь]+(?:-[а-яёъь]+)*")


def tokenize(word: str) -> list[str]:
    """Буквы слова с учётом составных: «гъает» → гъ, а, е, т."""
    w = word.lower()
    out, i = [], 0
    while i < len(w):
        if w[i:i + 2] in COMPOSITE:
            out.append(w[i:i + 2])
            i += 2
        else:
            out.append(w[i])
            i += 1
    return out


def words(text: str) -> list[str]:
    """Слова текста в нижнем регистре (дефисные — целиком)."""
    return _WORD.findall(text.lower())


def to_internal(word: str) -> str:
    """я/ю/ё/е после гласной, ъ, ь или в начале слова → й + а/у/о/е. Остальное без изменений."""
    w = word.lower()
    out = []
    for i, ch in enumerate(w):
        prev = w[i - 1] if i else ""
        iotated = i == 0 or prev in VOWELS or prev in "ъь"
        # ъ внутри составной буквы (нъ, къ, гъ) — не разделительный знак: козюнъе = козь-юнъ-е, енъеджек = енъ-еджек
        if ch == "е" and prev == "ъ" and i >= 2 and w[i - 2] in "нкг":
            iotated = False
        if iotated and ch in "яюё":
            out.append("й" + {"я": "а", "ю": "у", "ё": "о"}[ch])
        elif iotated and ch == "е" and i > 0:
            out.append("йе")
        else:
            out.append(ch)
    return "".join(out)


def to_surface(internal: str) -> str:
    """Обратно к обычной записи: й + гласная после гласной/ъ/ь или в начале → я/ю/ё/е."""
    out = []
    i = 0
    s = internal
    while i < len(s):
        prev = out[-1][-1] if out else ""
        if s[i] == "й" and i + 1 < len(s) and s[i + 1] in "аоуе" and (not out or prev in VOWELS or prev in "ъь"):
            out.append({"а": "я", "у": "ю", "о": "ё", "е": "е"}[s[i + 1]])
            i += 2
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def last_vowel(word: str) -> str | None:
    for ch in reversed(word):
        if ch in VOWELS:
            return ch
    return None


def back_vowel(word: str) -> bool:
    """
    Задний ли ряд у последней гласной (эвристика по кириллице). о/у считаются передними (ö/ü), если в слове
    есть признаки переднего ряда: е, и, э, ё, ю, ь или к/г без ъ.
    """
    w = word.lower()
    v = last_vowel(w)
    if v is None:
        return True
    if v in "аыя":
        return True
    if v in "эеи":
        return False
    if v in "ёю":
        # В начале слова или после гласной ю/ё — это йу/йо, ряд по остальному слову.
        i = w.rfind(v)
        if i == 0 or w[i - 1] in VOWELS or w[i - 1] in "ъь":
            return not _front_marks(w)
        return False
    # о, у. В исконных словах ö бывает только в первом слоге: «о» дальше (бутерброд, телефон, завод) —
    # заимствование, аффиксы заднего ряда; так же «у» не в первом слоге без ь после неё (ü там пишут «ю»).
    i = w.rfind(v)
    if sum(ch in VOWELS for ch in w[:i]) > 0 and "ь" not in w[i:]:
        return True
    return not _front_marks(w)


def _front_marks(w: str) -> bool:
    if any(ch in w for ch in "еиэёюь"):
        return True
    return bool(re.search(r"[кг](?!ъ)", w))


def ends_voiceless(word: str) -> bool:
    w = word.lower().rstrip("ь")
    return w.endswith(VOICELESS_END)


def ends_vowel(word: str) -> bool:
    return bool(word) and word[-1] in VOWELS


def vowel_backness(seg: str) -> bool | None:
    """Ряд гласных суффикса: True — задний, False — передний, None — гласных нет (-м, -лар не в счёт)."""
    b = any(ch in BACK for ch in seg)
    f = any(ch in FRONT for ch in seg)
    if b and not f:
        return True
    if f and not b:
        return False
    return None
