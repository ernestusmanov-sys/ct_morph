"""Крымскотатарская кириллица → латиница (обратное к latcyr.py).

По одной кириллице ö/ü не отличить от o/u (кок = kök, но кон = qon? нет — бугунь = bugün: первое у твёрдое,
второе мягкое), это свойство слова. Поэтому как у настоящих конвертеров:
  1) слово целиком в словаре (data/cyrlat_dict.tsv: орфоэпический словарь + орфографический словарь Меметова
     2014, ~25,6 тыс. пар) → латиница из словаря;
  2) иначе анализатор находит основу; латиница основы — из словаря (по лемме), аффиксы транслитерируются по
     гармонии последней гласной основы (китабым → kitab + ım, козьлерим → köz + lerim);
  3) незнакомое — правила: къ→q, гъ→ğ, нъ→ñ, дж→c, е в начале/после гласной → ye, ё/ю/я → yo/yu/ya в начале
     и после гласной, ö/ü после согласной; я после к/г/л → â; о/у → ö/ü, если в слове ь или дальше мягкая
     гласная (е, и, э) и нет твёрдых (ы, а).

    from ct_morph.cyrlat import cyr2lat
    cyr2lat("Мен койге кеттим.")
Проверка: eval/cyrlat_eval.py (словарь, текст Википедии туда-обратно).
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

VOW = "аеёиоуыэюя"
LAT_FRONT = set("eiöü")
LAT_VOW = set("aeıioöuüâ")
MAP = {"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ж": "j", "з": "z", "и": "i", "й": "y", "к": "k",
       "л": "l", "м": "m", "н": "n", "п": "p", "р": "r", "с": "s", "т": "t", "ф": "f", "х": "h", "ц": "ts",
       "ч": "ç", "ш": "ş", "щ": "şç", "ы": "ı", "э": "e", "ъ": "", "ь": ""}
TOKEN = re.compile(r"[А-ЯЁа-яё]+(?:-[А-ЯЁа-яё]+)*")
_DICT_PATH = os.path.join(os.path.dirname(__file__), "data", "cyrlat_dict.tsv")          # установленный пакет
if not os.path.exists(_DICT_PATH):                                                        # рабочий проект
    _DICT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "cyrlat_dict.tsv")


@lru_cache(maxsize=1)
def _dict() -> dict[str, str]:
    d = {}
    if os.path.exists(_DICT_PATH):
        for line in open(_DICT_PATH, encoding="utf-8"):
            if line.startswith("#") or "\t" not in line:
                continue
            c, l = line.rstrip("\n").split("\t", 1)
            d.setdefault(c, l.replace("’", "").replace("'", ""))
    return d


def _rules(low: str, front: bool | None = None, after: str = "") -> str:
    """Побуквенно по правилам; front — ряд для о/у/ё/ю (None — определить по самому слову); after — чем
    кончается основа перед этим куском (для аффикса: после согласной/ь е, ю, я — не «начало слова»)."""
    fallback = front is None
    if front is None:
        hard = re.search(r"[ыа]|къ|гъ", low)
        front = bool(re.search(r"ь|[еиэ]", low)) and not hard or bool(re.search(r"ь", low) and not hard)
        if front and _russian(low):          # русское/интернациональное слово: о, у без смягчения
            front = False
    out, i, n = [], 0, len(low)
    nv = len(re.findall(f"[{VOW}]", after))   # гласных до этого куска (в основе)
    while i < n:
        c = low[i]
        nxt = low[i + 1] if i + 1 < n else ""
        prev = low[i - 1] if i else after[-1:]
        start = (i == 0 and not after) or prev in VOW or prev in "ъ-"
        if c in "кгн" and nxt == "ъ":
            out.append({"к": "q", "г": "ğ", "н": "ñ"}[c])
            i += 2
            continue
        if c == "д" and nxt == "ж":
            out.append("c")
            i += 2
            continue
        last_v = next((ch for ch in reversed("".join(out)) if ch in LAT_VOW), "")
        if c == "о":
            # исконное o/ö — только в первом слоге; дальше — заимствование (регион, концерт)
            out.append("ö" if front and nv == 0 else "o")
        elif c == "у":
            # в не первом слоге у/ü — по губной гармонии от предыдущей гласной (козюм, болюшмек)
            if nv == 0 or not fallback:          # первый слог или аффикс: ряд известен (из основы)
                out.append("ü" if front else "u")
            else:                                # не первый слог незнакомого слова: губная гармония
                out.append("ü" if last_v and last_v in "öü" else "u")
        elif c == "ё":
            out.append(("y" if start else "") + ("ö" if front or not start else "o"))
        elif c == "ю":
            out.append(("y" if start else "") + ("ü" if front or not start else "u"))
        elif c == "я":
            out.append("â" if not start and prev in "кгл" else "ya")
        elif c == "е":
            out.append("ye" if start else "e")
        else:
            out.append(MAP.get(c, c))
        if c in VOW:
            nv += 1
        i += 1
    return "".join(out)


_KT_TAIL = re.compile(r"(лар|лер)?(ымыз|имиз|умыз|ыңыз|ынъыз|инъиз|ым|им|ынъ|инъ|ы|и|сы|си)?"
                      r"(нынъ|нинъ|ны|ни|на|не|нда|нде|ндан|нден|гъа|ге|къа|ке|да|де|та|те|дан|ден|тан|тен|нен)?$")


def _russian(low: str) -> bool:
    """Русское/интернациональное слово, в том числе с крымскотатарскими аффиксами (концертлер, колледжинде)."""
    try:
        from .analyzer import russian_word
    except Exception:
        return False
    if russian_word(low):
        return True
    stem = _KT_TAIL.sub("", low)
    return len(stem) >= 4 and stem != low and bool(russian_word(stem) or russian_word(stem + "ь"))


def _front_of(lat: str) -> bool:
    for ch in reversed(lat):
        if ch in LAT_VOW:
            return ch in LAT_FRONT
    return False


@lru_cache(maxsize=200_000)
def _word_lower(low: str) -> str:
    d = _dict()
    if low in d:
        return d[low]
    if "-" in low:
        return "-".join(_word_lower(p) for p in low.split("-"))
    try:
        from .analyzer import analyze
        a = analyze(low)[0]
    except Exception:          # анализатор недоступен — только правила
        a = None
    if a is not None and a.lemma is not None and len(a.segments) > 1:
        root = a.segments[0].text
        lem = a.lemma
        lem_lat = d.get(lem)
        stem_c = re.sub(r"(макъ|мек)$", "", lem) if a.cat == "V" else lem
        if lem_lat and a.cat == "V":
            lem_lat = re.sub(r"(maq|mek)$", "", lem_lat)
        if lem_lat:
            # общая часть основы леммы и поверхностной основы (китап / китаб-): латиница общей части — из словаря
            p = 0
            while p < min(len(stem_c), len(root)) and stem_c[p] == root[p]:
                p += 1
            lat_prefix_len = len(_rules(stem_c[:p], _front_of(lem_lat)))
            root_lat = lem_lat[:lat_prefix_len] + _rules(root[p:], _front_of(lem_lat), root[:p]) if p < len(root) \
                else lem_lat[:lat_prefix_len]
            rest = low[len(root):]
            return root_lat + _rules(rest, _front_of(root_lat), root)
    return _rules(low)


def _word(w: str) -> str:
    s = _word_lower(w.lower())
    if w.isupper() and len(w) > 1:
        return s.upper()
    if w[:1].isupper():
        return s[:1].upper() + s[1:]
    return s


def cyr2lat(text: str) -> str:
    return TOKEN.sub(lambda m: _word(m.group(0)), text)
