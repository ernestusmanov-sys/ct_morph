"""
Неправильные формы местоимений: основа меняется (о → он-, мен → ман- перед -нъа), правилами их не вывести.
Слово → (лемма, [(сегмент, глосса, по-русски), …]).
"""
from __future__ import annotations

_CASES = [("нынъ", "GEN", "род. падеж"), ("ны", "ACC", "вин. падеж"), ("нъа", "DAT", "дат. падеж"),
          ("нда", "LOC", "мест. падеж"), ("ндан", "ABL", "исх. падеж")]


def _paradigm(lemma: str, stem: str) -> dict:
    out = {}
    for suf, g, ru in _CASES:
        out[stem + suf] = (lemma, [(stem, "PRON", ""), (suf, g, ru)])
    return out


IRREGULAR: dict[str, tuple[str, list[tuple[str, str, str]]]] = {}
for _lemma, _stem in (("о", "о"), ("бу", "бу"), ("шу", "шу")):
    IRREGULAR.update(_paradigm(_lemma, _stem))
for _lemma, _stem, _dat in (("мен", "мен", "манъа"), ("сен", "сен", "санъа")):
    IRREGULAR.update({
        _stem + "инъ": (_lemma, [(_stem, "PRON", ""), ("инъ", "GEN", "род. падеж")]),
        _stem + "и": (_lemma, [(_stem, "PRON", ""), ("и", "ACC", "вин. падеж")]),
        _dat: (_lemma, [(_dat[:2], "PRON", ""), ("нъа", "DAT", "дат. падеж")]),
        _stem + "де": (_lemma, [(_stem, "PRON", ""), ("де", "LOC", "мест. падеж")]),
        _stem + "ден": (_lemma, [(_stem, "PRON", ""), ("ден", "ABL", "исх. падеж")]),
    })
# «онынъ, оны, онъа, онда, ондан» пишутся через основу он-: о + н + падеж — разбор показывает «о» как лемму.
