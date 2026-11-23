"""Формы из сверки с «Правописом кримськотатарської мови» 2025 (eval/pravopis_check.py) — 23.11."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ct_morph.analyzer import analyze, is_known  # noqa: E402


@pytest.mark.parametrize("word,lemma,last", [
    ("онынъле", "о", "INS"), ("сенинъле", "сен", "INS"), ("менимле", "мен", "INS"),
    ("сенинъчюн", "сен", "FOR"), ("бунынъчюн", "бу", "FOR"), ("бабасыйле", "баба", "INS"),
    ("эмджесийле", "эмдже", "INS"), ("айтмакъчюн", "айтмакъ", "INF.FOR"),
])
def test_le_chun(word, lemma, last):
    """§3, §12.4: -ле (иле), -чюн (ичюн) с выпавшей гласной (поэт.; норма — раздельно), без гармонии."""
    a = analyze(word)[0]
    assert a.lemma == lemma and a.segments[-1].gloss == last


@pytest.mark.parametrize("word", ["дие", "диелим"])
def test_demek_di(word):
    """§12.1: demek → diye, diyelim."""
    assert analyze(word)[0].lemma == "демек"


@pytest.mark.parametrize("word,lemma", [("гонълю", "гонъюль"), ("гонълюм", "гонъюль"), ("къабри", "къабир"),
                                        ("къабири", "къабир"), ("метни", "метин"), ("бейти", "бейит")])
def test_syncope(word, lemma):
    """Выпадение гласной: гонъюль (ю после нъ = йу во внутренней записи); къабир/метин/бейит — обе формы."""
    a = analyze(word)[0]
    assert a.lemma == lemma and is_known(a)


@pytest.mark.parametrize("word", ["аллах", "бордж", "хадж"])
def test_lemmas(word):
    """§20 Allah; §37 borc, hac — конечное c не оглушается."""
    assert is_known(analyze(word)[0])
