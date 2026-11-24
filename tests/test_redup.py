"""Повторы и усилительные формы, которых нет в словаре (24.11)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ct_morph.analyzer import default, is_known  # noqa: E402


@pytest.mark.parametrize("word,lemma", [("тым-тынч", "тынч"), ("чып-чыплакъ", "чыплакъ"), ("юм-юмшакъ", "юмшакъ")])
def test_intensive(word, lemma):
    a = default().analyze(word, 1)[0]
    assert is_known(a) and a.lemma == lemma and a.segments[0].gloss == "INTENS"


@pytest.mark.parametrize("word", ["ломбыр-ломбыр", "гумбур-гумбур", "шанъгъыр-шунъгъур"])
def test_ideophone(word):
    a = default().analyze(word, 1)[0]
    assert is_known(a) and a.segments[0].gloss == "IDEO"


def test_dictionary_and_affixed_untouched():
    an = default()
    assert an.analyze("къап-къара", 1)[0].lemma == "къап-къара"
    assert an.analyze("бири-бирине", 1)[0].lemma == "бир"
