"""Тесты: орфография, разбор проверочного набора, свойства разбора."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ct_morph.analyzer import DATA, Analyzer  # noqa: E402
from ct_morph.orth import back_vowel, to_internal, to_surface, tokenize  # noqa: E402

sys.path.insert(0, str(ROOT / "eval"))
from evaluate import load_gold  # noqa: E402

GOLD = list(load_gold())


@pytest.fixture(scope="module", params=["model", "no-model"])
def an(request):
    return Analyzer(model_path=DATA / "model.json" if request.param == "model" else None)


def test_tokenize_composite_letters():
    assert tokenize("гъает") == ["гъ", "а", "е", "т"]
    assert tokenize("нъомре") == ["нъ", "о", "м", "р", "е"]
    assert tokenize("дждж") == ["дж", "дж"]


def test_internal_roundtrip():
    for w in ["яздым", "окъуя", "юрегим", "аягъы", "сёз", "ерде", "къоюн"]:
        assert to_surface(to_internal(w)) == w


def test_back_vowel_heuristic():
    assert back_vowel("татар") and back_vowel("сув")
    assert not back_vowel("эвлер") and not back_vowel("кель")


@pytest.mark.parametrize("word,lemmas,seg", GOLD, ids=[g[0] for g in GOLD])
def test_gold(an, word, lemmas, seg):
    best = an.analyze(word, 1)[0]
    assert best.lemma in lemmas
    if seg:
        assert best.morphs == seg


def test_segments_cover_word(an):
    for word, _, _ in GOLD:
        for a in an.analyze(word, 5):
            assert "".join(s.text for s in a.segments) == word


def test_unknown_root_still_shows_affixes(an):
    best = an.analyze("мустафагъа", 1)[0]
    assert best.segments[-1].gloss == "DAT"


@pytest.fixture(scope="module")
def an_model():
    return Analyzer()


@pytest.mark.parametrize("word,lemma,gloss", [
    ("къапымны", "къапы", "къапы-POSS.1SG-ACC"),        # къапы «дверь» — отдельное слово, не къап + POSS.3
    ("кунешийди", "кунеш", "кунеш-POSS.3-COP.PST"),      # кунеши эди → кунешийди
    ("аямамыз", "аямакъ", "ая-AOR.NEG.1PL"),             # отрицательный аорист 1 л. мн. ч.
    ("бармамыз", "бармакъ", "бар-AOR.NEG.1PL"),
    ("ливиялы", "ливия", "ливия-ADJ.HAVING"),            # незнакомый корень: X + -лы, а не X-л + POSS.3
    ("яшатмаз", "яшатмакъ", "яшат-AOR.NEG"),             # словарный понудительный глагол лучше яша-т
])
def test_fixes_15_11(an_model, word, lemma, gloss):
    a = an_model.analyze(word, 1)[0]
    assert ((a.lemma or a.root), a.gloss) == (lemma, gloss)
