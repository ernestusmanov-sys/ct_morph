"""«е» после составной буквы (нъ, къ, гъ) — не «йе» (козюнъе, енъеджек); мындан, акъкъындан — 22.11,
найдено по lex_missing фразеологии kt_core."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ct_morph.analyzer import analyze  # noqa: E402
from ct_morph.orth import to_internal, to_surface  # noqa: E402


@pytest.mark.parametrize("word,lemma", [("эвинъе", "эв"), ("ишинъе", "иш"), ("козюнъе", "козь"),
                                        ("тилинъе", "тиль"), ("эллеринъе", "эль")])
def test_dat_after_poss2sg_front(word, lemma):
    a = analyze(word)[0]
    assert a.lemma == lemma and [s.gloss for s in a.segments][-2:] == ["POSS.2SG", "DAT"]


@pytest.mark.parametrize("word,last", [("енъеджек", "FUT"), ("енъер", "AOR")])
def test_verb_en_mek(word, last):
    a = analyze(word)[0]
    assert a.lemma == "енъмек" and a.segments[-1].gloss == last


def test_internal_roundtrip():
    for w in ("козюнъе", "енъеджек", "ене", "къалье", "ярыкъ"):
        assert to_surface(to_internal(w)) == w
    assert to_internal("козюнъе") == "козюнъе"


@pytest.mark.parametrize("word,lemma", [("мындан", "мында"), ("акъкъындан", "акъ")])
def test_irregular_ablatives(word, lemma):
    assert analyze(word)[0].lemma == lemma
