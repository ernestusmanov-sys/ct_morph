"""Формы из сверки с морфологией Меметова (монография) — 19.11."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ct_morph.analyzer import analyze  # noqa: E402


@pytest.mark.parametrize("word,lemma,last", [
    ("тапамаз", "тапмакъ", "impos.aor"), ("айтамам", "айтмакъ", "impos.aor.1sg"),
    ("барамамыз", "бармакъ", "impos.aor.1pl"), ("отурамам", "отурмакъ", "impos.aor.1sg"),
])
def test_impos_aorist(word, lemma, last):
    a = analyze(word)[0]
    assert a.lemma == lemma and a.segments[-1].id == last


@pytest.mark.parametrize("word", ["кендине", "кендинъе", "кендинден", "кендини"])
def test_kendi_pronominal_n(word):
    assert analyze(word)[0].lemma == "кенди"


@pytest.mark.parametrize("word,lemma", [("оларнынъки", "о"), ("оларнынъкинден", "о"), ("сенинъкини", "сен"),
                                        ("бизимкине", "биз"), ("сенинъкинден", "сен")])
def test_ki_with_case(word, lemma):
    a = analyze(word)[0]
    assert a.lemma == lemma and "KI" in [s.gloss for s in a.segments]


@pytest.mark.parametrize("word,lemma", [("пармагъым", "пармакъ"), ("отьмеги", "отьмек"), ("ирмагъы", "ирмакъ"),
                                        ("ахмакълар", "ахмакъ"), ("басамагъы", "басамакъ")])
def test_mak_nouns(word, lemma):
    """Существительные на -макъ/-мек (build_lexicon.NOUN_MAK) — не глаголы."""
    a = analyze(word)[0]
    assert a.lemma == lemma and a.cat == "N" and all(n.startswith("чередование") for n in a.notes)


@pytest.mark.parametrize("word,lemma", [("айтсана", "айтмакъ"), ("бакъсана", "бакъмакъ"), ("кельсене", "кельмек"),
                                        ("берсенъе", "бермек"), ("отурсанъа", "отурмакъ")])
def test_imp_sana(word, lemma):
    """-сана/-сене (-санъа/-сенъе) — 2 л. ед. повелит. с побуждением (23.11)."""
    a = analyze(word)[0]
    assert a.lemma == lemma and a.segments[-1].gloss == "IMP.2SG.EMPH"


@pytest.mark.parametrize("word,lemma,case", [("бунысы", "бу", "POSS.3"), ("шунысы", "шу", "POSS.3"),
                                             ("онысы", "о", "POSS.3"), ("бунысыны", "бу", "ACC"),
                                             ("шунысындан", "шу", "ABL")])
def test_bunysy(word, lemma, case):
    """бунысы/шунысы/онысы — «вот этот (из них)»: местоимение + н + POSS.3 (+ падеж) (23.11)."""
    a = analyze(word)[0]
    assert a.lemma == lemma and a.segments[-1].gloss == case
