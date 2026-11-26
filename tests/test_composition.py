"""Разбор по составу (26.11, замечания владельца по примеру для педагога)."""
from ct_morph.analyzer import composition


def test_derivative_down_to_root():
    assert composition("балачыкъларнынъ").morphs == "бала+чыкъ+лар+нынъ"
    assert composition("эвчикте").morphs == "эв+чик+те"          # двубуквенный корень — норма (эв, ич)


def test_correlative_verbs_keep_root():
    # Таирова 2016: огрен– огрет — залоговый аффикс неотделим, корень огрет-
    c = composition("огретиджилеримизге")
    assert c.morphs == "огрет+иджи+лер+имиз+ге" and "асыл фииль" in c.notes[-1]


def test_no_false_splits():
    for w in ("ялыгъа", "урлукъ", "отурма", "эшиткен"):
        assert composition(w).segments[0].text in ("ялы", "урлукъ", "отур", "эшит")


def test_ordinals():
    for w, m in (("бешинджи", "беш+инджи"), ("экинджи", "эки+нджи"), ("онунджы", "он+унджы")):
        assert composition(w).morphs == m
