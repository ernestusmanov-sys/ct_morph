import pytest

from ct_morph import corpus_choice as cc

RU = "Я скоро вернусь, что-нибудь вкусненькое подстрелю."
need_index = pytest.mark.skipif(not cc.CACHE.exists(), reason="нет data/corpus_lemmas.pkl (python -m ct_morph.corpus_choice build)")


def test_ru_keys_diminutive_and_prefix():
    assert "вкусный" in cc._ru_keys("вкусненький")
    assert "стрелять" in cc._ru_keys("подстрелить")


def test_first_sense():
    assert cc._first_has("лезетли", "вкусный")
    assert not cc._first_has("татлы", "вкусный")      # татлы — 1. сладкий


@need_index
def test_tatly_flagged_lezetli_not():
    bad = {c.lemma: c for c in cc.choices("Тезден къайтарым, бир татлы шей атып кетиририм.", RU)}
    assert bad["татлы"].flag and "лезетли" in bad["татлы"].flag
    good = {c.lemma: c for c in cc.choices("Тезден къайтарым, бир лезетли шей атып кетиририм.", RU)}
    assert not good["лезетли"].flag


@need_index
def test_index_lemmatized():
    assert cc.freq("лезетли") > 100 and cc.freq("атмакъ") > 1000
    assert len(cc.examples("лезетли", ["шей"], k=2)) == 2


@need_index
def test_rare_form_flagged():
    # быйыкълар — 0 в корпусе (мыйыкълар 7); «бахытсыз» сюда не годится: это живое старое написание (159 раз)
    ch = cc.choices("Иште быйыкълар, панджалар ве къуйрукъ.", "Вот усы, лапы и хвост.")
    # 26.11: в расширенном корпусе быйыкъ встречается 3 раза (мыйыкъ — 849) — предупреждение может прийти как
    # «почти нет в корпусе» или как «первое значение — у мыйыкъ»; важно, что вариант помечен и подсказан мыйыкъ
    assert any(c.word == "быйыкълар" and ("корпусе" in c.flag or "мыйыкъ" in c.flag) for c in ch)
    assert not any("корпусе" in c.flag for c in cc.choices("Печкин келе.", "Печкин идёт."))   # имя
