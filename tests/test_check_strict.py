"""Строгая проверка перевода по словарям основы (translator.check_kt, 2026-11-16): догадки анализатора о
незнакомом слове словарным словом не считаются, чужие буквы ловятся, подсказка — из словарей основы."""
from ct_morph.translator import check_kt, in_base, nearest_base


def first(text):
    bad = check_kt(text)
    return bad[0] if bad else ""


def test_heuristic_lemma_is_not_dictionary():
    # «сложное слово на -хане» — догадка анализатора, в словарях основы такого слова нет
    assert "нет в словарях основы" in first("сувукъхане")
    assert "нет в словарях основы" in first("юлдаш")
    assert "ёлдаш" in first("юлдаш")


def test_lowercase_word_is_not_a_russian_name():
    # «пен» — фамилия в pymorphy; строчное «пендже» раньше проходило как имя с аффиксом
    assert "пендже" in first("пендже")


def test_foreign_letters():
    assert "къалпакъ" in first("қалпақ")
    assert "буквы не из" in first("кoрьмек")          # латинская o внутри кириллицы


def test_dictionary_words_and_names_pass():
    assert check_kt("Бутюн къопкъалар сютнен толу.") == []
    assert check_kt("Шарик Матроскиннен келди.") == []
    assert check_kt("Эх, сычан буздолапкъа кирди.") == []   # междометие из ручного списка проходит


def test_suggestions_from_base():
    assert in_base("пенджере") and not in_base("сувукъхане")
    assert "сычкъан" in nearest_base("чычкъан")


def test_non_strict_keeps_old_behaviour():
    assert check_kt("сувукъхане", strict=False) == []


def test_detached_affix():
    from ct_morph.analyzer import default
    a = default().analyze("нынъ", 1)[0]
    assert a.lemma is None and a.segments[0].id == "detached"
    assert default().analyze("тен", 1)[0].lemma == "тен"          # «тело» — словарное слово, не аффикс
    assert "слитно" in first("Арман нынъ колоннасы келди.")


def test_meaning_against_original():
    # 16.11: словарные слова не по смыслу — проверка написания их пропускала
    from ct_morph.translator import check_meaning
    ru = "И не жалко тебе зверюшек стрелять?"
    bad = " ".join(check_meaning("Айванчыкъларны урмагъа ачынмайсынъмы?", ru))
    assert "урмакъ" in bad and "ачмакъ" in bad
    flagged = [b.split(" ")[0] for b in check_meaning("Айванчыкъларны атмагъа языгъынъ кельмейми?", ru)]
    assert "атмагъа" not in flagged
    assert check_meaning("мени орман къоркъунчлы бир кучьнен чекип алса?",
                         "и меня в лес потянуло со страшной силой?") == []
