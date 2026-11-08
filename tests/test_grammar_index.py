from ct_morph import grammar_index as gi


def keys(text, direction):
    f = gi.kt_features(text) if direction == "kt-ru" else gi.ru_features(text)
    return [s["key"] for s in gi.pick_sections(f, direction)]


def test_sections_loaded():
    s = gi.sections()
    assert len(s) >= 90 and "условн" in s["2.46"]["title"].lower()
    assert all("Yañı sözler" not in x["text"] for x in s.values())


def test_ru_features():
    f = gi.ru_features("Если завтра погода будет хорошая, мы поедем к морю.")
    assert {"if", "future"} <= f
    assert "must" in gi.ru_features("Ты должен прийти.")
    assert "gerund" in gi.ru_features("Прочитав письмо, он ушёл.")


def test_pick_ru():
    assert "2.46" in keys("Если ты придёшь, мы погуляем.", "ru-kt")
    assert "2.49" in keys("Нам нужно идти.", "ru-kt")


def test_pick_kt():
    assert "2.46" in keys("Эгер кельсенъ, барамыз.", "kt-ru")
    assert "2.60" in keys("Мен кельгенде, о кетти.", "kt-ru")


def test_corrections():
    from ct_morph.translator import ru_lemma_set
    hits = gi.pick_corrections(ru_lemmas=ru_lemma_set("Идёт дождь"))
    assert any("ягъмур ягъа" in h for h in hits)


def test_nonstandard():
    from ct_morph.translator import check_kt, nonstandard
    bad = check_kt("Эгер ярын хава яхшы болса, биз денъизге барабыз. Ягъмур кете.")
    text = " ".join(bad)
    assert "болса" in text and "олса" in text
    assert "хава" in text and "барабыз" in text and "ягъмур кете" in text
    # нормальный текст — без замечаний
    assert nonstandard("Эгер ярын ава яхшы олса, биз денъизге бараджакъмыз. Бизге къобыз чалдылар.") == []
    assert check_kt("Анамнынъ пиширген ашы пек лезетли эди.") == []


def test_dict_order():
    from ct_morph.translator import _dict
    d = _dict()["kt2ru"]
    assert d["бала"][0] == "ребёнок" and d["ана"][0] == "мать" and d["эгер"][0] == "если"
    assert d["болмакъ"][0].startswith("= олмакъ")


def test_phrasebook_examples():
    from ct_morph.translator import _phrasebook, phrase_examples
    assert len(_phrasebook()) > 1000
    ex = phrase_examples("Сколько стоит билет?", "ru-kt")
    assert ex and any("къадар" in e for e in ex)
