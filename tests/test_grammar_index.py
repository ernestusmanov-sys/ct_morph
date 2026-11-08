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
