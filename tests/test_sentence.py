import subprocess
import sys
from pathlib import Path

from ct_morph.sentence import analyze_sentence

ROOT = Path(__file__).resolve().parents[1]


def comp(text):
    return [c.section for c in analyze_sentence(text).compounds]


def test_compounds():
    assert comp("Мен о вакъыт мектепте окъуй эдим.") == ["§ 19"]
    assert comp("Мен бу шеэрге чокътан кельген эдим.") == ["§ 85"]
    assert comp("Вакътым олса, сизге барыр эдим.") == ["§ 59"]
    assert comp("Ярын бараджакъ эдик, амма ягъмур ягъды.") == ["§ 74"]
    assert comp("Ягъмур ягъмакъта эди.") == ["§ 84"]
    assert comp("Сен бу ишни япып оласынъмы?") == ["§ 39"]
    assert comp("Бу ишни япмакъ керек.") == ["§ 49"]
    assert comp("Китапны окъуп чыкътым.") == ["§ 35"]
    assert comp("Анамнынъ пиширген ашы пек лезетли эди.") == ["§ 21"]


def test_no_compound_across_punctuation():
    assert comp("Мен окъуй. Эди о да.") == []


def test_aux_and_pronouns():
    s = analyze_sentence("Олар эвде эдилер.")
    assert s.tokens[0].best.lemma == "о" and s.tokens[2].best.lemma == "эмек"


def test_function_words_locked():
    s = analyze_sentence("Яйлы ичюн насыл кетмек керек?")
    assert s.tokens[1].best.lemma == "ичюн"


def test_context_dev():
    out = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "eval" / "context_eval.py"), "0.5"],
                         capture_output=True, text=True, encoding="utf-8").stdout
    ok, n = map(int, out.split(":")[1].split("/"))
    assert ok >= 20, out


def test_syncope_lexical():
    from ct_morph.analyzer import default
    an = default()
    for w, lemma in (("бурну", "бурун"), ("вакъты", "вакъыт"), ("фикрим", "фикир"), ("огълумыз", "огъул")):
        a = an.analyze(w, 1)[0]
        assert a.lemma == lemma and not any("не выпадает" in n for n in a.notes), w
    assert any("без выпадения" in n for n in an.analyze("вакъыты", 1)[0].notes)
    assert any("не выпадает" in n for n in an.analyze("ягъмру", 1)[0].notes)


def test_textbook_nonstandard():
    from ct_morph.translator import nonstandard
    found = {w for w, _, _ in nonstandard("Ишиттим, торпакъ, кореджем, китти.")}
    assert found == {"ишиттим", "торпакъ", "кореджем", "китти"}
    assert nonstandard("Эшиттим, топракъ, кореджегим, кетти.") == []


def test_soft_sign_and_relative_adjective():
    from ct_morph.analyzer import default
    an = default()
    for w, lemma, gloss in (("суаллерге", "суаль", "суаль-PL-DAT"), ("мисаллер", "мисаль", "мисаль-PL"),
                            ("областта", "область", "область-LOC"), ("шеклинде", "шекиль", "шекиль-POSS.3-LOC"),
                            ("услюбий", "услюп", "услюп-ADJ.REL")):
        a = an.analyze(w, 1)[0]
        assert (a.lemma, a.gloss) == (lemma, gloss), w
        assert not any(n.startswith("гармония") for n in a.notes), w


def test_loanword_backness_comparative_names():
    from ct_morph.analyzer import default
    from ct_morph.translator import check_kt
    an = default()
    for w, gloss in (("бутербродны", "бутерброд-ACC"), ("телефонда", "телефон-LOC"), ("татлыракъ", "татлы-COMPAR"),
                     ("козюмни", "козь-POSS.1SG-ACC")):
        a = an.analyze(w, 1)[0]
        assert a.gloss == gloss and not a.notes, w
    bad = " ".join(check_kt("Сен ашайсынъ, Федор дайы. Мени Матроскин деп чагъыралар. Эвде дагъа бар, бир тане."))
    assert "федор" not in bad and "матроскин" not in bad
    assert "дагъа" in bad and "тане" in bad


def test_names():
    from ct_morph.analyzer import default
    an = default()
    a = an.analyze("Айшенинъ", 1)[0]
    assert (a.lemma, a.gloss, a.root_gloss) == ("айше", "айше-GEN", "женское имя")
    assert an.analyze("гульлер", 1)[0].lemma == "гуль"          # имя не вытесняет слово словаря


def test_names_sentence_start_and_affixes():
    """Имя в начале предложения и имя с падежным аффиксом (17.11): Федор — с е вместо ё,
    Матроскиннинъ — Матроскин + GEN, а не цельное «матроскиннинъ»."""
    from ct_morph.analyzer import default
    assert default().analyze("федор", 1)[0].lemma == "федор"
    t = analyze_sentence("Федор Простоквашинода яшай.").tokens
    assert t[0].best.lemma == "федор"
    for s, lemma, gloss in (("Матроскиннинъ сыгъыры бар.", "матроскин", "матроскин-GEN"),
                            ("Бугунь Матроскиннинъ сыгъыры бар.", "матроскин", "матроскин-GEN")):
        best = [x for x in analyze_sentence(s).tokens if x.word.startswith("матроскин")][0].best
        assert (best.lemma, best.gloss) == (lemma, gloss), s


def test_russian_names_not_flagged():
    from ct_morph.translator import check_kt
    assert check_kt("Федор дайы, сенде тек бир дане бутерброд бар эдими? Москвагъа бардыкъ.") == []
    assert any("сенъ" in b for b in check_kt("Къайдан биле сенъ?"))


def test_hard_g_k_misspelling():
    """«г»/«к» вместо «гъ»/«къ» перед а, о, у, ы (къалган, япкан; 17.11) — с подсказкой; орган, курган не трогаем."""
    from ct_morph.translator import check_kt
    assert any("правильно: къалгъан" in b for b in check_kt("Эвде кимсе къалган дегиль."))
    assert any("правильно: япкъан" in b for b in check_kt("О япкан иш."))
    assert any("правильно: Алгъан" in b for b in check_kt("Алган китабым."))
    assert check_kt("Орган ве курган.") == []


def test_unknown_words_marked():
    """Мусор распознавания и русские слова — честная пометка, а не выдуманный корень (оценка 14.11)."""
    from ct_morph.analyzer import UNK_NOISE, UNK_RUSSIAN, default
    an = default()
    for w in ("манасьшда", "эншгмеди", "къарьпш"):
        a = an.analyze(w, 1)[0]
        assert (a.lemma, a.morphs, a.root_gloss) == (None, w, UNK_NOISE), w
    a = an.analyze("обширный", 1)[0]
    assert (a.lemma, a.root_gloss) == (None, UNK_RUSSIAN)
    assert an.analyze("вячеслав", 1)[0].lemma == "вячеслав"            # русское имя — имя собственное
    assert an.analyze("балай", 1)[0].lemma is not None                 # словарные слова не задеты
    toks = analyze_sentence("Эншгмеди деди.").tokens
    assert toks[0].best.root_gloss == UNK_NOISE                         # большая буква в начале — не имя


def test_hyphen_pairs():
    """Слова через дефис: рифмованный повтор, незнакомая первая часть, русские слова (оценка 14.11)."""
    from ct_morph.analyzer import UNK_RUSSIAN, default, echo_pair
    an = default()
    a = an.analyze("союм-сопум", 1)[0]
    assert (a.lemma, a.segments[-1].gloss) == ("сой", "ECHO")
    assert an.analyze("акъча-макъча", 1)[0].lemma == "акъча"
    assert not echo_pair("сени", "мени") and not echo_pair("баба", "бала")    # два настоящих слова
    a = an.analyze("ага-къардашлыкънынъ", 1)[0]
    assert (a.lemma, a.segments[-1].gloss) == ("къардашлыкъ", "GEN")
    assert an.analyze("что-либо", 1)[0].root_gloss == UNK_RUSSIAN
    assert an.analyze("бири-бирине", 1)[0].lemma == "бир"


def test_bar_var_existential_vs_imperative():
    # оценка 16.11: «вар» в корпусе почти всегда «есть»; «иди» — только после дательного падежа
    from ct_morph.sentence import analyze_sentence

    def lemma(text, word):
        return next(t.best.lemma for t in analyze_sentence(text).tokens if t.word.lower() == word)
    assert lemma("Меним эки къардашым вар эди.", "вар") == "вар"
    assert lemma("Бизим койде бир мектеп бар.", "бар") == "бар"
    assert lemma("Мектепке вар, оджанъа айт.", "вар") == "вармакъ"
    assert lemma("Эвге бар!", "бар") == "бармакъ"
