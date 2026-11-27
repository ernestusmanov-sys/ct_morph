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


def test_teacher_sheet_syntax():
    # 26.11: ошибки, найденные при подготовке листа для педагога
    from ct_morph.syntax import parse
    p = parse("Мен дюнь мектептен кеч къайттым.")
    assert "вакъыт" in p.words[1].detail
    p = parse("Бабам китапны окъуп битирген сонъ, бизге икяе айтты.")
    assert next(w for w in p.words if w.text == "икяе").role == "тамамлайыджы"
    p = parse("Балалар, тез келинъиз!")
    assert p.purpose.startswith("эмир") and p.words[1].role == "ал"


def test_article_rules_26_11():
    # -дай неизменяем (ташдай, кумюшдай, кедай), -чюн после мн. ч. (къырымлыларчюн)
    from ct_morph.analyzer import default, is_known
    an = default()
    for w in ("топдай", "кумюшдай", "ташдай"):
        a = an.analyze(w, 1)[0]
        assert a.segments[-1].gloss == "EQU" and is_known(a)
    assert an.analyze("къырымлыларчюн", 1)[0].morphs == "къырымлы+лар+чюн"


def test_productive_suffixes_split_26_11():
    # продуктивные -лы/-сыз/-лыкъ/-джы раскрываются до корня и без созвучия переводов (эвли «семейный» — эв «дом»)
    for w, parts in (("эвли", "эв ли"), ("ишсиз", "иш сиз"), ("заводджы", "завод джы"),
                     ("къырымлыларчюн", "къырым лы лар чюн"), ("мектеплилер", "мектеп ли лер"),
                     ("койлюлер", "кой лю лер"), ("кёйлюлер", "кёй лю лер")):
        assert " ".join(s.text for s in composition(w).segments) == parts, w
    for w in ("урлукъ", "ярлы"):          # омонимы корня, не производные
        assert len(composition(w).segments) == 1, w


def test_abil_al_and_back_verb_27_11():
    """-ал- без гармонии (эталмай 79, этэлме- 0 в корпусе) и «уймакъ» против «уймек» (27.11)."""
    from ct_morph.analyzer import default, is_known
    an = default()
    for w, lemma in [("эталмады", "этмек"), ("бералмады", "бермек"), ("уймагъан", "уймакъ")]:
        a = an.analyze(w, 1)[0]
        assert a.lemma == lemma and is_known(a), (w, a.lemma, a.notes)


def test_oov_batch_27_11():
    """Имена целиком против разбора с нарушением гармонии; топонимы; -ыб; саат обоих рядов; эмри (КРУ 2017)."""
    from ct_morph.analyzer import default, is_known
    an = default()
    for w, lemma in [("али", "али"), ("сабри", "сабри"), ("акъьярда", "акъьяр"), ("кремлнинъ", "кремл"),
                     ("алыб", "алмакъ"), ("деб", "демек"), ("сааттен", "саат"), ("эмринен", "эмир"),
                     ("ниярнынъ", "нияр"), ("такъикъатнынъ", "такъикъат")]:
        a = an.analyze(w, 1)[0]
        assert a.lemma == lemma and is_known(a), (w, a.lemma, a.notes)


def test_verbalized_root_27_11():
    """Глагол от имени на -ла/-лаш/-лан раскладывается до корня-имени; омонимы (агъламакъ ≠ агъ «сеть») — нет."""
    from ct_morph.analyzer import composition
    for w, root, parts in [("якъынлашты", "якъын", "якъын+лаш+ты"), ("ишледи", "иш", "иш+ле+ди"),
                           ("хачланмакъ", "хач", "хач+лан+макъ"), ("тамамлады", "тамам", "тамам+ла+ды"),
                           ("агълады", "агъла", "агъла+ды"), ("айланды", "айлан", "айлан+ды"),
                           ("къокъланды", "къокълан", "къокълан+ды")]:
        c = composition(w)
        assert c.root == root and "+".join(s.text for s in c.segments) == parts, (w, c.root, c.segments)
