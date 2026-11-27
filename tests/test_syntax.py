"""Синтаксический разбор (ct_morph/syntax.py): вид сложного предложения и члены простого."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ct_morph.syntax import parse  # noqa: E402

EVAL = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL))
from syntax_eval import check  # noqa: E402


def _gold(name):
    for line in open(EVAL / name, encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            yield tuple(line.rstrip("\n").split("\t"))


@pytest.mark.parametrize("text,exp", list(_gold("syntax_gold.tsv")) + list(_gold("syntax_heldout.tsv")))
def test_clause_types(text, exp):
    assert check(text, exp)[0]


def roles(text):
    return {w.text: w.role for w in parse(text).words}


def test_simple_members():
    r = roles("Бизим кучюк къардашым бугунь мектепке янъы китапны алып кетти.")
    assert r["къардашым"] == "муптеда" and r["кетти"] == "хабер" and r["алып"] == "хабер"
    assert r["Бизим"] == r["кучюк"] == r["янъы"] == "айырыджы"
    assert r["китапны"] == "тамамлайыджы" and r["бугунь"] == "ал" and r["мектепке"] == "ал"


def test_predicative_and_dash():
    assert roles("Мен оджам.") == {"Мен": "муптеда", "оджам": "хабер"}
    assert roles("Данияр — кедерли.") == {"Данияр": "муптеда", "кедерли": "хабер"}
    p = parse("Бу эв пек буюк.")
    assert {w.text: w.role for w in p.words}["эв"] == "муптеда"


def test_address_intro_and_one_member():
    p = parse("Али, бугунь мектепке бармакъ керек.")
    assert p.words[0].role == "хитап" and "шахыссыз" in p.structure
    p = parse("Эбет, биз де барырмыз.")
    assert p.words[0].role == "кириш сёз"
    assert "белли шахыслы" in parse("Китап ве дефтерлерни алдым.").structure
    assert parse("Сен не вакъыт келеджексинъ?").purpose.startswith("суаль")


def _real():
    # наборы из корпуса в пакет для коллег не входят (тексты) — тогда тестов этой группы просто нет
    names = [n for n in ("syntax_real.tsv", "syntax_real2.tsv", "syntax_real3.tsv") if (EVAL / n).exists()]
    for line in [x for n in names for x in open(EVAL / n, encoding="utf-8")]:
        if line.strip() and not line.startswith("#"):
            yield tuple(line.rstrip("\n").split("\t"))


@pytest.mark.parametrize("text,struct,roles", list(_real()))
def test_real_sentences_27_11(text, struct, roles):
    # сложные предложения из книг и статей: прямая речь, однородные сказуемые, обособленные обороты, виды «ки»
    from syntax_real import check as real_check
    ok, _, _, bad, _ = real_check(text, struct, roles)
    assert ok, bad


def test_fixes_27_11_aux_person_postp_modal():
    """Лицо у связки (окъуй эдим → подлежащее мен), догъру после дательного — послелог, модальные слова — вводные,
    наречие-признак — именное сказуемое (27.11)."""
    from ct_morph.syntax import parse
    cases = [("Мен китап окъуй эдим.", {"Мен": "муптеда", "китап": "тамамлайыджы"}),
             ("Керчектен, мен бильмей эдим.", {"Керчектен": "кириш сёз", "мен": "муптеда"}),
             ("О эвге догъру кетти.", {"догъру": "ярдымджы"}),
             ("Бельким, о ярын келир.", {"Бельким": "кириш сёз", "о": "муптеда"}),
             ("Догъру, бу иш къыйын.", {"Догъру": "кириш сёз", "иш": "муптеда", "къыйын": "хабер"})]
    for text, want in cases:
        got = {w.text: w.role for w in parse(text).words}
        for k, v in want.items():
            assert got[k] == v, (text, k, got[k], v)


def test_fixes_27_11_real300_press():
    """Разбор прессы real300 131–200: «О,» — подлежащее; изафет и подлежащее оборота — не подлежащее главного;
    гъайры при исходном — послелог; кече биле — «может пройти»; X дегиль — сказуемое; подпись «Имя:»; эр бир (27.11)."""
    from ct_morph.syntax import parse
    cases = [("О, эр сене Авропа Шурасы вице-президент сайланылгъаныны къайд этти.", {"О": "муптеда"}),
             ("Рустем, Акъмесджит такъикъат тевкъивкъанесинде тутулгъан мабюслер киби, емекке чочкъа эти "
              "къошулгъаныны бильдирди.", {"Рустем": "муптеда", "Акъмесджит": "тамамлайыджы"}),
             ("Бундан гъайры, мында пара ёлламакъ мумкюн.", {"гъайры": "ярдымджы"}),
             ("Онынъ ичюн финалгъа бириси кече биле.", {"бириси": "муптеда", "биле": "хабер"}),
             ("Четель сиясетчилерининъ Къырым зияретлери ресмий дегиль.",
              {"зияретлери": "муптеда", "ресмий": "хабер", "дегиль": "хабер"}),
             ("Данилов: Меджлиснинъ арекетлеринде аз шей денъишти.", {"Данилов": "кириш сёз", "шей": "муптеда"}),
             ("Олар эр бир шейини тутып алдылар.", {"эр": "айырыджы", "бир": "айырыджы", "Олар": "муптеда"}),
             ("Онынъ къарнында бир къач боручыкъ бар.", {"бир": "айырыджы", "къач": "айырыджы"})]
    for text, want in cases:
        got = {w.text: w.role for w in parse(text).words}
        for k, v in want.items():
            assert got[k] == v, (text, k, got[k], v)


def test_fixes_27_11_real300_etalon():
    """Эталоны real300 (Акъмоллаев): подлежащее перед обособленным оборотом — в главной части; -май перед глаголом —
    деепричастие; -са керек; бир чокъ / ич бир кимсе; мера между числительным и именем; 3 л. мн. и голое имя (27.11)."""
    from ct_morph.syntax import parse
    cases = [("Айдер Меджитов ве пионер Асан, ерге къаранлыкъ тюшкен сонъ, койге кирдилер.",
              {"Айдер": "муптеда", "пионер": "муптеда", "кирдилер": "хабер"}),
             ("Мен, ракета атылмасын деп, эмир эттим.", {"Мен": "муптеда"}),
             ("О ашлыкълар арасындан ашыкъмай ёлгъа чыкъа.", {"ашыкъмай": "ал", "чыкъа": "хабер"}),
             ("Мына меним къабаатым шунда олса керек.", {"олса": "хабер", "керек": "хабер"}),
             ("Къызынъызны ич бир кимсе зорламады.", {"бир": "айырыджы", "кимсе": "муптеда"}),
             ("Мейданда сексен кубометр агъач бошатылды.", {"кубометр": "айырыджы", "агъач": "муптеда"}),
             ("Амма ондан бир суальге биле джевап алып оламайлар.", {"джевап": "тамамлайыджы"}),
             ("Сеттар мензилине таба адым-адым джылышмакъта.", {"адым-адым": "ал"})]
    for text, want in cases:
        got = {w.text: w.role for w in parse(text).words}
        for k, v in want.items():
            assert got[k] == v, (text, k, got[k], v)


def test_fixes_27_11_series_kibi_respect():
    """Ряд причастий через запятую — однородные определения, не граница частей; -гъан киби — сравнение «как будто»,
    местоимение в начале оборота — подлежащее основной части; вежливое множественное «Оджа кельдилер» (27.11)."""
    from ct_morph.syntax import parse
    p = parse("Чалышкъан, окъугъан, бильги алгъан яшлар халкъымызнынъ умютидир.")
    assert len(p.clauses) == 1
    got = {w.text: w.role for w in p.words}
    assert got["окъугъан"] == "айырыджы" and got["яшлар"] == "муптеда"
    p = parse("О бир шей олмагъан киби отура эди.")
    assert p.clauses[0].sub_type == "тенъештирме"
    assert {w.text: w.role for w in p.words}["О"] == "муптеда" and p.clauses[1].subject == 0
    assert {w.text: w.role for w in parse("Оджа кельдилер.").words}["Оджа"] == "муптеда"
