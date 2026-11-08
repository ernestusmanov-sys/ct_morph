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
