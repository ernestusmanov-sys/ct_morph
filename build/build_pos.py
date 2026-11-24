"""
Часть речи для каждой статьи лексикона → data/pos.json {лемма: POS}.

В исходных словарях пометки части речи почти не заполнены (lexemes.part_of_speech пуст, «прил.»/«нареч.» — единицы),
поэтому часть речи выводится:
  1) глагол — cat == "V";
  2) служебные и местоимения — списки ct_morph/syntax.py (союзы, послелоги, частицы, вводные, местоимения), числительные;
  3) иначе — по русскому переводу: часть речи первого значимого слова в первых трёх значениях (pymorphy3),
     голосование с весом 3/2/1; «прилагательное + существительное» («младший брат») — существительное;
     пометки «межд.», «звукоподр.» в переводе — междометие / звукоподражание.
Значения: NOUN ADJ ADV VERB PRON NUM CONJ POSTP PRCL INTJ IDEO.

  python build/build_pos.py
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ct_morph.analyzer import NUMERALS  # noqa: E402
from ct_morph.syntax import COORD, DEMONSTR, INTRO, PARTICLES, PERSONAL, POSTP, SUBORD  # noqa: E402

SKIP = {"диал", "устар", "уст", "разг", "перен", "книжн", "знач", "к", "см", "то", "же", "что", "и", "в", "на", "о",
        "у", "от", "для", "из", "за", "при", "кого", "чего", "кем", "чем", "ком", "чём", "быть"}
MAP = {"ADJF": "ADJ", "ADJS": "ADJ", "PRTF": "ADJ", "PRTS": "ADJ", "COMP": "ADJ", "ADVB": "ADV", "PRED": "ADV",
       "NPRO": "PRON", "CONJ": "CONJ", "PRCL": "PRCL", "INTJ": "INTJ", "PREP": "POSTP", "NUMR": "NUM",
       "NOUN": "NOUN", "VERB": "VERB", "INFN": "VERB", "GRND": "ADV"}
PRONOUNS = set(PERSONAL) | {"ким", "не", "озь", "эр", "эпси", "эписи", "бутюн", "кимерси", "кимсе", "бир шей", "шей",
                            "насыл", "къайда", "къайсы", "анги", "нереде", "къач", "нечюн", "ничюн", "бу", "шу",
                            "ошу", "ойле", "бойле", "шойле"}


def gloss_pos(gloss: str, morph) -> str | None:
    g = gloss.lower()
    if "межд" in g.split(";")[0] or "возглас" in g.split(";")[0]:
        return "INTJ"
    if "звукоподр" in g.split(";")[0]:
        return "IDEO"
    votes = collections.Counter()
    for weight, sense in zip((3, 2, 1), g.split(";")[:3]):
        sense = re.sub(r"\([^)]*\)", " ", sense).strip()
        if sense.startswith("="):
            continue                     # отсылка к другому слову («= арткъач»)
        if re.match(r"(с|со|без)\s", sense):
            votes["ADJ"] += weight       # «с ресницами», «без шапки» — прилагательное на -лы/-сыз
            continue
        w = [x for x in re.findall(r"[а-яё]+", sense) if x not in SKIP]
        if not w:
            continue
        ps = morph.parse(w[0])
        p = next((x for x in ps if x.tag.POS in ("ADJF", "ADJS") and x.score >= 0.1), ps[0])
        pos = MAP.get(str(p.tag.POS))
        if re.match(r"по[\s-]", sense):
            votes["ADV"] += weight       # «по сравнению», «по-русски»
            continue
        if pos == "ADJ" and str(p.tag.POS) != "PRTF" and len(w) > 1 and morph.parse(w[1])[0].tag.POS == "NOUN":
            pos = "NOUN"                 # «младший брат», «дикая груша»
        if pos == "VERB":
            pos = "NOUN"                 # у имени перевод глаголом — обычно отглагольное значение («ходьба; ходить»)
        if pos:
            votes[pos] += weight
    return votes.most_common(1)[0][0] if votes else None


_FREQ: dict[str, int] = {}


def inflected(lemma: str) -> int:
    """Сколько раз в корпусе встречаются падежные формы слова (лемма + -да/-де/-ни/-нынъ/-дан/-ге…)."""
    if not _FREQ:
        for line in open(ROOT / "data" / "corpus.tsv", encoding="utf-8"):
            w, _, c = line.rstrip("\n").partition("\t")
            if c.isdigit():
                _FREQ[w] = int(c)
    affs = ("да", "де", "та", "те", "ни", "ны", "нынъ", "нинъ", "дан", "ден", "тан", "тен", "гъа", "ге", "къа", "ке")
    return sum(_FREQ.get(lemma + a, 0) for a in affs)


def main():
    import pymorphy3
    morph = pymorphy3.MorphAnalyzer()
    lex = json.load(open(ROOT / "data" / "lexicon.json", encoding="utf-8"))
    out: dict[str, str] = {}
    stat = collections.Counter()
    for e in lex:
        lemma = e.get("lemma")
        if not lemma or lemma in out:
            continue
        if e["cat"] == "V":
            pos = "VERB"
        elif lemma in COORD or lemma in SUBORD:
            pos = "CONJ"
        elif lemma in POSTP:
            pos = "POSTP"
        elif lemma in INTRO:
            pos = "ADV"
        elif lemma in PRONOUNS or lemma in DEMONSTR and " " not in lemma:
            pos = "PRON"
        elif lemma in NUMERALS:
            pos = "NUM"
        elif lemma in PARTICLES:
            pos = "PRCL"
        else:
            pos = gloss_pos(e.get("gloss") or "", morph) or "NOUN"
            if pos in ("INTJ", "CONJ", "PRCL", "POSTP") and inflected(lemma) >= 20:
                pos = "NOUN"             # по переводу служебное, а в корпусе склоняется (эв: «эй; дом» → эвде, эвни)
        out[lemma] = pos
        stat[pos] += 1
    json.dump(out, open(ROOT / "data" / "pos.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print(f"частей речи: {len(out)}; " + ", ".join(f"{k} {v}" for k, v in stat.most_common()))


if __name__ == "__main__":
    main()
