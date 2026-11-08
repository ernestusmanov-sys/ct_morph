"""
Двусторонний словарь и фразеология для переводчика — из Qırım Tilim и архива.

Вход: data/raw/{lexemes,senses,translations}.sql (выгрузка, build/export_qt.sh) и phase0/parsed/phraseology.
Выход: data/dict.json
  kt2ru:  лемма КТ → русские переводы (основные первыми)
  ru2kt:  русская лемма (pymorphy3) → леммы КТ, у которых это слово — перевод
  phrases: [{kt, ru, kt_lemmas, ru_lemmas}] — фразеологизмы; леммы — для поиска по словам предложения

Запуск:  python build/build_dict.py "D:/новая темка/phase0/parsed/phraseology"
"""
from __future__ import annotations

import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pymorphy3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build.build_lexicon import copy_rows  # noqa: E402
from ct_morph.analyzer import Analyzer  # noqa: E402
from ct_morph.orth import words  # noqa: E402

MORPH = pymorphy3.MorphAnalyzer()
RU_WORD = re.compile(r"[а-яё]+(?:-[а-яё]+)?")
RU_STOP = {"и", "в", "на", "с", "по", "к", "о", "от", "из", "за", "для", "не", "что", "как", "то", "а", "у", "до",
           "бы", "же", "ли", "или", "быть", "это", "свой", "кто", "который", "так", "весь", "тот", "этот", "чем",
           "что-л", "кто-л", "чего-л", "кого-л", "чему-л", "кому-л", "чём-л", "ком-л", "чем-л", "кем-л", "т", "п", "др"}


def ru_lemmas(text: str) -> list[str]:
    out = []
    for w in RU_WORD.findall(text.lower()):
        if w in RU_STOP:
            continue
        lemma = MORPH.parse(w)[0].normal_form
        if lemma not in RU_STOP:
            out.append(lemma)
    return out


def clean_ru(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip(" ;,.")


def main(phrase_dir: Path):
    raw = ROOT / "data" / "raw"
    lemma_of = {r[0]: r[2] for r in copy_rows(raw / "lexemes.sql") if r[1] == "kt"}
    sense_lex, sense_gloss = {}, {}
    for r in copy_rows(raw / "senses.sql"):
        sense_lex[r[0]] = r[1]
        if r[3]:
            sense_gloss[r[0]] = r[3]

    kt2ru: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for r in copy_rows(raw / "translations.sql"):
        if r[2] != "ru" or r[1] not in sense_lex:
            continue
        lemma = lemma_of.get(sense_lex[r[1]])
        if lemma:
            kt2ru[lemma].append((0 if r[4] == "primary" else 1, clean_ru(r[3])))
    for sid, g in sense_gloss.items():
        lemma = lemma_of.get(sense_lex.get(sid, ""))
        if lemma and not kt2ru.get(lemma):
            kt2ru[lemma].append((2, clean_ru(g)))

    kt2ru_out, ru2kt = {}, defaultdict(dict)
    freq = {}
    an = Analyzer()
    for es in an.lex.values():
        for e in es:
            freq[e["lemma"]] = max(freq.get(e["lemma"], 0), e["freq"])
    for lemma, items in kt2ru.items():
        seen, out = set(), []
        for _, t in sorted(items):
            if t and t not in seen:
                seen.add(t)
                out.append(t)
        kt2ru_out[lemma] = out[:8]
        for rank, t in enumerate(out[:8]):
            ls = ru_lemmas(re.sub(r"\([^)]*\)", " ", t))
            if 1 <= len(ls) <= 3:
                key = " ".join(ls)
                score = freq.get(lemma, 0) / (1 + rank)
                ru2kt[key][lemma] = max(ru2kt[key].get(lemma, 0), score)
                if len(ls) > 1:  # и по главному слову
                    ru2kt[ls[0]].setdefault(lemma, score * 0.3)

    ru2kt_out = {k: [l for l, _ in sorted(v.items(), key=lambda x: -x[1])[:8]] for k, v in ru2kt.items()}

    phrases = []
    for f in sorted(glob.glob(str(phrase_dir / "*.json"))):
        for e in json.load(open(f, encoding="utf-8")):
            kt = (e.get("kt") or {}).get("text_raw")
            ru = (e.get("ru") or {}).get("text_raw")
            if not kt or not ru:
                continue
            kt_l = sorted({a[0].lemma for w in words(kt) if (a := an.analyze(w, 1)) and a[0].lemma})
            phrases.append({"kt": kt.strip(), "ru": ru.strip(), "kt_lemmas": kt_l, "ru_lemmas": sorted(set(ru_lemmas(ru)))})

    out = {"kt2ru": kt2ru_out, "ru2kt": ru2kt_out, "phrases": phrases}
    json.dump(out, open(ROOT / "data" / "dict.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"КТ→РУ: {len(kt2ru_out)} лемм; РУ→КТ: {len(ru2kt_out)} русских ключей; фразеологизмов: {len(phrases)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
