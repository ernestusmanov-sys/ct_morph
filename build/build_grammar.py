"""
Грамматика для переводчика — из учебников архива Qırım Tilim.

Вход (phase0/parsed, только чтение):
  library/с1 по 24 урок.json, library/с 25 по 40 урок.json — методическое пособие (40 уроков, 94 параграфа;
      объяснения по-русски, примеры латиницей);
  lessons/Уроки *.json — «Сейран оджанынъ дерслери»: рубрики «Терджиме эткенде япылгъан янълышлар»,
      «Язгъанда янълышмайыкъ» и т. п. — пары «неверно → верно» (тип блока corrections).
Выход:
  data/grammar/sections.json    — [{key, lesson, num, title, text}] параграфы пособия;
  data/grammar/corrections.json — [{text, lesson, kt_lemmas, ru_lemmas}] строки разбора ошибок.

Какие параграфы подставлять к какому тексту — таблица TOPICS в ct_morph/grammar_index.py.

Запуск:  python build/build_grammar.py "D:/новая темка/phase0/parsed"
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pymorphy3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build.build_dict import ru_lemmas  # noqa: E402
from ct_morph.analyzer import Analyzer  # noqa: E402
from ct_morph.orth import words  # noqa: E402

MORPH = pymorphy3.MorphAnalyzer()
PARA = re.compile(r"§\s*(\d+)\.\s*")
TAIL = re.compile(r"Ya[ñn]ı sözler|Til materialı|Çalışmalar|Упражнени")
LESSON = re.compile(r"\(([А-ЯЁ ]+?)\s*УРОК\)")
ORD = {"ПЕРВЫЙ": 1, "ВТОРОЙ": 2, "ТРЕТИЙ": 3, "ЧЕТВЁРТЫЙ": 4, "ПЯТЫЙ": 5, "ШЕСТОЙ": 6, "СЕДЬМОЙ": 7,
       "ВОСЬМОЙ": 8, "ДЕВЯТЫЙ": 9, "ДЕСЯТЫЙ": 10, "ОДИННАДЦАТЫЙ": 11, "ДВЕНАДЦАТЫЙ": 12, "ТРИНАДЦАТЫЙ": 13,
       "ЧЕТЫРНАДЦАТЫЙ": 14, "ПЯТНАДЦАТЫЙ": 15, "ШЕСТНАДЦАТЫЙ": 16, "СЕМНАДЦАТЫЙ": 17, "ВОСЕМНАДЦАТЫЙ": 18,
       "ДЕВЯТНАДЦАТЫЙ": 19, "ДВАДЦАТЫЙ": 20, "ТРИДЦАТЫЙ": 30, "СОРОКОВОЙ": 40}


def lesson_no(s: str) -> int | None:
    m = LESSON.search(s)
    if not m:
        return None
    parts = m.group(1).split()
    n = 0
    for p in parts:
        if p in ORD:
            n += ORD[p]
        elif p == "ДВАДЦАТЬ":
            n += 20
        elif p == "ТРИДЦАТЬ":
            n += 30
    return n or None


def dehyphen(t: str) -> str:
    """Переносы из вёрстки: «при-единении» → «присоединении» (если склеенное слово известно pymorphy)."""
    def fix(m):
        a, b = m.group(1), m.group(2)
        joined = a + b
        if MORPH.word_is_known(joined.lower()) and not (MORPH.word_is_known(a.lower()) and MORPH.word_is_known(b.lower())
                                                         and len(a) > 3 and len(b) > 3):
            return joined
        return m.group(0)
    return re.sub(r"([А-Яа-яЁё]+)-([а-яё]+)", fix, t)


def parse_manual(files: list[Path]) -> list[dict]:
    out, cur = [], None
    for vol, f in enumerate(files, 1):
        lesson = None
        for b in json.load(open(f, encoding="utf-8")):
            paras = b["text"] if isinstance(b["text"], list) else [b["text"]]
            for chunk in [(b.get("title") or "").strip()] + paras:
                lesson = lesson_no(chunk) or lesson
                chunk = re.sub(r"^.*?DERS\s*\([А-ЯЁ ]+УРОК\)\s*", "", chunk).strip()
                if not chunk:
                    continue
                pieces = PARA.split(chunk)          # [до первого §, номер, текст, номер, текст, ...]
                if pieces[0].strip() and cur is not None:
                    cur["text"].append(pieces[0].strip())
                for i in range(1, len(pieces), 2):
                    rest = pieces[i + 1].strip()
                    cur = {"key": f"{vol}.{pieces[i]}", "lesson": lesson, "num": int(pieces[i]), "title": rest,
                           "text": []}
                    if len(rest) > 160:             # название и текст в одном абзаце
                        m = re.match(r"(.{3,140}?)(?:\.\s|\n)", rest)
                        cur["title"] = m.group(1) if m else rest[:80]
                        cur["text"].append(rest[len(cur["title"]):].lstrip(". "))
                    out.append(cur)
    for s in out:
        s["title"] = dehyphen(re.sub(r"-\s+", "", s["title"]).strip(" ./"))
        text = dehyphen("\n".join(s["text"]))
        # правило — до словарика и учебных текстов урока; они отдельно (material), в переводчик не идут
        m = TAIL.search(text)
        s["text"], s["material"] = (text[:m.start()].rstrip(), text[m.start():]) if m else (text, "")
    return out


def parse_corrections(files: list[Path], an: Analyzer) -> list[dict]:
    out, seen = [], set()
    for f in files:
        for b in json.load(open(f, encoding="utf-8")):
            if b.get("type") != "corrections":
                continue
            for line in b["text"]:
                line = re.sub(r"\s+", " ", line).strip()
                if len(line) < 8 or line in seen:
                    continue
                seen.add(line)
                kt = sorted({a[0].lemma for w in words(line) if (a := an.analyze(w, 1)) and a[0].lemma})
                out.append({"text": line, "lesson": b.get("lesson"), "rubric": b.get("rubric"),
                            "kt_lemmas": kt, "ru_lemmas": sorted(set(ru_lemmas(line)))})
    return out


def main(parsed: Path):
    lib, les = parsed / "library", parsed / "lessons"
    sections = parse_manual([lib / "с1 по 24 урок.json", lib / "с 25 по 40 урок.json"])
    corr = parse_corrections(sorted(les.glob("Уроки *.json")), Analyzer())
    dst = ROOT / "data" / "grammar"
    dst.mkdir(parents=True, exist_ok=True)
    json.dump(sections, open(dst / "sections.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(corr, open(dst / "corrections.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"параграфов: {len(sections)} ({sum(len(s['text']) for s in sections)} знаков); "
          f"строк разбора ошибок: {len(corr)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
