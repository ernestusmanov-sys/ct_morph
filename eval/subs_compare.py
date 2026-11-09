"""
Сравнение для реплик мультфильма без ИИ: русский оригинал, перевод ИИ, подстрочник по словарю и разбор
перевода ИИ анализатором (с замечаниями: корня нет в словаре, гармония, ненормативные формы).

Запуск:  python eval/subs_compare.py <русские реплики.txt> <перевод ИИ.txt> <выход.txt> [сколько=30]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph.sentence import analyze_sentence  # noqa: E402
from ct_morph.translator import SUB_LINE, _dict, _morph, check_kt  # noqa: E402

SKIP_RU = {"и", "а", "но", "в", "на", "с", "к", "у", "о", "по", "за", "из", "от", "до", "не", "ни", "же", "ли", "бы",
           "то", "что", "как", "это", "так", "вот", "ну"}


def gloss_ru(text: str) -> str:
    """Подстрочник: каждое русское слово → первый кандидат словаря РУ→КТ (в начальной форме) или [слово]."""
    m, d = _morph(), _dict()
    out = []
    for w in re.findall(r"[А-Яа-яЁё]+(?:-[а-яё]+)?|[.,!?;:—-]", text):
        if not w[0].isalpha():
            out.append(w)
            continue
        low = w.lower()
        lemma = m.parse(low)[0].normal_form
        cands = d["ru2kt"].get(lemma, [])
        if cands:
            out.append(cands[0])
        elif low in SKIP_RU:
            out.append(f"({low})")
        else:
            out.append(f"[{low}]")
    return re.sub(r"\s+([.,!?;:])", r"\1", " ".join(out))


def analysis(text: str) -> list[str]:
    s = analyze_sentence(text)
    rows = []
    for t in s.tokens:
        a = t.best
        if not a:
            rows.append(f"{t.word}: разбора нет")
            continue
        affixes = " ".join(f"-{x.text}({x.ru})" for x in a.segments[1:]) or "—"
        rows.append(f"{t.word}: {a.lemma or '?'} {affixes}")
    for c in s.compounds:
        rows.append(f"составная форма: {c.text}")
    return rows


def main(ru_path, kt_path, out_path, n=30):
    ru = [m.groups() for line in Path(ru_path).read_text(encoding="utf-8").splitlines() if (m := SUB_LINE.match(line))]
    kt = [m.groups() for line in Path(kt_path).read_text(encoding="utf-8").splitlines() if (m := SUB_LINE.match(line))]
    lines, total_words, total_flags, flagged_lines = [], 0, 0, 0
    lines.append("Простоквашино — первые реплики: перевод ИИ и проверка анализатором ct_morph (без ИИ)\n"
                 "ПОДСТРОЧНИК — каждое русское слово заменено первым кандидатом словаря Qırım Tilim, в начальной форме\n"
                 "(анализатор умеет разбирать слова, но не строить их, поэтому это не перевод, а опора).\n"
                 "ЗАМЕЧАНИЯ — слова перевода ИИ, которые анализатор не узнал или считает ошибочными.\n")
    for i, ((ts, r), (_, k)) in enumerate(list(zip(ru, kt))[:n], 1):
        flags = check_kt(k)
        words = len(re.findall(r"[А-Яа-яЁё]+", k))
        total_words += words
        total_flags += len(flags)
        flagged_lines += bool(flags)
        lines.append(f"{i}. [{ts}]")
        lines.append(f"   РУ:          {r}")
        lines.append(f"   ИИ:          {k}")
        lines.append(f"   ПОДСТРОЧНИК: {gloss_ru(r)}")
        lines.append("   РАЗБОР ИИ:   " + "; ".join(analysis(k)))
        lines.append("   ЗАМЕЧАНИЯ:   " + ("; ".join(flags) if flags else "нет"))
        lines.append("")
    summary = (f"ИТОГО: реплик {min(n, len(ru))}, слов в переводе ИИ {total_words}; замечаний анализатора "
               f"{total_flags} в {flagged_lines} репликах.")
    lines.append(summary)
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:4], *(int(x) for x in sys.argv[4:5]))
