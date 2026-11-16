"""
Справка и проверка для перевода блока реплик вручную (без API) — те же материалы, что получает переводчик.

  python eval/ctx_tool.py ctx  <файл реплик> <с> <по>     справка к репликам [с, по] (номера с 1)
  python eval/ctx_tool.py check <файл перевода>           замечания анализатора по каждой реплике
  python eval/ctx_tool.py gen <лемма> <признаки…>        синтез формы: бармакъ FUT COP.1PL → бараджакъмыз
  python eval/ctx_tool.py verify <перевод.tsv> <оригинал.tsv> каждое слово: написание по словарям основы (check_kt)
                                                          и значение против русской реплики (check_meaning);
                                                          строки сопоставляются по порядку, текст — последний столбец;
                                                          ◇ — выбор слова по корпусу (ct_morph/corpus_choice.py):
                                                          есть вариант с нужным смыслом первым значением / чаще
                                                          рядом с теми же словами — с примерами из корпуса
  python eval/ctx_tool.py choose "<кт>" "<рус>"           то же для одной реплики, по всем словам

Файл реплик — строки «NNN. чч:мм:сс.ммм --> чч:мм:сс.ммм | текст» (или «начало --> конец | текст»).
Справка компактная: словарные кандидаты (3 на слово, без служебных), параграфы пособия (только названия),
строки разбора ошибок, примеры разговорника, похожие пары из корпуса ct_mt (ct_morph/tm.py) — к каждой реплике.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph import grammar_index as gi  # noqa: E402
from ct_morph import tm  # noqa: E402
from ct_morph.translator import _dict, _morph, check_kt, phrase_examples, ru_lemma_set  # noqa: E402

TM_K = 4   # образцов из памяти переводов на реплику
LINE = re.compile(r"^\s*(?:\d+\.\s*)?([\d:.]+\s*-->\s*[\d:.]+)\s*\|\s*(.*)$")
STOP = {"и", "а", "но", "в", "на", "с", "к", "у", "о", "по", "за", "из", "от", "до", "не", "ни", "же", "ли", "бы",
        "то", "что", "как", "это", "так", "вот", "ну", "я", "ты", "он", "она", "мы", "вы", "они", "быть", "да", "нет"}


def rows(path):
    return [m.groups() for line in Path(path).read_text(encoding="utf-8").splitlines() if (m := LINE.match(line))]


def ctx(path, a, b):
    rs = rows(path)[a - 1:b]
    text = "\n".join(t for _, t in rs)
    d, m = _dict(), _morph()
    seen, cand = set(), []
    for w in re.findall(r"[а-яё]+(?:-[а-яё]+)?", text.lower()):
        lemma = m.parse(w)[0].normal_form
        if lemma in STOP or lemma in seen:
            continue
        seen.add(lemma)
        c = d["ru2kt"].get(lemma, [])[:3]
        if c:
            cand.append(f"{lemma}: " + ", ".join(f"{x} ({'; '.join(d['kt2ru'].get(x, [])[:2])})" for x in c))
    secs = gi.pick_sections(gi.ru_features(text), "ru-kt", budget=10**9, limit=8)
    corr = gi.pick_corrections(ru_lemmas=ru_lemma_set(text), limit=10)
    ex = phrase_examples(text, "ru-kt", limit=10)
    for i, (_, t) in enumerate(rs, a):
        print(f"{i}| {t}")
    print("\n# словарь:\n" + "\n".join(cand))
    print("\n# пособие: " + "; ".join(f"§{s['num']} {s['title']}" for s in secs))
    if corr:
        print("\n# разбор ошибок:\n" + "\n".join(corr))
    if ex:
        print("\n# разговорник:\n" + "\n".join(ex))
    print("\n# похожие пары (память переводов, по репликам):")
    for i, (_, t) in enumerate(rs, a):
        tm_ex = tm.search(t, "ru-kt", k=TM_K)
        if tm_ex:
            print(f"{i}| " + "\n   ".join(tm.format_examples(tm_ex)))


def check(path):
    total = 0
    for i, (ts, t) in enumerate(rows(path), 1):
        bad = check_kt(t)
        if bad:
            total += len(bad)
            print(f"{i}. {t}\n   → " + "\n   → ".join(bad))
    print(f"замечаний: {total}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "ctx":
        ctx(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif sys.argv[1] == "gen":      # gen <лемма> <признаки…> — синтез формы (ct_morph/generate.py)
        from ct_morph.generate import generate
        for f in generate(sys.argv[2], sys.argv[3:], top=3):
            print(f.form, f.morphs, f"(в корпусе {f.freq})" if f.freq else "")
    elif sys.argv[1] == "choose":   # choose "<кт реплика>" "<рус. оригинал>" — выбор слов по корпусу, все слова
        from ct_morph.corpus_choice import choices, format_choice
        for c in choices(sys.argv[2], sys.argv[3]):
            print("\n".join(format_choice(c)) if c.flag else
                  f"  {c.word} ({c.lemma} ← «{c.ru}»): ок; " + ", ".join(f"{x} {f}/{co}{'¹' if fs else ''}" for x, f, co, fs in c.stats))
    elif sys.argv[1] == "verify":
        from ct_morph.corpus_choice import choices, format_choice
        from ct_morph.translator import check_meaning
        kt = [ln.rstrip("\r\n").split("\t")[-1] for ln in open(sys.argv[2], encoding="utf-8") if ln.strip()]
        ru = [ln.rstrip("\r\n").split("\t")[-1] for ln in open(sys.argv[3], encoding="utf-8") if ln.strip()]
        n_sp = n_mn = n_ch = 0
        for k, (t, r) in enumerate(zip(kt, ru), 1):
            sp, mn = check_kt(t), check_meaning(t, r)
            ch = [c for c in choices(t, r) if c.flag]
            n_sp, n_mn, n_ch = n_sp + len(sp), n_mn + len(mn), n_ch + len(ch)
            if sp or mn or ch:
                print(f"{k}. RU: {r}\n   KT: {t}")
                for b in sp:
                    print("   ✗ " + b)
                for b in mn:
                    print("   ? " + b)
                for c in ch:
                    print("   " + "\n   ".join(format_choice(c)))
        print(f"написание: {n_sp}; проверить значение: {n_mn}; выбор слова по корпусу: {n_ch}")
    else:
        check(sys.argv[2])
