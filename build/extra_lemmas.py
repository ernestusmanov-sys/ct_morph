"""
Новые леммы для словаря корней — из словарей Сейрана оджа (phase0, разобраны в ct_mt/sources/parsed/seyran_*.tsv;
разрешение владельца 2026-11-10: phase0 можно брать для переводчика и анализатора).

Берётся однословная КТ-сторона статьи, если анализатор её ещё не разбирает (иначе это форма известного слова:
«бутюни», «кредитке»). Множественное -лар/-лер без известного корня → лемма без окончания («суккулентлер» →
«суккулент»). Короче 4 букв — нет (короткие корни дают ложные разборы).

Выход: data/extra_lemmas.tsv — лемма<TAB>толкование<TAB>источник; читает build/build_lexicon.py.
Запуск:  python build/extra_lemmas.py   (после — build_lexicon.py и train.py)
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph.analyzer import Analyzer, is_known  # noqa: E402

SRC = Path("D:/Claude/ct_mt/sources/parsed")
FILES = ["seyran_krt_rus", "seyran_rus_krt", "seyran_terminology"]
# названия мест вне Крыма, частые в корпусе («Йылдыз» издавался в Ташкенте): москвада, ташкентте, истанбулгъа
PLACES = {"москва": "Москва", "ташкент": "Ташкент", "истанбул": "Стамбул", "озьбекстан": "Узбекистан",
          "самаркъанд": "Самарканд", "фергъана": "Фергана", "анкара": "Анкара", "къазан": "Казань (город)",
          "украина": "Украина", "ленинград": "Ленинград", "бухара": "Бухара", "андижан": "Андижан",
          "наманган": "Наманган", "къокъанд": "Коканд", "чирчикъ": "Чирчик", "янгийол": "Янгиюль"}


# частицы и междометия, которых нет в словарях (проверка перевода Простоквашино 15.11): ярын ок, эх, ха
MANUAL = {"ок": "же, именно (частица усиления: ярын ок — завтра же)", "эх": "эх (междометие)",
          "ха": "ха (междометие)", "фу": "фу (междометие)", "ыхы": "угу, ага (междометие)",
          "хм": "хм (междометие)", "ура": "ура (междометие)",
          # 19.11, сверка с Меметовым и «Правописом» 2025: прилагательные на -ион (в корпусе революцион ×114),
          # арабские формулы (пишутся слитно, § 62.14)
          "революцион": "революционный", "контрреволюцион": "контрреволюционный", "редакцион": "редакционный",
          "деривацион": "деривационный", "координацион": "координационный", "инновацион": "инновационный",
          "традицион": "традиционный", "ревизион": "ревизионный", "комиссион": "комиссионный",
          "регион": "регион", "иншаллах": "если Аллах пожелает", "машаллах": "что пожелал Аллах (восхищение)",
          "алейкум": "(в приветствии) селям алейкум — мир вам",
          # написание с ь (владелец 19.11: «усьтюнде это правильно»; в корпусе устюнде 2712, усьтюнде 40)
          "усьть": "верх (вариант написания: усть)", "усьтюн": "верхний; сверху (вариант написания: устюн)"}
# ошибки разбора словарей: русское слово в КТ-колонке с чужим толкованием (язык → «диктант», надо → «заговорами»)
BAD = {"язык", "надо", "кольца", "лосина", "богатство", "семен"}


def main():
    # словарь без уже добавленных этим скриптом статей — иначе при повторном запуске всё «уже есть»
    import tempfile
    base = [e for e in json.load(open(ROOT / "data" / "lexicon.json", encoding="utf-8"))
            if set(e["src"]) - {"seyran", "places"}]
    tmp = Path(tempfile.mkdtemp()) / "lexicon_base.json"
    json.dump(base, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    an = Analyzer(lexicon_path=tmp, model_path=None)
    lemmas = {e["lemma"] for e in base}

    def parsed(w):
        a = an.analyze(w, 1)
        return bool(a) and is_known(a[0])

    out: dict[str, tuple[str, str]] = {}
    for name in FILES:
        for r in csv.DictReader(open(SRC / f"{name}.tsv", encoding="utf-8"), delimiter="\t"):
            parts = [p.strip().lower().strip(".!?()") for p in re.split(r"[;,]\s*", r["kt"])]
            for w in parts:
                if not re.fullmatch(r"[а-яё][а-яёъь]+(?:-[а-яёъь]+)?", w) or len(w) < 4 or w in lemmas or w in out:
                    continue
                m = re.fullmatch(r"(.{4,}?)(лар|лер)", w)
                if m and m.group(1) not in lemmas and not w.endswith(("ляр",)):
                    w = m.group(1)
                if len(re.findall("[аеёиоуыэюя]", w)) < len(w) / 4:  # «грджва» — ошибка разбора
                    continue
                if w in BAD or w in lemmas or w in out or parsed(w):
                    continue
                out[w] = (r["ru"].strip()[:80], name)
    for w, g in MANUAL.items():
        if w not in lemmas:
            out[w] = (g, "manual")
    for w, g in PLACES.items():
        if w not in lemmas:
            out[w] = (g + " (топоним)", "places")
    with open(ROOT / "data" / "extra_lemmas.tsv", "w", encoding="utf-8", newline="") as f:
        f.write("# лемма\tтолкование\tисточник — build/extra_lemmas.py (словари Сейрана оджа)\n")
        for w, (g, s) in sorted(out.items()):
            f.write(f"{w}\t{g}\t{s}\n")
    print(f"новых лемм: {len(out)}")


if __name__ == "__main__":
    main()
