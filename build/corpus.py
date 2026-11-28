"""
Корпус крымскотатарских слов для обучения: тексты архива Qırım Tilim (phase0/parsed: library, lessons,
speech-culture, phraseology) и блоки уроков курса (content.lesson_blocks).

В текстах уроков много русского (объяснения, переводы). Строка берётся, если в ней не меньше 40% слов —
явно крымскотатарские: слово целиком есть в словаре корней или в нём есть гъ, къ, нъ, дж. Скобки (обычно
русский перевод) выбрасываются.

Выход: data/corpus.tsv — «слово<TAB>сколько раз встретилось», по убыванию; data/sentences.txt — сами строки.
Запуск:  python build/corpus.py <phase0/parsed> <lesson_blocks.sql>
"""
from __future__ import annotations

import collections
import glob
import io
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph.orth import words  # noqa: E402

DIRS = ["library", "lessons", "speech-culture", "phraseology"]
NOISY_WEIGHT = 0.3   # вес слов «Йылдыза» в частотах корпуса
CT_TEXT = Path("D:/Claude/ct_mt/sources/text")   # текстовый слой PDF Ана Юрт (второй заход)
SEYRAN = Path("D:/Claude/ct_mt/sources/seyran_archive")   # архив Сейрана оджа, тексты (24.11)
AKM = Path("D:/Claude/kt_core/sources/akmollaev")   # практикум Акъмоллаева 1989 (kt_core/build/akmollaev.py)
# CT_MORPH_ONLY_SEYRAN=1 — корпус только из материалов Сейрана оджа (phase0, блоки уроков, «Сейран оджанынъ дерслери»,
# архив документов): для пакета коллегам (решение владельца 26.11 — основной корпус наружу не отдаём).
ONLY_SEYRAN = os.environ.get("CT_MORPH_ONLY_SEYRAN") == "1"
RU_ONLY = re.compile(r"(ться|ого|ему|ыми|ями|ость|ение|ание|ский|щий|ющ)$")


def _case_like(word: str, like: str) -> str:
    return word[:1].upper() + word[1:] if like[:1].isupper() else word


def strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            if k in ("source_file", "location", "edition_date", "parse_status", "review_status", "book", "kind"):
                continue
            yield from strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from strings(v)


def main(parsed: Path, blocks: Path, out: Path):
    lemmas = {e["lemma"] for e in json.load(open(ROOT / "data" / "lexicon.json", encoding="utf-8"))}
    lines: list[str] = []
    for d in DIRS:
        for f in glob.glob(str(parsed / d / "*.json")):
            lines.extend(s for t in strings(json.load(open(f, encoding="utf-8"))) for s in t.split("\n"))
    # книги в текстовом виде (data/raw/books/*.txt, pdftotext -layout): склеить переносы и строки, делить по точкам
    # yildiz/ — журнал «Йылдыз» 1979–2019 (ana-yurt.com; текстовый слой библиотеки и наш Tesseract, после ocr_fix):
    # распознан хуже книг, поэтому предложение берётся, только если анализатор узнаёт ≥ 75% его слов.
    # seyran_dersleri/ — то из уроков Сейрана оджа, чего нет в phase0 (остальное уже в lessons).
    books = ROOT / "data" / "raw" / "books"
    noisy: list[str] = []
    # Шумные источники (как «Йылдыз»: фильтр 75% и вес 0,3), добавлены 2026-11-15 после конца распознавания:
    # tess/ — наш Tesseract по сканам Ана Юрт (второй заход, номера «Йылдыза»; латинские книги отсеет фильтр);
    # ct_mt/sources/text — текстовый слой PDF второго захода (номера, уже лежащие в yildiz/, пропускаются).
    have = {f.name for f in books.glob("yildiz/*.txt")}
    # latin/ — текстовый слой PDF на КТ-латинице, переведённый в кириллицу (build/latin_text.py, 23.11)
    extra = sorted(books.glob("tess/*.txt")) + sorted(f for f in CT_TEXT.glob("*.txt") if f.name not in have) \
        + sorted(books.glob("latin/*.txt"))
    files = sorted(books.glob("*.txt")) + sorted(books.glob("seyran_dersleri/*.txt")) + sorted(books.glob("yildiz/*.txt")) \
        + extra
    if ONLY_SEYRAN:   # пакет для коллег (build/package.py): только материалы Сейрана оджа
        # + корпус crh_open 5M, которым поделился коллега (build/crhopen_share.py, решение владельца 28.11)
        files = sorted(books.glob("seyran_dersleri/*.txt")) + sorted(books.glob("latin/crhopen5m*.txt"))
    for f in files:
        t = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", open(f, encoding="utf-8", errors="replace").read())
        # старое распознавание путает ъ и ь: «кьуллан», «ялгьама» (в норме кь/гь перед буквой не пишутся)
        t = re.sub(r"([кгКГ])ь(?=[а-яё])", r"\1ъ", t)
        part = re.split(r"(?<=[.!?])\s+", re.sub(r"\s*\n\s*", " ", t))
        (noisy if f.parent.name == "yildiz" or f in extra else lines).extend(part)
    # Архив Сейрана оджа (ct_mt/build/seyran_archive.py, 24.11): файлы с крымскотатарским текстом (≥20 строк, ≥30%);
    # много черновиков одних и тех же словарей — каждая строка берётся один раз; по строкам (словари и таблицы —
    # не предложения); как шумный источник (фильтр 75%, вес 0,3).
    rep = SEYRAN / "report.tsv"
    if rep.exists():
        import csv
        seen_lines = set()
        for r in csv.DictReader(open(rep, encoding="utf-8"), delimiter="	"):
            # ≥20 КТ-строк и ≥30% («Эдепнаме» — русская книга с КТ-фразами, доля 0,12 — не берётся: решение владельца 26.11)
            if not r["КТ_строк"] or int(r["КТ_строк"]) < 20 or float(r["доля_КТ"]) < 0.3:
                continue
            for ln in open(SEYRAN / "text" / f"{r['hash']}.txt", encoding="utf-8", errors="replace"):
                key = re.sub(r"\W+", " ", ln.lower()).strip()
                if len(key) > 15 and key not in seen_lines:
                    seen_lines.add(key)
                    noisy.append(ln.strip())
        print(f"архив Сейрана оджа: уникальных строк {len(seen_lines)}")
    # Практикум Акъмоллаева (решение владельца 28.11: «все примеры предложений в корпус», без отбора по тематике —
    # «мы не политическую газету делаем, а лингвистический прорыв»): все 1094 примера упражнений — как чистый текст
    # (подобраны филологом; явные ошибки распознавания исправлены в akmollaev.py, остаток отсеет clean.py);
    # теория и задания (тоже КТ) — шумный источник.
    if not ONLY_SEYRAN and (AKM / "exercises.jsonl").exists():
        n0 = len(lines)
        for ln in open(AKM / "exercises.jsonl", encoding="utf-8"):
            e = json.loads(ln)
            noisy.extend(re.split(r"(?<=[.!?])\s+", e.get("task") or ""))
            for x in e.get("examples", []):
                t = re.sub(r"([а-яёъь])- ([а-яёъь])", r"", x.get("text") or "")
                t = re.sub(r"(?<=[а-яё])([ЪЬ])", lambda m: m.group(1).lower(), t)      # адамларнынЪ
                t = re.sub(r"(?<=[а-яё,] )Ве(?= [а-яё])", "ве", t)
                t = re.sub(r";\s*\d+[,.]\s*", " ", t)                                   # «…:;  2, Догъру» — склеенные номера
                lines.extend(x for x in re.split(r"(?<=[.!?…])\s+(?=[«—А-ЯЁ])", t) if x.strip())
        for ln in open(AKM / "sections.jsonl", encoding="utf-8"):
            noisy.extend(re.split(r"(?<=[.!?])\s+", json.loads(ln).get("text") or ""))
        print(f"практикум Акъмоллаева: примеров-предложений {len(lines) - n0}")
    if noisy:
        from ct_morph.analyzer import default, is_known
        an, ok_cache = default(), {}

        def ok(w):
            if w not in ok_cache:
                a = an.analyze(w, 1)
                ok_cache[w] = bool(a) and is_known(a[0])
            return ok_cache[w]
        noisy = [line for line in noisy
                 if len(ws := [w for w in words(line) if len(w) > 2]) >= 3 and sum(map(ok, ws)) / len(ws) >= 0.75]
        print(f"шумные источники (Йылдыз, сканы, архив, скачанное): взято предложений {len(noisy)}")
    for line in io.open(blocks, encoding="utf-8"):
        if "\t" in line:
            props = line.split("\t")[5]
            try:
                lines.extend(s for t in strings(json.loads(props.replace("\\\\", "\\"))) for s in t.split("\n"))
            except json.JSONDecodeError:
                pass
    counts: collections.Counter[str] = collections.Counter()
    counts_noisy: collections.Counter[str] = collections.Counter()
    kept = 0
    sent_path = out.parent / "sentences.txt"
    sentences = open(sent_path, "w", encoding="utf-8")   # для модели соседних слов
    n_main = len(lines)
    # очистка (build/clean.py, 27.11): кодировка чинится; украинский, латиница, обрывки, строки с русским > 30 %
    # и дубли — не берутся
    sys.path.insert(0, str(ROOT / "build"))
    from clean import Cleaner
    try:
        import pymorphy3
        _ru = pymorphy3.MorphAnalyzer()
        _ru_c: dict[str, bool] = {}

        def russian(w):
            if w not in _ru_c:
                _ru_c[w] = (w not in lemmas and not any(c in w for c in ("гъ", "къ", "нъ", "дж"))
                            and _ru.word_is_known(w) and _ru.parse(w)[0].score > 0.3)
            return _ru_c[w]
    except ImportError:
        russian = None
    cleaner = Cleaner(russian)
    for i, line in enumerate(lines + noisy):
        line = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", line)
        line = cleaner(re.sub(r"\s+", " ", line).strip())
        if line is None:
            continue
        ws = [w for w in words(line) if len(w) > 1 or w in ("о", "а")]
        if not ws:
            continue
        kt = sum(1 for w in ws if w in lemmas or any(c in w for c in ("гъ", "къ", "нъ", "дж")))
        ru = sum(1 for w in ws if RU_ONLY.search(w))
        if kt / len(ws) >= 0.4 and ru / len(ws) < 0.2:
            kept += 1
            (counts if i < n_main else counts_noisy).update(w for w in ws if not RU_ONLY.search(w))
            sentences.write(re.sub(r"\s+", " ", line).strip() + "\n")
    sentences.close()
    # «Йылдыз» в несколько раз больше остального корпуса и газетный: с полным весом он перетягивает частоты
    # (2026-11-11: «башы» стало чаще отдельной леммой, проверка соседних слов упала 21 → 19 из 23). Вес 0,3.
    raw = sum(counts.values()) + sum(counts_noisy.values())   # без веса: сколько слов реально в корпусе
    for w, c in counts_noisy.items():
        counts[w] += max(1, round(c * NOISY_WEIGHT))
    # ошибки распознавания «н» как «в» перед ъ (28.11): в КТ «въ» не бывает — онывъ, оларнывъ, явъы. Заменяется,
    # только если исправленное слово частое (≥ 20 и в ≥ 5 раз чаще); остальное (хавъяр, тувъган) не трогается.
    ocr = {w: w.replace("въ", "нъ") for w, c in counts.items() if "въ" in w
           and not re.search(r"(об|под|с|из|раз|сверх|меж)ъ", w)
           and counts.get(w.replace("въ", "нъ"), 0) >= max(20, 5 * c)}
    if ocr:
        for w, fixed in ocr.items():
            counts[fixed] += counts.pop(w)
        tmp = sent_path.with_suffix(".tmp")
        rx = re.compile(r"(?<![а-яёъь])(" + "|".join(map(re.escape, sorted(ocr, key=len, reverse=True))) + r")(?![а-яёъь])",
                        re.I)
        with open(sent_path, encoding="utf-8") as fi, open(tmp, "w", encoding="utf-8") as fo:
            for line in fi:
                fo.write(rx.sub(lambda m: _case_like(ocr.get(m.group(1).lower(), m.group(1)), m.group(1)), line))
        tmp.replace(sent_path)
        print(f"распознавание «въ» → «нъ»: исправлено слов {len(ocr)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for w, c in counts.most_common():
            f.write(f"{w}\t{c}\n")
    print("очистка:", dict(cleaner.stat.most_common()))
    print(f"строк всего {len(lines)}, крымскотатарских {kept}; слов {raw} (с весом шумных 0,3: {sum(counts.values())}), разных {len(counts)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), ROOT / "data" / "corpus.tsv")
