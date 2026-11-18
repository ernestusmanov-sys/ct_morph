"""
Новые леммы из двух толковых словарей (kirimakademiyasi, текстовый слой — ct_mt/sources/text):
  Риза Фазыл. Диний сёзлер ве анълатувлар лугъаты (2004) — «ЗАГЛАВНОЕ — толкование на КТ (рус. перевод)»
  Керимов И. Къырымтатарджа къыйын сёзлер (Тахаллюслер лугъаты) (2006) — «Заглавное — толкование (источник)»
Разрешение владельца 18.11.2026.

Берётся однословное заглавное слово, если анализатор его ещё не разбирает, оно встречается в корпусе
(≥ 2 раз) и не похоже на искажение частого слова (одна правка даёт слово в 10+ раз чаще). Огрехи старого распознавания
в заглавных словах правятся (кь→къ, гь→гъ, ьг/ьі→ы); слова с латиницей/цифрами/без гласных — вон.
Толкование: русский перевод из скобок или после «русча:», иначе начало толкования на КТ (с пометой «кт:»).
Источники rizafazyl / kerimov НЕ входят в словари основы (translator.BASE_SRC): анализатор слово узнаёт,
но строгая проверка написания (check_kt) его не засчитывает — текстовый слой с ошибками.

Выход: data/ka_lemmas.tsv — лемма<TAB>толкование<TAB>источник; читает build/build_lexicon.py.
Запуск:  python build/ka_lemmas.py   (после — build_lexicon.py, train.py)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph.analyzer import default, is_known  # noqa: E402

TXT = Path("D:/Claude/ct_mt/sources/text")
FILES = {"rizafazyl": "ka_riza-fazyl-diniy-sezler-ve-anlatuvlar-lugaty-2004.txt",
         "kerimov": "ka_kerimov-i-kirimtatardzha-kiyin-syozler-takhallyusler-lugati-2006.txt"}
import pymorphy3  # noqa: E402
MORPH = pymorphy3.MorphAnalyzer()
BAD = {"шартмек"}   # проверено глазами: искажение (толкование «шебек, маймун»)
RU_ONLY = re.compile(r"\b(?:и|в|на|не|что|по|для|от|из|за|к|с|о)\b")


def fix(s: str) -> str:
    s = s.replace("кь", "къ").replace("гь", "гъ").replace("ьг", "ы").replace("ьі", "ы").replace("Ь", "ъ")
    s = re.sub(r"лъ", "ль", s)
    return s.replace("Н", "н") if s.isupper() else s


def entries(src: str, text: str):
    text = re.sub(r"(?<=[а-яёъь])[-‐¬]\s*\n\s*(?=[а-яёъь])", "", text.replace("\xad", ""))   # перенос строки
    lines = [l.strip() for l in text.splitlines()]
    cur = ""
    head_re = (re.compile(r"^([А-ЯЁЪЬ][А-ЯЁЪЬ’'\- ]+(?:\s*\([^)]*\))?)\s*[—–-]\s+(.*)") if src == "rizafazyl" else
               re.compile(r"^([А-ЯЁ][а-яёъь’'\-]+(?:\s*\([^)]*\))?)\s*[—–]\s*(.*)"))
    for ln in lines:
        m = head_re.match(ln)
        if m:
            if cur:
                yield cur
            cur = ln
        elif cur:
            cur += " " + ln
    if cur:
        yield cur


def gloss_of(defn: str) -> str:
    defn = re.split(r"\s[А-ЯЁЪ][А-ЯЁЪ’\-]{2,}(?:\s[А-ЯЁЪ’\-]+)*\s*[—–]", defn)[0]   # следующая статья в той же строке
    defn = re.split(r"\s[А-ЯЁ][а-яёъь’]+(?:\s[а-яёъь]+){0,2}\s*[—–]|\s\d+\b|\s[А-ЯЁ]\s[а-яё]", defn)[0]   # хвост соседней статьи
    defn = re.sub(r"(?:\s+[А-ЯЁ][а-яёъь’]*|\([^)]*)$", "", defn.strip())   # обрывок заглавия следующей статьи
    defn = fix(defn)
    m = re.search(r"рус(?:ча)?:\s*[«\"]([^»\"]+)", defn)
    if m:
        return m.group(1).strip()
    for p in re.findall(r"\(([^()]{2,60})\)", defn):
        ws = re.findall(r"[а-яё]+", p.lower())
        if ws and len(ws) <= 5 and re.fullmatch(r"[а-яё ,\-]+", p) and all(MORPH.word_is_known(w) for w in ws)                 and not re.search("къ|гъ|нъ|дж", p):
            return p.strip()
    d = re.sub(r"\([^()]*\)", "", defn)
    d = re.split(r"[.;]", d)[0].strip(" ,")
    return "кт: " + d[:70] if d else ""


def main():
    an = default()
    from ct_morph.analyzer import corpus_freq
    freq = corpus_freq()
    letters = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"

    def ocr_like(w):
        """Редкое написание частого слова: одна правка (замена, пропуск, вставка) даёт слово в 10+ раз чаще."""
        f = freq.get(w, 0)
        cands = {w[:i] + c + w[i + 1:] for i in range(len(w)) for c in letters} | {w[:i] + w[i + 1:] for i in range(len(w))}             | {w[:i] + c + w[i:] for i in range(len(w) + 1) for c in letters}
        return any(c != w and freq.get(c, 0) >= max(10 * f, 5) for c in cands)

    def known(w):
        a = an.analyze(w, 1)
        return bool(a) and is_known(a[0])

    out: dict[str, tuple[str, str]] = {}
    stat = {}
    for src, fn in FILES.items():
        n_all = n_new = 0
        for e in entries(src, (TXT / fn).read_text(encoding="utf-8")):
            head, defn = re.split(r"\s*[—–-]\s+|\s*[—–]\s*", e, maxsplit=1) if re.search("[—–]", e) else (e, "")
            head = re.sub(r"\([^)]*\)", "", head).strip(" ,.")
            w = fix(head).lower()
            n_all += 1
            if " " in w or not re.fullmatch(r"[а-яё][а-яёъь’'\-]+", w) or len(w) < 4:
                continue
            w = w.replace("’", "").replace("'", "")
            if len(re.findall("[аеёиоуыэюя]", w)) < len(w) / 4 or w in out or known(w):
                continue
            # слово должно встречаться в корпусе, не быть искажением частого и не быть русским словом («белые»)
            if w in BAD or freq.get(w, 0) < 2 or ocr_like(w) or MORPH.word_is_known(w):
                continue
            g = gloss_of(defn)
            if not g:
                continue
            out[w] = (g, src)
            n_new += 1
        stat[src] = (n_all, n_new)
    with open(ROOT / "data" / "ka_lemmas.tsv", "w", encoding="utf-8", newline="") as f:
        f.write("# лемма\tтолкование\tисточник — build/ka_lemmas.py (Риза Фазыл 2004, Керимов 2006; kirimakademiyasi)\n")
        for w, (g, s) in sorted(out.items()):
            f.write(f"{w}\t{g}\t{s}\n")
    for s, (a, n) in stat.items():
        print(f"{s}: статей {a}, новых лемм {n}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
