"""Очистка строк корпуса (27.11, поручение владельца: «корпус должен быть эталонным»).

Аудит выборки 20 тыс. строк (tools/corpus_audit.py): дубли 24 %, обрывки по переносу строки, испорченная кодировка
(cp1251, прочитанная как latin-1: «Êåçëåâíèíú» = «Кезлевнинъ»), строки на украинском, строки-пары словаря с
русским переводом, мусор распознавания с латиницей.

clean(line) → исправленная строка или None (строку не брать) и причина. Дубли считает Cleaner (по всем строкам).
"""
from __future__ import annotations

import collections
import re

# участки из ≥ 2 подряд букв À-ÿ (с пробелами/знаками между ними); одиночные ç, ü, ö в латинице не трогаются
MOJ_RUN = re.compile(r"[À-ÿ]{2,}(?:[\s,.;:!?«»\"'()\-–—0-9]+[À-ÿ]{2,})*")
UKR = re.compile(r"[іїєґІЇЄҐ]")
LAT = re.compile(r"[A-Za-zÇçĞğİıÑñÖöŞşÜüÂâ]")
CYR = re.compile(r"[а-яёА-ЯЁ]")
WORD = re.compile(r"[а-яёъьА-ЯЁЪЬ]+(?:-[а-яёъьА-ЯЁЪЬ]+)*")
# обрыв по переносу/вёрстке: строка кончается одиночной буквой (кроме «о», «а», «э», «и» — это слова) или дефисом
CUT = re.compile(r"(?:\s[б-джзй-нп-тф-щБ-ДЖЗЙ-НП-ТФ-Щ]|-)\s*$")


def _fix_moj(m: re.Match) -> str:
    s = m.group(0)
    try:
        return s.encode("cp1252" if "€" in s else "latin-1").decode("cp1251")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def repair(line: str) -> str:
    """Починить кодировку внутри строки (только участки из À-ÿ, остальное не трогать)."""
    if not re.search(r"[À-ÿ]{3,}", line):
        return line
    line = MOJ_RUN.sub(_fix_moj, line)
    # одиночные испорченные буквы вплотную к кириллице («òутабилюв» = «тутабилюв») — в строке, где порча уже есть
    return re.sub(r"(?<=[а-яёА-ЯЁ])[À-ÿ]|[À-ÿ](?=[а-яёА-ЯЁ])", _fix_moj, line)


# разметка и служебные знаки, которые убираются из строки (27.11, второй проход): **жирный**, # заголовок,
# мягкий перенос, знак ударения, сноски Библии (†), нумерация аятов «| |197.||», эмодзи
MD = re.compile(r"\*(?:\s*\*)+|__+|^\s*#+\s*|^\s*[•*]\s+")
QURAN_NUM = re.compile(r"\|?\s*\|\s*\d+\.\s*\|\|")
EMOJI = re.compile("[\U0001F000-\U0001FFFF\u2600-\u27BF\uFE0F\u200B-\u200D]")
# чужие алфавиты и формулы: казахские/татарские буквы, арабское письмо, греческие буквы, TeX, нулевой байт
ALIEN = re.compile(r"[өүұіӨҮҰІ\u0600-\u06FF\u0370-\u03FF\x00$\\{}]")
OK_CH = re.compile(r"[а-яёА-ЯЁa-zA-ZÇçĞğİıÑñÖöŞşÜüÂâ0-9\s.,;:!?«»\"'()\-–—…/%№„“”’‘]")


TATAR_KEYS = str.maketrans({"ң": "нъ", "Ң": "Нъ", "ғ": "гъ", "Ғ": "Гъ", "қ": "къ", "Қ": "Къ", "һ": "х", "Һ": "Х",
                            "ә": "э", "Ә": "Э"})


def tidy(line: str) -> str:
    """Убрать разметку и служебные знаки (не меняя слов)."""
    line = line.replace("\xad", "").replace("\u0301", "").replace("\u2020", "")   # перенос, ударение, †
    # буквы татарской/казахской раскладки в крымскотатарском тексте: оларның, къышлағында, Аллаһ, әмир (27.11);
    # строки с ө ү ұ і (настоящий казахский/татарский) отсеивает junk()
    line = line.translate(TATAR_KEYS).replace("нъь", "нъ")   # Пейгъамберниңь
    line = QURAN_NUM.sub(" ", line)
    line = EMOJI.sub("", line)
    line = MD.sub("", line)
    return re.sub(r"\s{2,}", " ", line).strip()


def junk(line: str) -> bool:
    """Мусор распознавания/вёрстки: чужие алфавиты или ≥ 3 % (и не меньше 2) посторонних знаков (| = + ~ < > ■ …)."""
    if ALIEN.search(line):
        return True
    bad = len(line) - len(OK_CH.findall(line))
    return bad >= max(2, 0.03 * len(line))


class Cleaner:
    def __init__(self, russian=None):
        """russian(w) → True, если слово русское и не крымскотатарское (pymorphy + ct_morph; задаёт вызывающий)."""
        self.seen: set[int] = set()
        self.stat: collections.Counter[str] = collections.Counter()
        self.russian = russian

    def __call__(self, line: str) -> str | None:
        line = tidy(repair(line))
        if not line:
            return None
        if junk(line):
            self.stat["мусор знаков / чужой алфавит"] += 1
            return None
        if "�" in line:
            self.stat["кодировка (�)"] += 1
            return None
        if UKR.search(line):
            self.stat["украинский"] += 1
            return None
        lat, cyr = len(LAT.findall(line)), len(CYR.findall(line))
        if lat > 0.3 * max(1, lat + cyr):
            self.stat["латиница"] += 1
            return None
        if CUT.search(line):
            self.stat["обрывок"] += 1
            return None
        ws = WORD.findall(line.lower())
        if self.russian is not None and ws and sum(1 for w in ws if self.russian(w)) > 0.3 * len(ws):
            self.stat["русский"] += 1
            return None
        key = hash(re.sub(r"\W+", " ", line.lower()).strip())
        if key in self.seen:
            self.stat["дубль"] += 1
            return None
        self.seen.add(key)
        return line
