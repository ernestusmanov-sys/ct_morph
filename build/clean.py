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


class Cleaner:
    def __init__(self, russian=None):
        """russian(w) → True, если слово русское и не крымскотатарское (pymorphy + ct_morph; задаёт вызывающий)."""
        self.seen: set[int] = set()
        self.stat: collections.Counter[str] = collections.Counter()
        self.russian = russian

    def __call__(self, line: str) -> str | None:
        line = repair(line)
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
