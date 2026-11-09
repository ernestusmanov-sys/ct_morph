"""
Чистка распознанного текста старых сканов: путаница букв OCR (и→н, с→е, в→з, ъ→ь, л→п…).
Незнакомое слово (анализатор не нашёл корня) пробуется с заменами — не больше двух; вариант принимается,
только если анализатор узнаёт его. Иначе слово остаётся как было (corpus.py отбросит строку, если в ней
мало крымскотатарских слов).

Запуск:  python build/ocr_fix.py data/raw/books/<книга>.txt   (исправляет файл на месте, печатает долю)
"""
from __future__ import annotations

import itertools
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph.analyzer import default  # noqa: E402

# что OCR пишет вместо настоящей буквы: распознано → возможные настоящие
CONFUSE = {"н": "и", "и": "н", "е": "с", "с": "е", "з": "в", "в": "з", "ь": "ъ", "п": "лн", "т": "г", "ш": "щ",
           "1": "л", "ы": "ь", "о": "е", "а": "д", "д": "а"}
AN = default()


def known(w: str) -> bool:
    a = AN.analyze(w, 1)
    return bool(a) and a[0].lemma is not None and not a[0].notes


@lru_cache(maxsize=None)
def fix(w: str) -> str:
    low = w.lower()
    if len(low) < 3 or known(low):
        return w
    pos = [i for i, c in enumerate(low) if c in CONFUSE]
    for k in (1, 2):
        best = None
        for idx in itertools.combinations(pos, k):
            for repl in itertools.product(*(CONFUSE[low[i]] for i in idx)):
                cand = list(low)
                for i, r in zip(idx, repl):
                    cand[i] = r
                c = "".join(cand)
                if known(c):
                    best = c
                    break
            if best:
                break
        if best:
            return best if w.islower() else best.capitalize() if w[:1].isupper() else best
    return w


def main(path: Path):
    t = path.read_text(encoding="utf-8")
    t = re.sub(r"([кгКГ])ь(?=[а-яё])", r"\1ъ", t)
    words = re.findall(r"[А-Яа-яЁё]+", t)
    before = sum(known(w.lower()) for w in words if len(w) > 2)
    t = re.sub(r"[А-Яа-яЁё]+", lambda m: fix(m.group(0)), t)
    words = re.findall(r"[А-Яа-яЁё]+", t)
    after = sum(known(w.lower()) for w in words if len(w) > 2)
    n = sum(1 for w in words if len(w) > 2)
    path.write_text(t, encoding="utf-8")
    print(f"{path.name}: узнаваемых слов {100 * before / n:.0f}% → {100 * after / n:.0f}%")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
