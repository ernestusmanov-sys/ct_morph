"""Собрать tess/<книга>.txt заново: латинские страницы — из перераспознавания tur+eng (pNNNN.lat.txt),
переведённые в кириллицу (ct_morph.latcyr), остальные — прежние rus+tat (pNNNN.txt).

Латинская страница берётся, только если похожа на крымскотатарскую латиницу:
есть q/ñ (≥2% слов) и почти нет x/ə (азербайджанский) — турецкий и азербайджанский отсекаются.
Такие страницы выбрасываются совсем (прежний мусор rus+tat тоже не берём).

python build/ocr/merge_latin.py            # все книги, где есть .lat.txt
"""
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ct_morph.latcyr import lat2cyr  # noqa: E402

TESS = Path("D:/Claude/ct_morph/data/raw/books/tess")
WORD = re.compile(r"[A-Za-zÇĞİIÑÖŞÜçğıñöşüâÂəƏ]+")


def kind(text: str) -> str:
    ws = [w.lower() for w in WORD.findall(text) if len(w) > 1]
    if len(ws) < 30:
        return "мало"
    q = sum(("q" in w or "ñ" in w) for w in ws) / len(ws)
    x = sum(("x" in w or "ə" in w) for w in ws) / len(ws)
    if x > 0.005:
        return "аз"
    return "кт" if q >= 0.02 else "тур"


def main():
    stats = Counter()
    for d in sorted(p for p in TESS.iterdir() if p.is_dir() and any(p.glob("*.lat.txt"))):
        parts, kinds = [], Counter()
        for p in sorted(d.glob("p[0-9][0-9][0-9][0-9].txt")):
            lat = p.with_suffix(".lat.txt")
            if lat.exists():
                t = lat.read_text(encoding="utf-8", errors="replace")
                k = kind(t)
                kinds[k] += 1
                if k == "кт":
                    parts.append(lat2cyr(t))
            else:
                parts.append(p.read_text(encoding="utf-8", errors="replace"))
                kinds["кир"] += 1
        (TESS / f"{d.name}.txt").write_text("".join(parts), encoding="utf-8")
        stats.update(kinds)
        print(f"{d.name[:60]:60} {dict(kinds)}")
    print("итого страниц:", dict(stats))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
