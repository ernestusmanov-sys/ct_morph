"""
Распознанные сканы (data/raw/books/ocr/<книга>/page-NNNN.tsv, OCR Windows) → data/raw/books/<книга>.txt
для корпуса (build/corpus.py). Разворот делится по пустой вертикальной полосе на страницы, строки — сверху вниз.
Разговорник сюда не идёт — он разбирается в пары фраз (build_phrasebook.py).

Запуск:  python build/ocr_to_text.py [книга …]   (без аргументов — все, кроме разговорника)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build.build_phrasebook import gap, lines, load  # noqa: E402

OCR = ROOT / "data" / "raw" / "books" / "ocr"
SKIP = {"razgovornik"}


def page_text(words) -> str:
    if not words:
        return ""
    W = max(x + w for x, _, w, _, _ in words)
    mid = gap(words, int(W * 0.42), int(W * 0.58))
    halves = [(0, mid), (mid, W)] if mid else [(0, W)]
    out = []
    for lo, hi in halves:
        part = [w for w in words if lo <= w[0] + w[2] / 2 < hi]
        out.extend(ln["text"] for ln in lines(part))
    return "\n".join(out)


def main(names):
    for d in sorted(p for p in OCR.iterdir() if p.is_dir()):
        if (names and d.name not in names) or (not names and d.name in SKIP):
            continue
        pages = [page_text(load(f)) for f in sorted(d.glob("page-*.tsv"))]
        dst = ROOT / "data" / "raw" / "books" / f"{d.name}.txt"
        dst.write_text("\n\n".join(pages), encoding="utf-8")
        print(f"{d.name}: страниц {len(pages)}, знаков {dst.stat().st_size}")


if __name__ == "__main__":
    main(set(sys.argv[1:]))
