"""
Перераспознавание монографии А. Меметова «Крымскотатарский язык» (сканы разворотов, ct_mt/sources/user/...pdf).
Прежнее распознавание (tess/memetov_monografiya_*) делило разворот пополам по геометрии — часть строк у переплёта
обрезана. Здесь: разворот → картинка ×2, переплёт ищется по самому светлому столбцу в середине (40–60 % ширины),
каждая страница отдельно, tesseract rus+tat, psm 4.
Итог: data/raw/books/tess/memetov_mono_x2/s<NNN>{L,R}.txt; повторный запуск пропускает готовые.

  python build/ocr/memetov_mono.py [потоков=4]
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pymupdf

PDF = "D:/Claude/ct_mt/sources/user/memetov_krymskotatarskiy_yazyk_monografiya.pdf"
OUT = Path("D:/Claude/ct_morph/data/raw/books/tess/memetov_mono_x2")
TMP = OUT / "_png"
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(exist_ok=True)
env = dict(os.environ, OMP_THREAD_LIMIT="1")


def gutter(gray):
    w = gray.shape[1]
    lo, hi = int(w * 0.4), int(w * 0.6)
    col = gray[:, lo:hi].mean(axis=0)
    return lo + int(np.argmax(col))


def job(i):
    if (OUT / f"s{i + 1:03d}R.txt").exists():
        return
    d = pymupdf.open(PDF)
    page = d[i]
    small = page.get_pixmap(colorspace=pymupdf.csGRAY)          # 1:1 — найти переплёт
    g = np.frombuffer(small.samples, dtype=np.uint8).reshape(small.height, small.width)
    r = page.rect
    x = r.x0 + gutter(g) * r.width / small.width
    for side, clip in (("L", pymupdf.Rect(r.x0, r.y0, x, r.y1)), ("R", pymupdf.Rect(x, r.y0, r.x1, r.y1))):
        png = TMP / f"s{i + 1:03d}{side}.png"
        page.get_pixmap(matrix=pymupdf.Matrix(4, 4), clip=clip, colorspace=pymupdf.csGRAY).save(png)
        base = OUT / f"s{i + 1:03d}{side}"
        subprocess.run(["C:/Program Files/Tesseract-OCR/tesseract.exe", str(png), str(base), "--tessdata-dir",
                        "D:/Claude/ct_morph/data/raw/tessdata", "-l", "rus+tat", "--psm", "4"],
                       env=env, capture_output=True)
        png.unlink(missing_ok=True)
    print("разворот", i + 1, flush=True)


n = len(pymupdf.open(PDF))
with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
    list(ex.map(job, range(n)))
print("ГОТОВО", n)
