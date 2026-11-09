"""PDF → page-NNNN.png (длинная сторона ≤ 2500 px — предел OCR Windows ~2600).
python render.py file.pdf outdir [first last]"""
import sys
from pathlib import Path

import pymupdf

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
doc = pymupdf.open(src)
first = int(sys.argv[3]) if len(sys.argv) > 3 else 1
last = int(sys.argv[4]) if len(sys.argv) > 4 else doc.page_count
for i in range(first - 1, last):
    p = out / f"page-{i + 1:04d}.png"
    if p.exists():
        continue
    page = doc[i]
    zoom = 2500 / max(page.rect.width, page.rect.height)
    page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY).save(p)
print(doc.page_count)
