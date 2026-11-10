#!/bin/bash
# «Ойконимы Крыма» (архив Усеинова, PDF со шрифтом без текстового слоя) → Tesseract rus+tat, 300 dpi.
T="/c/Program Files/Tesseract-OCR/tesseract.exe"; TD="D:/Claude/ct_morph/data/raw/tessdata"
IN="D:/новая темка/Сейран оджа АРХИВ/Компьютер/Ойконимы Крыма"; OUT="D:/Claude/ct_morph/data/raw/books/tess/oikonimy"
mkdir -p "$OUT"
for f in "$IN"/*.pdf; do
  b=$(basename "$f" .pdf); echo "== $b $(date +%T)"
  python -X utf8 - "$f" "$OUT" "$b" <<'PY'
import os, sys, pymupdf
doc = pymupdf.open(sys.argv[1])
for i, page in enumerate(doc):
    p = f"{sys.argv[2]}/{sys.argv[3]}_p{i + 1:03d}.png"
    if not os.path.exists(p[:-4] + ".txt"):
        page.get_pixmap(dpi=300, colorspace=pymupdf.csGRAY).save(p)
PY
  for p in "$OUT/${b}"_p*.png; do [ -e "$p" ] || continue; "$T" --tessdata-dir "$TD" "$p" "${p%.png}" -l rus+tat --psm 4 2>/dev/null; rm -f "$p"; done
done
echo "ГОТОВО $(date +%T)"
