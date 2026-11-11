#!/bin/bash
# Любой скан PDF → Tesseract (rus+tat, 300 dpi) → data/raw/books/tess/<имя>.txt. Продолжает с места остановки.
# bash build/ocr/tess_pdf.sh <файл.pdf> <имя> [<файл.pdf> <имя> …]
T="/c/Program Files/Tesseract-OCR/tesseract.exe"; TD="D:/Claude/ct_morph/data/raw/tessdata"; OUT="D:/Claude/ct_morph/data/raw/books/tess"
while [ $# -ge 2 ]; do
  f="$1"; name="$2"; shift 2; d="$OUT/$name"; mkdir -p "$d"; echo "== $name $(date +%T)"
  python -X utf8 - "$f" "$d" <<'PY'
import os, sys, pymupdf
doc = pymupdf.open(sys.argv[1])
for i, page in enumerate(doc):
    p = f"{sys.argv[2]}/p{i + 1:04d}.png"
    if not os.path.exists(p[:-4] + ".txt"):
        page.get_pixmap(dpi=300, colorspace=pymupdf.csGRAY).save(p)
PY
  # tesseract.exe не открывает пути с символами вне кодовой страницы (ı в «Yıldız») — работаем через ASCII-копию
  tmp="${TEMP:-/tmp}/tess_$$"; mkdir -p "$tmp"
  for p in "$d"/p*.png; do [ -e "$p" ] || continue; mv "$p" "$tmp/x.png"; "$T" --tessdata-dir "$TD" "$tmp/x.png" "$tmp/x" -l rus+tat 2>/dev/null; mv -f "$tmp/x.txt" "${p%.png}.txt" 2>/dev/null; rm -f "$tmp/x.png"; done
  rmdir "$tmp" 2>/dev/null
  cat "$d"/p*.txt > "$OUT/$name.txt"; echo "   страниц $(ls "$d"/p*.txt | wc -l), знаков $(wc -c < "$OUT/$name.txt")"
done
echo "ГОТОВО $(date +%T)"
