#!/bin/bash
# Перераспознавание латинских страниц (tur+eng) по очереди из build/ocr/latin_pages.py.
# Пишет pNNNN.lat.txt рядом со старым pNNNN.txt (rus+tat не трогаем). Продолжает с места остановки.
# bash build/ocr/tess_latin.sh <очередь.tsv> <лог>
T="/c/Program Files/Tesseract-OCR/tesseract.exe"; TD="D:/Claude/ct_morph/data/raw/tessdata"; OUT="D:/Claude/ct_morph/data/raw/books/tess"
export OMP_THREAD_LIMIT=1
Q="$1"; LOG="${2:-/dev/stdout}"
echo "== старт $(date '+%F %T')" >> "$LOG"
tmp="${TEMP:-/tmp}/tesslat_$$"; mkdir -p "$tmp"
while IFS=$'\t' read -r pdf name pages; do
  [ -z "$name" ] && continue
  d="$OUT/$name"; echo "OCR $(date +%T) $name" >> "$LOG"
  python -X utf8 - "$pdf" "$d" "$pages" "$tmp" <<'PY'
import os, sys, pymupdf
pdf, d, pages, tmp = sys.argv[1:5]
doc = pymupdf.open(pdf)
for n in map(int, pages.split(",")):
    if n <= len(doc) and not os.path.exists(f"{d}/p{n:04d}.lat.txt"):
        doc[n - 1].get_pixmap(dpi=300, colorspace=pymupdf.csGRAY).save(f"{tmp}/p{n:04d}.png")
PY
  for p in "$tmp"/p*.png; do
    [ -e "$p" ] || continue; b=$(basename "$p" .png)
    "$T" --tessdata-dir "$TD" "$p" "$tmp/x" -l tur+eng 2>/dev/null && mv -f "$tmp/x.txt" "$d/$b.lat.txt"
    rm -f "$p"
  done
done < <(tr -d '\r' < "$Q")
rmdir "$tmp" 2>/dev/null
echo "== всё $(date '+%F %T')" >> "$LOG"
