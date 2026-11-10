#!/bin/bash
# Плохие сканы — Tesseract (rus+tat, 300 dpi): data/raw/books/tess/<книга>.txt. Продолжает с места остановки.
T="/c/Program Files/Tesseract-OCR/tesseract.exe"; TD="D:/Claude/ct_morph/data/raw/tessdata"
IN="D:/Claude/ct_morph/Новая папка"; OUT="D:/Claude/ct_morph/data/raw/books/tess"
declare -A NAME=(
 ["1ak_mollaev_e_k_rymtatar_tilinin_ameliyaty (1).pdf"]=akmollaev_ameliyat
 ["8724_memetov_istochniki_formirovaniya_leksiki_krimskih_tatar_1989.pdf"]=memetov_leksika_1989
 ["А. Мeметов иноязычные заимствования в крымскотатарском языке.pdf"]=memetov_zaimstvovaniya
 ["7667_selendili_materiali_po_dialektologii_krimskotatarskogo_yazika_2017.pdf"]=selendili_dialektologiya
)
for f in "${!NAME[@]}"; do
  d="$OUT/${NAME[$f]}"; mkdir -p "$d"; echo "== ${NAME[$f]} $(date +%T)"
  python -X utf8 - "$IN/$f" "$d" <<'PY'
import sys, pymupdf
doc = pymupdf.open(sys.argv[1])
for i, page in enumerate(doc):
    p = f"{sys.argv[2]}/p{i + 1:04d}.png"
    import os
    if not os.path.exists(p.replace(".png", ".txt")):
        page.get_pixmap(dpi=300, colorspace=pymupdf.csGRAY).save(p)
PY
  for p in "$d"/p*.png; do [ -e "$p" ] || continue; "$T" --tessdata-dir "$TD" "$p" "${p%.png}" -l rus+tat 2>/dev/null; rm -f "$p"; done
  cat "$d"/p*.txt > "$OUT/${NAME[$f]}.txt"; echo "   знаков: $(wc -c < "$OUT/${NAME[$f]}.txt")"
done
echo "ГОТОВО $(date +%T)"
