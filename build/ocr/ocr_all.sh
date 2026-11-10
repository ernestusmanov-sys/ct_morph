#!/bin/bash
# Все сканы из «Новая папка»: страницы → PNG → OCR Windows (по книге), с продолжением после остановки.
S="$(cd "$(dirname "$0")" && pwd)"
IN="D:/Claude/ct_morph/Новая папка"; OUT="D:/Claude/ct_morph/data/raw/books/ocr"
declare -A NAME=(
 ["Memetov_A_Russko-Krymsko-tatarskiy_razgovornik.pdf"]=razgovornik
 ["2338_6-_.pdf"]=book_2338
 ["366_drslk_7_snf_qt_tili_amemetov.cmprsd.pdf"]=sinif_7
 ["374_drslk_9_snf_qt_tili_memetov_akmollayev_aliyeva_cmprsd.pdf"]=sinif_9
 ["384_drslk_11_snf_qrt_tili_amemetov.pdf"]=sinif_11
 ["4291_5_1_.pdf"]=book_4291
 ["8724_memetov_istochniki_formirovaniya_leksiki_krimskih_tatar_1989.pdf"]=memetov_leksika_1989
 ["А. Мeметов иноязычные заимствования в крымскотатарском языке.pdf"]=memetov_zaimstvovaniya
)
for f in "Memetov_A_Russko-Krymsko-tatarskiy_razgovornik.pdf" "2338_6-_.pdf" "366_drslk_7_snf_qt_tili_amemetov.cmprsd.pdf" "374_drslk_9_snf_qt_tili_memetov_akmollayev_aliyeva_cmprsd.pdf" "384_drslk_11_snf_qrt_tili_amemetov.pdf" "4291_5_1_.pdf" "8724_memetov_istochniki_formirovaniya_leksiki_krimskih_tatar_1989.pdf" "А. Мeметов иноязычные заимствования в крымскотатарском языке.pdf"; do
  d="$OUT/${NAME[$f]}"
  echo "== ${NAME[$f]} $(date +%T)"
  python -X utf8 "$S/render.py" "$IN/$f" "$d" >/dev/null || { echo "render failed: $f"; continue; }
  powershell -NoProfile -ExecutionPolicy Bypass -File "$S/ocr.ps1" -Dir "$d" 2>&1 | head -3
  rm -f "$d"/page-*.png
  echo "   страниц: $(ls "$d"/*.tsv | wc -l)"
done
echo "ГОТОВО $(date +%T)"
