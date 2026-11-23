#!/bin/bash
# Акъмоллаев «Къырымтатар тилининъ амелияты»: скан мелкий (разворот 1021×793 точек на две страницы) — rus+tat по
# исходному разрешению путает и/н, п/л. Здесь каждая страница разворота отдельно, увеличение ×4 (pymupdf),
# psm 4, 4 потока. Выход: data/raw/books/tess/akmollaev_ameliyat_x4/p<разворот>{L,R}.txt и akmollaev_ameliyat_x4.txt
T="/c/Program Files/Tesseract-OCR/tesseract.exe"; TD="D:/Claude/ct_morph/data/raw/tessdata"
D="D:/Claude/ct_morph/data/raw/books/tess/akmollaev_ameliyat_x4"; mkdir -p "$D"
python -X utf8 - "$D" <<'PY'
import glob, os, sys, pymupdf
d = pymupdf.open(glob.glob("D:/Claude/ct_morph/Новая папка/1ak_mollaev*")[0])
for i, p in enumerate(d):
    r = p.rect
    for k, clip in (("L", pymupdf.Rect(0, 0, r.width / 2, r.height)), ("R", pymupdf.Rect(r.width / 2, 0, r.width, r.height))):
        out = f"{sys.argv[1]}/p{i + 1:03d}{k}.png"
        if not os.path.exists(out[:-4] + ".txt"):
            p.get_pixmap(matrix=pymupdf.Matrix(4, 4), clip=clip, colorspace=pymupdf.csGRAY).save(out)
PY
ls "$D"/*.png 2>/dev/null | xargs -P 4 -I{} sh -c 'f="{}"; OMP_THREAD_LIMIT=1 "'"$T"'" --tessdata-dir "'"$TD"'" "$f" "${f%.png}" -l rus+tat --psm 4 2>/dev/null && rm -f "$f"'
cat "$D"/p*.txt > "$D.txt"; echo "готово: $(ls "$D"/*.txt | wc -l) страниц, $(wc -c < "$D.txt") байт"
