"""Страницы сканов, распознанные rus+tat, но набранные латиницей (крымскотатарская латиница, турецкий).

Tesseract с rus+tat превращает латинский текст в мусор. Скрипт находит такие страницы по старому
выводу (латинских букв больше, чем кириллических) и пишет очередь: <pdf>\t<имя>\t<номера страниц>.
Перераспознавание: build/ocr/tess_latin.sh (tur+eng → pNNNN.lat.txt рядом со старыми страницами).

python build/ocr/latin_pages.py > data/raw/books/tess_latin_queue.tsv
"""
import glob
import os
import re
import sys

TESS = "D:/Claude/ct_morph/data/raw/books/tess"
LISTS = "D:/Claude/ct_mt/sources/text"
LAT = re.compile(r"[A-Za-zÇĞİIÑÖŞÜçğıñöşüâ]")
CYR = re.compile(r"[А-Яа-яЁё]")


def pdf_paths() -> dict[str, str]:
    """Имя книги → путь к PDF (по очередям распознавания)."""
    out = {}
    for lst in glob.glob(f"{LISTS}/*.txt"):
        if not re.match(r"(scans|yildiz)", os.path.basename(lst)):
            continue
        for line in open(lst, encoding="utf-8", errors="replace"):
            p = line.strip().replace("\\", "/")
            if p.lower().endswith(".pdf"):
                out[os.path.basename(p)[:-4]] = p
    return out


def latin_pages(d: str) -> list[int]:
    pages = []
    for p in sorted(glob.glob(f"{d}/p[0-9][0-9][0-9][0-9].txt")):
        t = open(p, encoding="utf-8", errors="replace").read()
        lat, cyr = len(LAT.findall(t)), len(CYR.findall(t))
        if lat >= 200 and lat > cyr:
            pages.append(int(os.path.basename(p)[1:5]))
    return pages


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pdfs = pdf_paths()
    total = 0
    for d in sorted(glob.glob(f"{TESS}/*/")):
        name = os.path.basename(d.rstrip("/\\"))
        pages = latin_pages(d)
        if not pages:
            continue
        pdf = pdfs.get(name)
        if not pdf or not os.path.exists(pdf):
            print(f"нет PDF для {name}", file=sys.stderr)
            continue
        total += len(pages)
        print(f"{pdf}\t{name}\t{','.join(map(str, pages))}")
    print(f"страниц на латинице: {total}", file=sys.stderr)


if __name__ == "__main__":
    main()
