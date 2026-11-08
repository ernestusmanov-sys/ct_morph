"""
Русско-крымскотатарский разговорник А. Меметова (скан) → пары фраз для переводчика.

Вход: data/raw/books/ocr/razgovornik/page-NNNN.tsv — слова с координатами из OCR Windows (скрипт ocr.ps1;
страница скана — разворот из двух страниц, на каждой две колонки: русская и крымскотатарская).
Выход: data/phrasebook.json — [{ru, kt, section, page, ru_lemmas}].

Разбор страницы:
  1. разворот делится по пустой вертикальной полосе посередине, каждая половина — так же на две колонки;
  2. слова колонки собираются в строки по высоте;
  3. строка, у которой в соседней колонке есть строка на той же высоте, начинает новую пару, остальные —
     продолжения (перенос «пожа-/луйста»);
  4. строки заглавными в обеих колонках — название раздела;
  5. образец с многоточием и сдвинутые под ним строки («Можно пригласить тебя (вас)...?» + «в гости» /
     «мусафирликке») раскрываются в полные фразы.
Запуск:  python build/build_phrasebook.py
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "books" / "ocr" / "razgovornik"


def load(path: Path) -> list[tuple[int, int, int, int, str]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) == 5 and p[4].strip():
            out.append((int(p[0]), int(p[1]), int(p[2]), int(p[3]), p[4]))
    return out


def gap(words, lo: int, hi: int) -> int | None:
    """Середина самой широкой пустой вертикальной полосы в [lo, hi)."""
    if hi <= lo:
        return None
    cover = [0] * (hi - lo)
    for x, _, w, _, _ in words:
        for i in range(max(x, lo), min(x + w, hi)):
            cover[i - lo] += 1
    best, start, run = (0, None), None, 0
    for i, c in enumerate(cover + [1]):
        if c == 0:
            start = i if start is None else start
        elif start is not None:
            if i - start > best[0]:
                best = (i - start, lo + (start + i) // 2)
            start = None
    return best[1] if best[0] >= 15 else None


def lines(words) -> list[dict]:
    if not words:
        return []
    h = statistics.median(w[3] for w in words)
    out = []
    for w in sorted(words, key=lambda w: w[1] + w[3] / 2):
        cy = w[1] + w[3] / 2
        if out and abs(cy - out[-1]["cy"]) < 0.6 * h:
            out[-1]["words"].append(w)
        else:
            out.append({"cy": cy, "words": [w]})
    for ln in out:
        ln["words"].sort(key=lambda w: w[0])
        ln["x"] = ln["words"][0][0]
        ln["text"] = " ".join(w[4] for w in ln["words"])
        ln["right"] = max(w[0] + w[2] for w in ln["words"])
        ln["h"] = h
    return out


def join(parts: list[str]) -> str:
    s = ""
    for p in parts:
        if s.endswith("-") and p[:1].islower():
            s = s[:-1] + p
        else:
            s = (s + " " + p).strip()
    s = re.sub(r"\s+([,.!?:;)])", r"\1", s)
    s = re.sub(r"\(\s+", "(", s)
    return s


def is_header(t: str) -> bool:
    letters = [c for c in t if c.isalpha()]
    return len(letters) >= 3 and sum(c.isupper() for c in letters) / len(letters) > 0.8


def column_items(col_lines) -> list[dict]:
    """Фразы одной колонки: новая — со строки с заглавной (или сдвинутой вправо — вставка в образец),
    продолжение — строка со строчной/скобки на том же отступе или после переноса «-»."""
    items = []
    if not col_lines:
        return items
    left = min(ln["x"] for ln in col_lines)
    right = max(ln["right"] for ln in col_lines)
    for ln in col_lines:
        t = ln["text"]
        first = t.lstrip("—–-•* ")[:1]
        if items:
            prev = items[-1]
            last = prev["lines"][-1]
            # перенос — только если предыдущая строка дошла почти до правого края колонки
            # (короткие строки списка «в гости / в кино» — отдельные фразы)
            wrapped = prev["right"] > left + 0.7 * (right - left) or last.endswith("-")
            lower = first.islower() or first in "(,"
            cont = wrapped and ln["x"] <= prev["x"] + 25 and (
                last.endswith("-") or (lower and not re.search(r"[.!?]$", last)))
            if cont:
                prev["lines"].append(t)
                prev["cys"].append(ln["cy"])
                prev["right"] = ln["right"]
                continue
        items.append({"lines": [t], "cys": [ln["cy"]], "x": ln["x"], "cy": ln["cy"], "h": ln["h"],
                      "right": ln["right"]})
    return items


def split_by(items, other) -> list[dict]:
    """Строка-«продолжение», напротив которой в другой колонке начинается фраза, — на самом деле новая фраза."""
    starts = [o["cy"] for o in other]
    out = []
    for it in items:
        cur = None
        for t, cy in zip(it["lines"], it["cys"]):
            if cur is None or any(abs(cy - s) < 0.5 * it["h"] for s in starts):
                cur = {**it, "lines": [t], "cys": [cy], "cy": cy}
                out.append(cur)
            else:
                cur["lines"].append(t)
                cur["cys"].append(cy)
    return out


def pairs_of_column(ru_lines, kt_lines):
    """Фразы двух колонок по порядку: пара, если начала на одной высоте (с допуском на перекос скана)."""
    ru, kt = column_items(ru_lines), column_items(kt_lines)
    ru, kt = split_by(ru, kt), split_by(kt, ru)
    items, i, j = [], 0, 0
    while i < len(ru) and j < len(kt):
        dy = ru[i]["cy"] - kt[j]["cy"]
        tol = 1.0 * ru[i]["h"]
        if abs(dy) < tol:
            items.append({"ru": ru[i]["lines"], "kt": kt[j]["lines"], "x": ru[i]["x"]})
            i, j = i + 1, j + 1
        elif dy < 0:
            i += 1          # русская фраза без пары (заголовок, сбой распознавания) — пропустить
        else:
            j += 1
    return items


def expand(items):
    """Образец с «...» + сдвинутые строки под ним → полные фразы."""
    out, parent = [], None
    dots = re.compile(r"\.{2,}|…")
    for it in items:
        ru, kt = join(it["ru"]), join(it["kt"])
        ru = re.sub(r"(\.{2,}|…)\s*р\b", r"\1?", ru)            # OCR: «...?» → «...р»
        if parent and it["x"] > parent["x"] + 25 and not is_header(ru):
            if not (dots.search(parent["ru"]) and dots.search(parent["kt"])):
                continue      # многоточие потерялось при распознавании — куда вставлять, неизвестно
            pru = re.sub(r"\.{2,}|…", " " + ru + " ", parent["ru"], count=1)
            pkt = re.sub(r"\.{2,}|…", " " + kt + " ", parent["kt"], count=1)
            out.append({"ru": re.sub(r"\s+([?!.,])", r"\1", re.sub(r"\s+", " ", pru)).strip(),
                        "kt": re.sub(r"\s+([?!.,])", r"\1", re.sub(r"\s+", " ", pkt)).strip()})
            continue
        parent = {"ru": ru, "kt": kt, "x": it["x"]} if re.search(r"\.{2,}|…", ru) else None
        if parent:
            continue          # сам образец без вставки — не фраза
        out.append({"ru": ru, "kt": kt})
    return out


def page_pairs(words):
    W = max(x + w for x, _, w, _, _ in words)
    mid = gap(words, int(W * 0.4), int(W * 0.6)) or W // 2
    res = []
    for lo, hi in ((0, mid), (mid, W)):
        half = [w for w in words if lo <= w[0] + w[2] / 2 < hi]
        if not half:
            continue
        left = min(w[0] for w in half)
        right = max(w[0] + w[2] for w in half)
        b = gap(half, left + int((right - left) * 0.3), left + int((right - left) * 0.7))
        if b is None:
            continue
        ru = lines([w for w in half if w[0] + w[2] / 2 < b])
        kt = lines([w for w in half if w[0] + w[2] / 2 >= b])
        res.append(pairs_of_column(ru, kt))
    return res


def main():
    from ct_morph.translator import kt_lemma_set, ru_lemma_set
    out, section = [], None
    for f in sorted(SRC.glob("page-*.tsv")):
        words = load(f)
        if len(words) < 20:
            continue
        for items in page_pairs(words):
            for p in expand(items):
                if is_header(p["ru"]) and is_header(p["kt"]):
                    section = f"{p['ru']} / {p['kt']}"
                    continue
                if not re.search(r"[а-яё]{2}", p["ru"].lower()) or not re.search(r"[а-яё]{2}", p["kt"].lower()):
                    continue
                if re.fullmatch(r"[\d\s.,]+", p["ru"]):
                    continue
                nr, nk = len(p["ru"].split()), len(p["kt"].split())
                if nk > 3 * nr + 2 or nr > 3 * nk + 2:
                    continue      # колонки съехали — пара ненадёжна
                # в разговорнике (старое издание) «екъ» — нынешнее «ёкъ»
                p["kt"] = re.sub(r"(?<![а-яёА-ЯЁ])([Ее])къ(?![а-яё])",
                                 lambda m: ("Ё" if m.group(1) == "Е" else "ё") + "къ", p["kt"])
                p.update(section=section, page=int(f.stem.split("-")[1]),
                         ru_lemmas=sorted(ru_lemma_set(p["ru"])), kt_lemmas=sorted(kt_lemma_set(p["kt"])))
                p["checked"] = confirmed(p)
                out.append(p)
    json.dump(out, open(ROOT / "data" / "phrasebook.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"пар фраз: {len(out)}, подтверждены словарём: {sum(p['checked'] for p in out)}, "
          f"разделов: {len({p['section'] for p in out})}")


def confirmed(p) -> bool:
    """Колонки не съехали: хотя бы одно крымскотатарское слово по словарю переводится словом русской фразы."""
    from ct_morph.translator import _dict, _morph, kt_lemma_set
    d, m = _dict(), _morph()

    def ru_l(t):
        return {m.parse(w)[0].normal_form for w in re.findall(r"[а-яё]+", t.lower())}
    ru = ru_l(p["ru"])
    for lemma in kt_lemma_set(p["kt"]) | {w.lower() for w in re.findall(r"[А-Яа-яЁёЪъЬь]+", p["kt"])}:
        for tr in d["kt2ru"].get(lemma, [])[:8]:
            if ru & ru_l(re.sub(r"\(.*?\)", "", tr)):
                return True
    return False


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
