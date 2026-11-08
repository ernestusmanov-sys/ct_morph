"""
Переводы КТ → РУ из выгрузки Qırım Tilim в правильном порядке — общий код для build_lexicon и build_dict.

Порядок для леммы:
  1. омонимы (лексемы с одной записью) — сначала основная: больше значений и переводов, без пометок
     «частица», «вспом.», «диал.», «устар.»;
  2. первый круг — основной (primary) перевод каждого значения по sense_order, второй — остальные переводы;
  3. переводы из значений с пометкой получают её в скобках: «вон (частица)», «палец (диал.)».
Служебные строки («глаг», «см. …», «с деепр. на -ып…») переводом не считаются.
Ручные правки — data/dict_overrides.tsv (лемма<TAB>переводы через «; »): ставятся первыми.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MINOR_LABELS = ("частица", "вспом", "диал", "устар", "редк", "прост", "уст.")
JUNK = re.compile(r"^(глаг|сущ|прил|нареч|мест|союз|част|межд|послел|числ|см\.?|ср\.?)\.?$|^см\.\s|деепр\.|"
                  r"употр|^с\s+(деепр|прич|инф|аффикс)|\d-(му|му и)\b.*знач", re.I)
# отсылка: «см. X», «диал. см. X», «юж. диал., см. X»
REF = re.compile(r"^((?:[а-яё]+\.,?\s*){0,3})см\.\s+([^();,]+)")


def _labels(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [x.strip().strip('"') for x in raw.strip("{}").split(",") if x.strip()]


def _short_label(labels: list[str]) -> str | None:
    for lab in labels:
        low = lab.lower()
        for key in MINOR_LABELS:
            if low.startswith(key):
                return {"вспом": "вспом.", "диал": "диал.", "устар": "устар.", "уст.": "устар.", "редк": "редк.",
                        "прост": "прост."}.get(key, key)
    return None


def clean(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip(" ;,.")


def overrides() -> dict[str, list[str]]:
    f = ROOT / "data" / "dict_overrides.tsv"
    out = {}
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#") and "\t" in line:
                lemma, tr = line.split("\t", 1)
                out[lemma.strip()] = [clean(x) for x in tr.split(";") if clean(x)]
    return out


def ordered_translations(raw: Path) -> dict[str, list[str]]:
    from build.build_lexicon import copy_rows

    lexemes = {}                                   # id → (lemma, homonym_index)
    for r in copy_rows(raw / "lexemes.sql"):
        if r[1] == "kt" and r[2]:
            lexemes[r[0]] = (r[2], int(r[10]) if len(r) > 10 and r[10] and r[10].isdigit() else 0)
    senses = defaultdict(list)                     # lexeme → [(order, sense_id, label, gloss)]
    for r in copy_rows(raw / "senses.sql"):
        if r[1] in lexemes:
            senses[r[1]].append((int(r[2] or 0), r[0], _short_label(_labels(r[8] if len(r) > 8 else None)), r[3]))
    trans = defaultdict(list)                      # sense → [(primary?, text)] в порядке выгрузки
    refs = {}                                      # sense → лемма из «см. …»
    for r in copy_rows(raw / "translations.sql"):
        if r[2] == "ru" and r[3]:
            t = clean(r[3])
            m = REF.match(t)
            if m:
                refs.setdefault(r[1], (m.group(2).strip(), "диал." if "диал" in t else None))
            elif t and not JUNK.search(t):
                trans[r[1]].append((r[4] == "primary", t))
    for s in senses.values():                      # отсылка в толковании значения
        for _, sid, label, gloss in s:
            g = clean(gloss or "")
            m = REF.match(g)
            if m:
                refs.setdefault(sid, (m.group(2).strip(), "диал." if "диал" in g else label))

    by_lemma = defaultdict(list)
    for lid, (lemma, hom) in lexemes.items():
        ss = sorted(senses.get(lid, []))
        n_tr = sum(len(trans.get(s[1], [])) for s in ss)
        minor = sum(1 for s in ss if s[2]) / len(ss) if ss else 1
        by_lemma[lemma].append((minor >= 0.5, -n_tr, hom, lid, ss))

    out, ov = {}, overrides()
    for lemma, lexs in by_lemma.items():
        first, rest = [], []
        for _, _, _, _, ss in sorted(lexs, key=lambda x: x[:3]):
            for _, sid, label, gloss in ss:
                items = trans.get(sid, [])
                if not items and gloss and not JUNK.search(gloss) and not REF.match(clean(gloss)):
                    items = [(True, clean(gloss))]
                items = sorted(items, key=lambda x: not x[0])      # primary первым, остальное — как в базе
                tag = f" ({label})" if label else ""
                for i, (_, t) in enumerate(items):
                    (first if i == 0 else rest).append(t + tag)
        seen, res = set(), []
        for t in ov.get(lemma, []) + first + rest:
            if t not in seen:
                seen.add(t)
                res.append(t)
        if res:
            out[lemma] = res
    # статьи-отсылки «см. X»: переводы X с пометкой «= X»
    for lemma, lexs in by_lemma.items():
        if lemma in out:
            continue
        for *_, ss in lexs:
            target = next((refs[s[1]] for s in ss if s[1] in refs), None)
            if target:
                main, label = target
                out[lemma] = [f"= {main}" + (f" ({label})" if label else "")] + \
                    [t for t in out.get(main, []) if not t.startswith("= ")][:5]
                break
    for lemma, tr in ov.items():
        out.setdefault(lemma, tr)
    return out
