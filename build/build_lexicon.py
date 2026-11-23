"""
Словарь корней для анализатора — из базы Qırım Tilim и орфоэпического словаря.

Вход (выгрузка pg_restore -a таблиц схемы lang, см. build/export_qt.sh):
  lexemes.sql, senses.sql, word_frequency.sql, lexeme_variants.sql
  + каталог phase0/parsed/orthoepic (JSON орфоэпического словаря).
Выход: data/lexicon.json — список статей {lemma, root, cat, freq, back, alt, gloss, src}.

* cat: V — глагол (лемма на -макъ/-мек, корень = основа), N — всё остальное (имя, прилагательное, наречие:
  у них одна парадигма). Части речи в базе не проставлены — так надёжнее, чем угадывать.
* back: ряд последней гласной основы. Из латиницы орфоэпического словаря (öke → передний), иначе эвристика.
* alt: орфоэпический словарь помечает чередование на конце (~гъы, ~ги, -би): аякъ → аягъы, китап → китабы.

Запуск:  python build/build_lexicon.py data/raw ../новая\\ темка/phase0/parsed/orthoepic
"""
from __future__ import annotations

import glob
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph.orth import back_vowel, to_internal  # noqa: E402

LATIN_BACK = set("aıouâû")  # â, û: «а», «у» после мягкой согласной — задний ряд (evlât → эвлятлар)
LATIN_FRONT = set("eiöü")


# 19.11 (2): ещё 8 по переводам словарей Сейрана оджа/Lügat (оймакъ «напёрсток», сокъмакъ «тропа», ырмакъ, башмакъ,
# берджимек, тармакъ, аргъымакъ, сыртмакъ). Диал. этмек «хлеб», бармакъ «палец» НЕ добавлены — частые глаголы.
# Существительные на -макъ/-мек: без пометы части речи в словаре любое такое слово считалось глаголом
# (пар-магъ-ым, ир-макъ с «ошибкой гармонии»; отьмек «хлеб» ×798 в корпусе разбирался как глагол). 19.11.
NOUN_MAK = {"пармакъ", "къармакъ", "кольмек", "ирмакъ", "ильмек", "чомакъ", "ахмакъ", "маймакъ", "токъмакъ",
            "чёльмек", "тамакъ", "сюмек", "къасмакъ", "шамек", "ямакъ", "яшмакъ", "арамтамакъ", "татлытамакъ",
            "балкъаймакъ", "аймакъ", "алтыпармакъ", "бешпармакъ", "дон-кольмек", "чанакъ-чёльмек", "юмакъ",
            "басамакъ", "берджимек", "тармакъ", "аргъымакъ", "сыртмакъ"}
NOUN_MAK_ALSO = {"отьмек", "емек", "эмек", "къаймакъ", "айдамакъ", "такъмакъ", "чакъмакъ",
                 "оймакъ", "сокъмакъ", "ырмакъ", "башмакъ"}   # и глагол, и существительное
NOUN_MAK_GLOSS = {"басамакъ": "ступенька; ступень", "отьмек": "хлеб", "емек": "еда; блюдо", "эмек": "труд",
                  "къаймакъ": "сливки", "айдамакъ": "разбойник", "такъмакъ": "причитание; частушка",
                  "чакъмакъ": "огниво; кресало", "оймакъ": "напёрсток", "сокъмакъ": "тропа (заросшая)",
                  "ырмакъ": "ручей", "башмакъ": "башмак; телёнок двух лет", "берджимек": "чечевица",
                  "тармакъ": "ответвление; ветвь", "аргъымакъ": "аргамак (породистый конь)", "сыртмакъ": "силок"}   # Сейран оджа кт-рус; Lügat 28837: чакъмакъташны чакъмакънен чакъып


def copy_rows(path: Path):
    """Строки COPY … FROM stdin из выгрузки pg_restore."""
    inside = False
    for line in io.open(path, encoding="utf-8"):
        if line.startswith("COPY "):
            inside = True
            continue
        if inside:
            if line.startswith("\\."):
                return
            yield [None if c == "\\N" else _unescape(c) for c in line.rstrip("\n").split("\t")]


def _unescape(s: str) -> str:
    return re.sub(r"\\(.)", lambda m: {"t": "\t", "n": "\n", "\\": "\\"}.get(m.group(1), m.group(1)), s)


def latin_back(latin: str) -> bool | None:
    for ch in reversed(latin.lower()):
        if ch in LATIN_BACK:
            return True
        if ch in LATIN_FRONT:
            return False
    return None


def clean_lemma(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s*[\(\[].*$", "", s)
    s = re.sub(r"\d+$", "", s)
    return s.strip(" ,;.")


CYR2LAT = [("гъ", "ğ"), ("къ", "q"), ("нъ", "ñ"), ("дж", "c"), ("б", "b"), ("в", "v"), ("г", "g"), ("д", "d"),
           ("ж", "j"), ("з", "z"), ("к", "k"), ("л", "l"), ("м", "m"), ("н", "n"), ("п", "p"), ("р", "r"), ("с", "s"),
           ("т", "t"), ("ф", "f"), ("х", "h"), ("ч", "ç"), ("ш", "ş"), ("ц", "ts"), ("щ", "şç")]


def skeleton_cyr(w: str) -> str:
    for c, l in CYR2LAT:
        w = w.replace(c, l)
    return re.sub(r"[^a-zçğñşq]", "", w)


def skeleton_lat(w: str) -> str:
    return re.sub(r"[aeıioöuüây’'\-]", "", w.lower())


def load_imla(path: Path) -> dict[str, str]:
    """Орфографический словарь Меметова (2014, ~16 тыс. слов, кириллица + латиница) из pdftotext -layout:
    строки «слово  латиница». Пара берётся, только если согласные совпадают (защита от сбитых колонок)."""
    out = {}
    if not path.exists():
        return out
    rx = re.compile(r"^\s*([а-яёъь][а-яёъь\-]*)\s{2,}(?:\d+\s+)?([a-zâçğıiñöşü’'\-]+)\s*$")
    for line in io.open(path, encoding="utf-8"):
        m = rx.match(line)
        if m and skeleton_cyr(m.group(1)) == skeleton_lat(m.group(2)):
            out[m.group(1)] = m.group(2)
    return out


FRONT_SUF = ("лер", "лери", "ни", "нинъ", "де", "ден", "ге", "и", "им", "инъ", "имиз", "индже")
BACK_SUF = ("лар", "лары", "ны", "нынъ", "да", "дан", "гъа", "ы", "ым", "ынъ", "ымыз", "ында")


def soft_sign_backness(entries: dict) -> int:
    """Имена на мягкий знак с гласной заднего ряда (суаль, медаль, область): ряд аффиксов — по корпусу
    (data/corpus.tsv): суаллер, медаллер — передний, областта — задний (правила орфографического словаря)."""
    p = ROOT / "data" / "corpus.tsv"
    if not p.exists():
        return 0
    corpus = {}
    for line in io.open(p, encoding="utf-8"):
        w, n = line.rstrip("\n").split("\t")
        corpus[w] = int(n)
    changed = 0
    for e in entries.values():
        lemma = e["lemma"]
        if e["cat"] != "N" or not lemma.endswith("ь") or len(lemma) < 4:
            continue
        stems = (lemma[:-1], lemma)
        front = sum(corpus.get(s + x, 0) for s in stems for x in FRONT_SUF)
        back = sum(corpus.get(s + x, 0) for s in stems for x in BACK_SUF)
        new = False if front >= 3 and front >= 2 * back else True if back >= 3 and back >= 2 * front else None
        if new is not None and new != e["back"]:
            e["back"] = new
            changed += 1
    return changed


def corpus_backness(entries: dict) -> int:
    """Ряд аффиксов у имени — по корпусу, если корпус уверен: заимствования, где латиница словаря обманывает
    (tarih → по латинице передний, а пишут тарихы, тарихта, тарихында: 221 против 14). Только слова от 4 букв,
    форм с аффиксом ≥ 10 и перевес ≥ 4:1 — иначе остаётся ряд из словаря."""
    p = ROOT / "data" / "corpus.tsv"
    if not p.exists():
        return 0
    corpus = {}
    for line in io.open(p, encoding="utf-8"):
        w, n = line.rstrip("\n").split("\t")
        corpus[w] = int(n)
    changed = 0
    for e in entries.values():
        lemma = e["lemma"]
        if e["cat"] != "N" or len(lemma) < 4 or lemma.endswith("ь"):
            continue
        front = sum(corpus.get(lemma + x, 0) for x in FRONT_SUF)
        back = sum(corpus.get(lemma + x, 0) for x in BACK_SUF)
        if front + back < 10:
            continue
        new = False if front >= 4 * back else True if back >= 4 * front else None
        if new is not None and new != e["back"]:
            e["back"] = new
            changed += 1
    return changed


def main(raw: Path, ortho_dir: Path, out: Path):
    # --- орфоэпический словарь: латиница и чередования
    ortho: dict[str, dict] = {}
    for f in sorted(glob.glob(str(ortho_dir / "*.json"))):
        for e in json.load(open(f, encoding="utf-8")):
            hw = e.get("headword")
            if not hw:
                continue
            lemma = clean_lemma(hw["lemma"])
            if not lemma or " " in lemma:
                continue
            alt = None
            for fr in e.get("forms_raw") or []:
                m = re.match(r"^[~-](гъы|ги|бы|би|ды|ди|джы|джи|джу|гъи|къы|ты|ти|сы)$", fr.strip())
                if m:
                    alt = m.group(1)
            o = ortho.setdefault(lemma, {})
            if e.get("latin"):
                o.setdefault("latin", e["latin"])
            if alt:
                o["alt"] = alt

    # --- орфографический словарь: латиница для слов, где её нет, и новые слова
    imla = load_imla(ROOT / "data" / "raw" / "books" / "other" / "memetov_imla_lugaty_2014.txt")
    for lemma, latin in imla.items():
        ortho.setdefault(lemma, {}).setdefault("latin", latin)

    # --- частоты (по лемме)
    freq: dict[str, int] = {}
    for r in copy_rows(raw / "word_frequency.sql"):
        freq[r[0].lower()] = int(r[3])

    # --- толкование для показа: первые переводы в правильном порядке (build/qt_dict.py)
    from build.qt_dict import ordered_translations
    lemma_gloss = {k: "; ".join(v[:3]) for k, v in ordered_translations(raw).items()}

    # --- леммы
    entries: dict[tuple[str, str], dict] = {}

    def add(lemma: str, src: str, lex_id: str | None = None, force_n: bool = False):
        lemma = clean_lemma(lemma)
        if not lemma or not re.fullmatch(r"[а-яёъь\-]+", lemma):
            return
        cat, stem = "N", lemma
        m = re.fullmatch(r"(.+?)(макъ|мек)", lemma)
        if m and len(m.group(1)) >= 1 and not force_n and lemma not in NOUN_MAK:
            cat, stem = "V", m.group(1)
            if lemma in NOUN_MAK_ALSO:          # омоним-существительное: отьмек «хлеб», емек «еда»
                add(lemma, src, lex_id, force_n=True)
        o = ortho.get(lemma, {})
        back = latin_back(o["latin"][:-3] if cat == "V" and o.get("latin", "").endswith(("maq", "mek")) else o.get("latin", "")) \
            if o.get("latin") else None
        if back is None:
            back = back_vowel(stem)
        key = (to_internal(stem), cat)
        e = entries.get(key)
        if e is None:
            e = entries[key] = {"lemma": lemma, "root": key[0], "cat": cat, "freq": 0, "back": back,
                                "alt": o.get("alt"), "gloss": None, "src": []}
        e["freq"] = max(e["freq"], freq.get(lemma, 0))
        if not e["gloss"]:
            e["gloss"] = (NOUN_MAK_GLOSS.get(lemma) if cat == "N" else None) or lemma_gloss.get(lemma)
        if src not in e["src"]:
            e["src"].append(src)

    lex_lemma = {}
    for r in copy_rows(raw / "lexemes.sql"):
        if r[1] != "kt":
            continue
        lex_lemma[r[0]] = r[2]
        add(r[2], "qt", r[0])
    for r in copy_rows(raw / "lexeme_variants.sql"):
        if r[1] in lex_lemma:
            add(r[2], "qt-variant", r[1])
    n_qt = len(entries)
    for lemma in ortho:
        add(lemma, "imla" if lemma in imla and len(ortho[lemma]) == 1 else "orthoepic")
    # имена (архив Усеинова, data/names.tsv): только те, что не совпадают со словом словаря
    known = {e["lemma"] for e in entries.values()}
    n_names = 0
    names_path = ROOT / "data" / "names.tsv"
    if names_path.exists():
        for line in io.open(names_path, encoding="utf-8"):
            if line.startswith("#") or "\t" not in line:
                continue
            name, g = line.rstrip("\n").split("\t")
            low = name.lower()
            if low in known:
                continue
            before = len(entries)
            add(low, "names")
            e = entries.get((to_internal(low), "N"))
            if e is not None and not e["gloss"]:
                e["gloss"] = "мужское имя" if g == "m" else "женское имя"
            n_names += len(entries) > before
            known.add(low)
    # новые леммы из словарей Сейрана оджа (build/extra_lemmas.py)
    n_extra = 0
    extra_path = ROOT / "data" / "extra_lemmas.tsv"
    if extra_path.exists():
        for line in io.open(extra_path, encoding="utf-8"):
            if line.startswith("#") or line.count("\t") < 2:
                continue
            low, g, src = line.rstrip("\n").split("\t")[:3]
            if low in known:
                continue
            before = len(entries)
            add(low, src if src in ("places", "manual", "akmollaev") else "seyran")
            e = entries.get((to_internal(re.sub(r"(макъ|мек)$", "", low)) if re.search(r"(макъ|мек)$", low) else to_internal(low),
                             "V" if re.search(r"(макъ|мек)$", low) else "N"))
            if e is not None and not e["gloss"]:
                e["gloss"] = g
            n_extra += len(entries) > before
            known.add(low)
    # слова толковых словарей Риза Фазыла и Керимова (build/ka_lemmas.py) — свои источники, НЕ словари основы
    ka_path = ROOT / "data" / "ka_lemmas.tsv"
    if ka_path.exists():
        for line in io.open(ka_path, encoding="utf-8"):
            if line.startswith("#") or line.count("\t") < 2:
                continue
            low, g, src = line.rstrip("\n").split("\t")[:3]
            if low in known:
                continue
            before = len(entries)
            add(low, src)
            verb = re.search(r"(макъ|мек)$", low)
            e = entries.get((to_internal(re.sub(r"(макъ|мек)$", "", low)) if verb else to_internal(low), "V" if verb else "N"))
            if e is not None and not e["gloss"]:
                e["gloss"] = g
            n_extra += len(entries) > before
            known.add(low)
    # названия сёл Крыма («Ойконимы Крыма», data/toponyms.tsv): часть дефисных — по первой части тоже
    n_topo = 0
    topo_path = ROOT / "data" / "toponyms.tsv"
    if topo_path.exists():
        gloss_topo: dict[str, list[str]] = {}
        for line in io.open(topo_path, encoding="utf-8"):
            if line.startswith("#") or line.count("\t") < 3:
                continue
            name, full, district, modern = line.rstrip("\n").split("\t")[:4]
            g = "село" + (f" ({district})" if district else "") + (f", ныне {modern}" if modern else "")
            gloss_topo.setdefault(name.lower(), []).append(g)
        for low, gl in gloss_topo.items():
            if low in known or " " in low:
                continue
            before = len(entries)
            add(low, "toponyms")
            e = entries.get((to_internal(low), "N"))
            if e is not None and not e["gloss"]:
                e["gloss"] = "; ".join(dict.fromkeys(gl))[:120]
            n_topo += len(entries) > before
            known.add(low)
    n_soft = soft_sign_backness(entries)
    n_corpus_back = corpus_backness(entries)

    out.parent.mkdir(parents=True, exist_ok=True)
    data = sorted(entries.values(), key=lambda e: (e["root"], e["cat"]))
    json.dump(data, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    v = sum(e["cat"] == "V" for e in data)
    print(f"орфографический словарь: {len(imla)} слов с проверенной латиницей; имён: {n_names}; из словарей Сейрана оджа: {n_extra}; сёл: {n_topo}; ряд по корпусу у слов на ь: {n_soft}, у остальных имён: {n_corpus_back}")
    print(f"корней: {len(data)} (из Qırım Tilim {n_qt}, добавили орфоэпический и орфографический {len(data) - n_qt}); "
          f"глаголов {v}; с латиницей {sum(1 for e in data if e['lemma'] in ortho and 'latin' in ortho[e['lemma']])}; "
          f"с пометкой чередования {sum(1 for e in data if e['alt'])}; с частотой {sum(1 for e in data if e['freq'])}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), ROOT / "data" / "lexicon.json")
