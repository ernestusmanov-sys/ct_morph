"""Собрать tess/<книга>.txt заново: латинские страницы — из перераспознавания tur+eng (pNNNN.lat.txt),
переведённые в кириллицу (ct_morph.latcyr) и подчищенные по словарю, остальные — прежние rus+tat (pNNNN.txt).

Турецкая модель Tesseract не знает «q» и «ñ»: читает их как «g» и «f/n» (gaysı ← qaysı, Onif ← Onıñ).
Поэтому после перевода в кириллицу незнакомое слово чиним заменами г→къ/гъ, ф/н→нъ, к→къ (до двух мест)
и берём вариант, который знает анализатор и который чаще в корпусе.
Турецкие страницы отсекаются по турецким формам (TR_FORM); остальная остаётся, если анализатор знает ≥ 50% её
слов (азербайджанские и мусор отсеиваются); иначе страница выбрасывается совсем (прежний мусор rus+tat тоже не берём).

python build/ocr/merge_latin.py [--dry]     # --dry: только статистика, файлы не пишутся
"""
import itertools
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ct_morph.analyzer import corpus_freq, default, is_known  # noqa: E402
from ct_morph.latcyr import lat2cyr  # noqa: E402

TESS = Path("D:/Claude/ct_morph/data/raw/books/tess")
CYR_WORD = re.compile(r"[А-Яа-яЁёЪъЬь]+")
SUBS = {"г": ("къ", "гъ"), "ф": ("нъ",), "н": ("нъ",), "к": ("къ",)}
KEEP = 0.50          # доля знакомых слов на странице; остальное отсеет фильтр предложений в build/corpus.py (75%)
# турецкие формы, которых нет в крымскотатарском (için, gibi, değil, -mış, -yor, -acak, -dığı): на турецких
# страницах 4–14% слов, на крымскотатарских 0–1,5% (замер 17.11 по Birlik, Nadir Devlet, Öğretici kitap)
LAT_WORD = re.compile(r"[a-zçğıñöşüâ]+")
TR_FORM = re.compile(r"^(için|gibi|değil|olarak|şimdi|ancak|çünkü|bütün|yok|çok|daha|sonra|kadar)$"
                     r"|(mış|miş|muş|müş)(tı|ti|tu|tü|tır|tir|tur|tür|lar|ler|sa|se)?$|(ıyor|iyor|uyor|üyor)"
                     r"|(acak|ecek)(tır|tir|lar|ler)?$|(dığı|diği|duğu|düğü|tığı|tiği)")
TR_MAX = 0.025


def turkish_share(lat: str) -> float:
    ws = LAT_WORD.findall(lat.lower())
    return sum(bool(TR_FORM.search(w)) for w in ws) / len(ws) if len(ws) >= 30 else 0.0
_AN = default()
_FREQ = corpus_freq()


@lru_cache(maxsize=500_000)
def known(w: str) -> bool:
    a = _AN.analyze(w, 1)
    return bool(a) and is_known(a[0])


@lru_cache(maxsize=500_000)
def repair(w: str) -> str:
    """Слово в нижнем регистре → исправленное по словарю (или как есть)."""
    if len(w) < 3 or known(w):
        return w
    spots = [i for i, c in enumerate(w) if c in SUBS and not (i + 1 < len(w) and w[i + 1] == "ъ")]
    if not spots or len(spots) > 8:
        return w
    best, best_f = w, -1
    for k in (1, 2):
        for pos in itertools.combinations(spots, k):
            for reps in itertools.product(*(SUBS[w[i]] for i in pos)):
                v, shift = w, 0
                for i, r in zip(pos, reps):
                    v = v[:i + shift] + r + v[i + shift + 1:]
                    shift += len(r) - 1
                if known(v) and _FREQ.get(v, 0) > best_f:
                    best, best_f = v, _FREQ.get(v, 0)
        if best_f >= 0:
            break
    return best


def fix_text(t: str) -> tuple[str, float]:
    """Кириллический текст → (исправленный текст, доля знакомых слов)."""
    n = ok = 0

    def sub(m):
        nonlocal n, ok
        w = m.group(0)
        low = w.lower()
        r = repair(low)
        if len(low) >= 3:
            n += 1
            ok += known(r)
        if r == low:
            return w
        return r.capitalize() if w[:1].isupper() and not w.isupper() else (r.upper() if w.isupper() and len(w) > 1 else r)
    out = CYR_WORD.sub(sub, t)
    return out, (ok / n if n else 0.0)


def main(dry: bool):
    stats = Counter()
    for d in sorted(p for p in TESS.iterdir() if p.is_dir() and any(p.glob("*.lat.txt"))):
        parts, kinds = [], Counter()
        for p in sorted(d.glob("p[0-9][0-9][0-9][0-9].txt")):
            lat = p.with_suffix(".lat.txt")
            if lat.exists():
                raw = lat.read_text(encoding="utf-8", errors="replace")
                if turkish_share(raw) > TR_MAX:
                    kinds["турецкий"] += 1
                    continue
                cyr, ratio = fix_text(lat2cyr(raw))
                if ratio >= KEEP:
                    parts.append(cyr)
                    kinds["лат→кт"] += 1
                else:
                    kinds["отсев"] += 1
            else:
                parts.append(p.read_text(encoding="utf-8", errors="replace"))
                kinds["кир"] += 1
        if not dry:
            (TESS / f"{d.name}.txt").write_text("".join(parts), encoding="utf-8")
        stats.update(kinds)
        print(f"{d.name[:60]:60} {dict(kinds)}", flush=True)
    print("итого страниц:", dict(stats))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main("--dry" in sys.argv)
