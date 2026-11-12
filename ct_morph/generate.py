"""
Синтез словоформы: лемма + грамматические признаки → написание. Обратная сторона анализатора.

  generate("бармакъ", "FUT COP.1PL")      → бараджакъмыз
  generate("китап", "PL POSS.1SG ABL")    → китапларымдан
  generate("кельмек", "NEG PST 1SG")      → кельмедим

Признаки — глоссы аффиксов из grammar.py (PL, POSS.3, DAT, NEG, PST, 1SG, FUT, COP.1PL, CVB, COND, …) или их id
(poss.3, dat.poss3, ptcp.fut …), через пробел, дефис или «+».

Как работает (сгенерировать и проверить):
 1. По глоссам и морфотактике находятся цепочки аффиксов (DAT после POSS.3 — это -на, а не -гъа).
 2. Для каждой цепочки собираются кандидаты: основа (с чередованием къ→гъ, п→б…, без ь, с выпадением
    гласной — перед гласной), к ней варианты аффиксов по гармонии, звонкости и «после гласной / согласной».
 3. Каждый кандидат разбирается анализатором; годится только тот, чей разбор даёт ту же лемму и ту же
    цепочку аффиксов без пометок о нарушениях. Порядок — по оценке анализатора, затем по частоте в корпусе;
    при ы/у (и/ю) — по тому, как этот аффикс ведёт себя после огублённых гласных в корпусе (data/rounding.json).

  python -m ct_morph.generate бармакъ FUT COP.1PL
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from functools import lru_cache

from .analyzer import ALTERNATIONS, DATA, default, is_known
from .grammar import MORPHS
from .orth import VOWELS, ends_voiceless, ends_vowel, to_surface, vowel_backness

REV_ALT = {v: k for k, v in ALTERNATIONS.items()}      # къ → гъ, к → г, п → б, т → д, ч → дж
ROUNDED = set("оуёю")


@dataclass
class Form:
    form: str
    morphs: str
    score: float
    top: bool            # анализатор сам выбирает этот разбор первым
    freq: int            # сколько раз форма встретилась в корпусе


@lru_cache(maxsize=1)
def _corpus_freq() -> dict[str, int]:
    out = {}
    p = DATA / "corpus.tsv"
    if p.exists():
        for line in open(p, encoding="utf-8"):
            w, _, c = line.rstrip("\n").partition("\t")
            if c.isdigit():
                out[w] = int(c)
    return out


@lru_cache(maxsize=1)
def _rounding() -> dict:
    p = DATA / "rounding.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else {}


@lru_cache(maxsize=1)
def _by_lemma() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for es in default().lex.values():
        for e in es:
            for key in {e.get("lemma"), to_surface(e["root"])}:
                if key:
                    out.setdefault(key, []).append(e)
    return out


def _parse_feats(feats: str | list[str]) -> list[str]:
    if isinstance(feats, str):
        feats = [f for f in re.split(r"[\s+\-]+", feats.strip()) if f]   # в глоссах дефиса нет: 1SG, POSS.3
    return [f.strip() for f in feats if f.strip()]


def _chains(start: str, feats: list[str]) -> list[list]:
    """Цепочки аффиксов (Morph), совместимые с морфотактикой, по списку глосс/id."""
    chains = [([], start)]
    for f in feats:
        nxt = []
        for chain, state in chains:
            for m in MORPHS:
                if state in m.frm and (m.gloss == f.upper() or m.id == f.lower()):
                    nxt.append((chain + [m], m.to))
        chains = nxt
    return [c for c, _ in chains]


def _round_pref(morph_id: str, prev_vowel: str, vowel_pair: tuple[str, str]) -> str:
    """Какую узкую гласную взять после prev_vowel: по статистике корпуса, иначе — неогублённую."""
    st = _rounding().get(morph_id, {})
    cls = "R" if prev_vowel in ROUNDED else "U"
    c = st.get(cls, {})
    a, b = vowel_pair                      # (неогублённая, огублённая)
    return b if c.get("round", 0) > c.get("plain", 0) else a


def _stems(entry: dict, first_affix_vowel: bool) -> list[tuple[str, float]]:
    root = entry["root"]
    out = [(root, 0.0)]
    if root.endswith("ь"):
        out = [(root[:-1], 0.0)] if first_affix_vowel else [(root, 0.0), (root[:-1], -0.5)]
    if first_affix_vowel:
        # чередование къ/к/п перед гласной: в многосложных основах обязательно (аякъ → аягъы, китап → китабы),
        # в односложных — как в словаре / корпусе (окъ → огъу, но топ → топу); т, ч — только по пометке словаря
        n_syll = sum(ch in VOWELS for ch in root)
        for orig, written in REV_ALT.items():
            if not root.endswith(orig):
                continue
            marked = bool(entry.get("alt")) and entry["alt"].startswith(written)
            if orig in ("къ", "к", "п") and (n_syll >= 2 or marked):
                out = [(root[: -len(orig)] + written, 0.0)]
            elif orig in ("къ", "к", "п") or marked:
                out.append((root[: -len(orig)] + written, 0.0))
        m = re.match(r"^(.*[^аыоуэеиёюя])([ыиую])([^аыоуэеиёюяь])ь?$", root)
        if m and len(root) >= 4:
            out.append((m.group(1) + m.group(3), 0.0))
    return out


def _affix_variants(m) -> list:
    return [a for a in default().by_state[m.frm[0]] if a.morph.id == m.id] if m.frm else []


def _last_vowel(s: str) -> str:
    for ch in reversed(s):
        if ch in VOWELS:
            return ch
    return ""


@lru_cache(maxsize=None)
def _template_rank(morph_id: str, text: str) -> int:
    """Номер шаблона аффикса, давшего вариант text: первый шаблон в grammar.py — основной (-дыр раньше -гъыз)."""
    from .grammar import _expand
    m = next(x for x in MORPHS if x.id == morph_id)
    for i, t in enumerate(m.templates):
        if any(v[0] == text for v in _expand(t)):
            return i
    return 0


def _narrow_ok(t: str, want: str) -> bool:
    """Огублённость: первая узкая гласная аффикса — want, остальные неогублённые (къол-умыз, бала-лар-ымыз)."""
    narrow = [ch for ch in t if ch in "ыуию"]
    return not narrow or (narrow[0] == want and all(ch in "ыи" for ch in narrow[1:]))


def _candidates(entry: dict, chain: list) -> dict[str, float]:
    """Кандидаты-написания → поправка к оценке (меньше — менее обычный вариант аффикса)."""
    allos = [_affix_variants(m) for m in chain]
    if not chain:
        return {to_surface(entry["root"]): 0.0}
    first_vowel_start = any(a.text[0] in VOWELS for a in allos[0])
    out: dict[str, float] = {}
    for stem, _ in _stems(entry, first_vowel_start):
        partial = [(stem, 0.0, True)]          # (написание, поправка, конец — основа)
        for m, variants in zip(chain, allos):
            nxt = []
            for left, pen, at_stem in partial:
                lv = _last_vowel(left)
                prev_back = entry["back"] if at_stem and entry["back"] is not None else \
                    (vowel_backness(lv) if lv else entry["back"])
                for a in variants:
                    t = a.text
                    l2 = left
                    # къ/к на конце аффикса перед гласной следующего → гъ/г (бараджагъым, кетеджегим)
                    if not at_stem and t[0] in VOWELS:
                        if l2.endswith("къ"):
                            l2 = l2[:-2] + "гъ"
                        elif l2.endswith("к"):
                            l2 = l2[:-1] + "г"
                    if a.after == "V" and not ends_vowel(l2):
                        continue
                    if a.after == "C" and ends_vowel(l2):
                        continue
                    if a.back is not None and prev_back is not None and a.back != prev_back:
                        continue
                    if a.voiceless is not None and a.voiceless != ends_voiceless(l2):
                        continue
                    if any(ch in "ыуию" for ch in t):
                        back = a.back if a.back is not None else prev_back
                        want = _round_pref(m.id, lv, ("ы", "у") if back else ("и", "ю"))
                        if not _narrow_ok(t, want):
                            continue
                    p = pen - 0.05 * _template_rank(m.id, t) - (0.3 if "ь" in t else 0.0)
                    if at_stem and entry["root"].endswith("ь") and t[0] not in VOWELS:
                        # ь между одинаковыми согласными не пишется (фииль → фииллер, суаль → суаллер),
                        # перед другими — остаётся (кельди)
                        same = t[0] == entry["root"][-2]
                        if same == left.endswith("ь"):
                            p -= 1.0
                    nxt.append((l2 + t, p, False))
            partial = nxt
        for s, p, _ in partial:
            s = to_surface(s)
            out[s] = max(out.get(s, -9.0), p)
    return out


def generate(lemma: str, feats: str | list[str], top: int = 3) -> list[Form]:
    feats = _parse_feats(feats)
    entries = _by_lemma().get(lemma.lower().strip(), [])
    an, freq = default(), _corpus_freq()
    found: dict[str, Form] = {}
    for e in entries:
        start = "V0" if e["cat"] == "V" else "N0"
        for chain in _chains(start, feats):
            ids = [m.id for m in chain]
            for cand, adj in _candidates(e, chain).items():
                res = an.analyze(cand, 10)
                for rank, a in enumerate(res):
                    if a.lemma == e.get("lemma") and a.cat == e["cat"] and [i for _, i in a.path] == ids \
                            and is_known(a):
                        f = Form(cand, a.morphs, a.score + adj, rank == 0, freq.get(cand, 0))
                        if cand not in found or found[cand].score < f.score:
                            found[cand] = f
                        break
    return sorted(found.values(), key=lambda f: (-f.score - (1.0 if f.freq else 0.0), -f.freq))[:top]


def feats_help() -> str:
    seen = {}
    for m in MORPHS:
        seen.setdefault(m.gloss, []).append(f"{m.id} ({m.ru})")
    return "\n".join(f"{g}: {', '.join(v)}" for g, v in seen.items())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__ + "\nПризнаки:\n" + feats_help())
        sys.exit()
    for f in generate(sys.argv[1], sys.argv[2:], top=5):
        print(f"{f.form:25} {f.morphs:35} {f.score:7.2f} {'первый разбор' if f.top else ''} "
              f"{'в корпусе ' + str(f.freq) if f.freq else ''}")
