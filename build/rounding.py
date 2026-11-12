"""
Огублённость узкой гласной в аффиксах по корпусу → data/rounding.json (для синтеза форм, ct_morph/generate.py).

После огублённых о/у/ё/ю одни аффиксы берут у/ю (къол-у, сёз-ю, юз-ю — принадлежность), другие нет
(ол-ды, тур-ды — прошедшее). Правило своё у каждого аффикса, поэтому считаем: для каждого id аффикса и класса
предыдущей гласной (R — огублённая, U — нет) — сколько раз в корпусе стоит огублённая (у/ю: round) и неогублённая (ы/и: plain). Слова — лучшие разборы
анализатора без пометок о нарушениях, с весом по частоте слова.

  python build/rounding.py [мин. частота слова, по умолчанию 3]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph.analyzer import DATA, default, is_known  # noqa: E402
from ct_morph.orth import VOWELS, to_internal  # noqa: E402

ROUNDED = set("оуёю")
NARROW = set("ыуию")


def main(min_freq: int = 3):
    an = default()
    stats: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: {"R": defaultdict(int), "U": defaultdict(int)})
    n = 0
    for line in open(DATA / "corpus.tsv", encoding="utf-8"):
        w, _, c = line.rstrip("\n").partition("\t")
        if not c.isdigit() or int(c) < min_freq:
            continue
        res = an.analyze(w, 1)
        if not res or not is_known(res[0]) or len(res[0].segments) < 2:
            continue
        a, n = res[0], n + 1
        left = to_internal(a.segments[0].text)
        for seg, (_, mid) in zip(a.segments[1:], a.path):
            t = seg.text
            pv = next((ch for ch in reversed(left) if ch in VOWELS), "")
            v = next((ch for ch in t if ch in VOWELS), "")      # по написанию: «ю» в аффиксе — огублённая и
            if v in NARROW and pv:
                stats[mid]["R" if pv in ROUNDED else "U"]["round" if v in "ую" else "plain"] += int(c)
            left += to_internal(t)
    out = {k: {cls: dict(d) for cls, d in v.items()} for k, v in sorted(stats.items())}
    json.dump(out, open(DATA / "rounding.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(n, "слов;", len(out), "аффиксов →", DATA / "rounding.json")
    for k in ("poss.3", "pst", "gen", "acc", "cvb.ip", "poss.1sg"):
        print(k, out.get(k))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
