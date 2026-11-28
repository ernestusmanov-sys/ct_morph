"""Корпус crh_open 5M (прислал коллега, 24.11; латиница) → кириллица для моделей пакета коллегам.

Решение владельца 28.11: «версию для друга обучи на корпусе 5 млн слов… этим корпусом он поделился» — модели
пакета учатся на материалах Сейрана оджа + crh_open целиком (все источники, включая Википедию; в основной корпус
Википедия идёт из нашего дампа, поэтому там её из crh_open не берём).

Те же фильтры, что для латиницы в основном корпусе (build/latin_text.judge): не турецкий, КТ-алфавит с q/ñ,
анализатор знает ≥ 60 %; куски-дубли — один раз. Дальше build/corpus.py ещё раз чистит (clean.py) и отбирает
предложения с порогом 75 % (шумный источник).

  python build/crhopen_share.py <crh_open_5M.jsonl> <выход.txt>
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import latin_text as L  # noqa: E402


def main(src: Path, out: Path):
    seen, kept, stat = set(), [], Counter()
    for line in open(src, encoding="utf-8"):
        text = json.loads(line).get("text") or ""
        for ch in L.chunks(text):
            cy, why = L.judge(ch)
            if cy is None:
                stat[why] += 1
                continue
            h = hashlib.md5(re.sub(r"\W+", "", cy.lower()).encode()).hexdigest()
            if h in seen:
                stat["дубль"] += 1
                continue
            seen.add(h)
            kept.append(cy)
            stat["ok"] += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(kept) + "\n", encoding="utf-8")
    print("crh_open → кириллица:", dict(stat), "слов:", sum(len(k.split()) for k in kept), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
