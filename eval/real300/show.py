"""Компактный показ разбора для ручной проверки: python -X utf8 eval/real300/show.py <с> <по>.
S подлежащее, P сказуемое, O дополнение, A определение, D обстоятельство, · служебное, I вводное, V обращение,
? — с сомнением; части: [баш]/[таби:вид]."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ct_morph.syntax import parse  # noqa: E402

R = {"муптеда": "S", "хабер": "P", "тамамлайыджы": "O", "айырыджы": "A", "ал": "D", "ярдымджы": "·",
     "багълайыджы": "·", "кириш сёз": "I", "хитап": "V"}
rows = [l.rstrip("\n").split("\t") for l in open(ROOT / "eval/real300/sentences.tsv", encoding="utf-8")
        if not l.startswith("#")]
a, b = int(sys.argv[1]), int(sys.argv[2])
for n in range(a, b + 1):
    g, src, s = rows[n - 1]
    p = parse(s)
    parts = []
    for c in p.clauses:
        ws = " ".join(f"{w.text}/{R.get(w.role or '', '-')}{'?' if w.unsure else ''}" for w in c.words)
        parts.append(f"[{c.kind}{(':' + c.sub_type) if c.sub_type else ''}] {ws}")
    print(f"{n}. {s}\n   " + "\n   ".join(parts))
