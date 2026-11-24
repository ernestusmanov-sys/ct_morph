"""Оценка синтаксического разбора по eval/syntax_gold.tsv: вид таби джумле / тизме / адий."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from pathlib import Path

from ct_morph.syntax import parse


def check(text: str, exp: str):
    p = parse(text)
    subs = [c.sub_type for c in p.clauses if c.kind == "таби"]
    if exp == "адий":
        return len(p.clauses) == 1, p
    if exp.startswith("тизме:"):
        k = exp[6:]
        return (not subs and len(p.clauses) > 1 and (not k or any(c.coord == k for c in p.clauses))), p
    return any(x.startswith(exp) for x in subs), p


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    name = sys.argv[1] if len(sys.argv) > 1 else "syntax_gold.tsv"
    ok = n = 0
    for line in open(Path(__file__).parent / name, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        text, exp = line.rstrip("\n").split("\t")
        good, p = check(text, exp)
        n += 1
        ok += good
        if not good:
            print("XX", exp, "|", [c.sub_type for c in p.clauses if c.kind == "таби"], "|", p.schema, "|", text)
    print(f"синтаксис ({name}): вид предложения {ok}/{n} ({100 * ok / n:.0f}%)")


def roles_eval():
    """Члены предложения по eval/syntax_roles.tsv: доля слов с верной ролью."""
    ok = n = 0
    for line in open(Path(__file__).parent / "syntax_roles.tsv", encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        text, gold = line.rstrip("\n").split("\t")
        got = {w.text: w.role for w in parse(text).words}
        for pair in gold.split(";"):
            w, r = pair.split("=")
            n += 1
            if got.get(w) == r:
                ok += 1
            else:
                print("XX", w, "ждали", r, "получили", got.get(w), "|", text)
    print(f"синтаксис: члены предложения {ok}/{n} ({100 * ok / n:.0f}%)")


if __name__ == "__main__":
    if sys.argv[1:] == ["roles"]:
        roles_eval()
    else:
        main()
