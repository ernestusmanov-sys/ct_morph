"""Оценка на сложных предложениях из книг и статей (eval/syntax_real.tsv): строение и роли. python eval/syntax_real.py [-v]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ct_morph.syntax import parse  # noqa: E402


def check(text, struct, roles):
    p = parse(text)
    subs = [c.sub_type for c in p.clauses if c.kind == "таби"]
    bad = []
    for item in struct.split(";"):
        if item == "речь":
            if not any(getattr(c, "speech", False) for c in p.clauses):
                bad.append("нет прямой речи")
        elif item == "адий":
            if len([c for c in p.clauses if not getattr(c, "speech", False)]) != 1:
                bad.append(f"не простое ({len(p.clauses)} части)")
        elif item.startswith("таби:"):
            for v in item[5:].split(","):
                if not any(s.startswith(v) for s in subs):
                    bad.append(f"нет таби {v} (есть: {subs})")
        elif item.startswith("нет:"):
            v = item[4:]
            if v == "тизме" and any(c.coord for c in p.clauses):
                bad.append("лишнее тизме")
            elif any(s.startswith(v) for s in subs):
                bad.append(f"лишнее таби {v}")
    got = {}
    for w in p.words:
        got.setdefault(w.text, w.role)
    n_ok = n = 0
    for pair in roles.split(";"):
        wd, r = pair.split("=")
        n += 1
        if got.get(wd) == r:
            n_ok += 1
        else:
            bad.append(f"{wd}: {got.get(wd)} ≠ {r}")
    return not [b for b in bad if ":" not in b or b.startswith("нет") or b.startswith("лишн") or b.startswith("не ")], n_ok, n, bad, p


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    verbose = "-v" in sys.argv
    s_ok = r_ok = r_n = k = 0
    for line in open(Path(__file__).parent / "syntax_real.tsv", encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        text, struct, roles = line.rstrip("\n").split("\t")
        ok, a, b, bad, p = check(text, struct, roles)
        k += 1
        s_ok += ok
        r_ok += a
        r_n += b
        if verbose and bad:
            print(f"{k:>2} {'OK ' if ok else 'XX '} {text[:70]}\n     " + " | ".join(bad))
    print(f"сложные из книг и статей: строение {s_ok}/{k}, роли {r_ok}/{r_n}")


if __name__ == "__main__":
    main()
