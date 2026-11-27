"""Прогон разборщика (морфология + синтаксис) по 300 предложениям eval/real300/sentences.tsv (27.11).

Эталона на все 300 нет — считаются автоматические признаки ошибок, а выборка проверяется вручную (verdicts.tsv):
  незнакомые   — слово не узнано (нет корня в словаре / нарушение правил, analyzer.is_known = False);
  без_хабера   — часть предложения без сказуемого;
  без_роли     — полнозначное слово без роли;
  сомнение     — роль поставлена с пометкой «не уверен»;
  без_муптеды  — у баш джумле с личным глаголом 3 л. нет подлежащего (бывает и законно — неопределённо-личное).
Выход: eval/real300/parsed.tsv (по словам) и печать сводки по группам.
  python -X utf8 eval/real300/run.py
"""
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ct_morph.analyzer import is_known  # noqa: E402
from ct_morph.syntax import parse  # noqa: E402

CONTENT = ("NOUN", "PRON", "ADJ", "ADV", "VERB", "NUM")


def main():
    rows = [l.rstrip("\n").split("\t") for l in open(ROOT / "eval/real300/sentences.tsv", encoding="utf-8")
            if not l.startswith("#")]
    stat = collections.defaultdict(collections.Counter)
    out = []
    for n, (grp, src, sent) in enumerate(rows, 1):
        p = parse(sent)
        st = stat[grp]
        st["предложений"] += 1
        flags = []
        for w in p.words:
            st["слов"] += 1
            if w.a is not None and w.pos in CONTENT and not is_known(w.a) and not w.text[:1].isupper():
                st["незнакомые"] += 1
                flags.append(f"незнакомое:{w.text}")
            if w.role is None and w.pos in CONTENT:
                st["без_роли"] += 1
                flags.append(f"без_роли:{w.text}")
            if w.unsure:
                st["сомнение"] += 1
        for c in p.clauses:
            st["частей"] += 1
            if not c.predicate:
                st["без_хабера"] += 1
                flags.append(f"без_хабера:[{c.text[:40]}]")
            elif c.kind == "баш" and c.subject is None and not any(w.role == "муптеда" for w in c.words):
                pv = next((w for w in c.words if w.i == c.predicate[-1]), None)
                if pv is not None and pv.pos == "VERB" and (pv.person or "3") in ("3", "3PL"):
                    st["без_муптеды"] += 1
        if flags:
            st["предложений_с_признаками"] += 1
        for w in p.words:
            seg = "+".join(s.text for s in w.a.segments) if w.a else ""
            out.append((n, grp, w.text, w.a.lemma if w.a and w.a.lemma else "", seg, w.pos, w.role or "",
                        w.detail, "?" if w.unsure else ""))
        out.append((n, grp, "##", p.structure, "", "", "", "; ".join(flags), ""))
    with open(ROOT / "eval/real300/parsed.tsv", "w", encoding="utf-8") as f:
        f.write("№\tгруппа\tслово\tлемма\tсостав\tчасть речи\tроль\tуточнение\tсомнение\n")
        for r in out:
            f.write("\t".join(str(x) for x in r) + "\n")
    keys = ["предложений", "слов", "незнакомые", "частей", "без_хабера", "без_роли", "сомнение", "без_муптеды",
            "предложений_с_признаками"]
    print("группа\t" + "\t".join(keys))
    for g, st in stat.items():
        print(g + "\t" + "\t".join(str(st[k]) for k in keys))
    tot = sum(stat.values(), collections.Counter())
    print("всего\t" + "\t".join(str(tot[k]) for k in keys))
    print(f"узнано слов: {1 - tot['незнакомые'] / max(1, tot['слов']):.1%}; "
          f"предложений без признаков ошибок: {1 - tot['предложений_с_признаками'] / max(1, tot['предложений']):.1%}")


if __name__ == "__main__":
    main()
