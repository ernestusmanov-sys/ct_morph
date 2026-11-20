"""Проверка ct_morph/cyrlat.py.
  1) словарь (cyrlat_gold.json) — для сведения: слова словаря берутся из него же, это проверка разбора/шума;
  2) честная: латинский текст crh.wikipedia → lat2cyr → cyr2lat, точность по словам против оригинала
     (без шаблонных статей-заглушек про сёла). В ошибку входят и ошибки latcyr.

  python eval/cyrlat_eval.py путь/cyrlat_gold.json путь/wiki_lat.txt [-v]
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")
from ct_morph.cyrlat import cyr2lat  # noqa: E402
from ct_morph.latcyr import lat2cyr  # noqa: E402

gold = json.load(open(sys.argv[1], encoding="utf-8"))
import re
# шум разметки в эталоне: «(ћ)» — необязательное h, окончания в скобках, двоеточия
norm = lambda s: re.sub(r"\(.*?\)|[:’'´`]", "", s.lower()).strip()
ok = rt = 0
errs = collections.Counter()
bad = []
for cyr, (src, lat) in gold.items():
    hyp = cyr2lat(cyr.strip(":"))
    if norm(hyp) == norm(lat):
        ok += 1
    else:
        bad.append((cyr, lat, hyp))
        # первое расхождение
        a, b = norm(hyp), norm(lat)
        k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
        errs[(a[k:k + 1], b[k:k + 1])] += 1
    if lat2cyr(lat).lower() == cyr.lower():
        rt += 1
print(f"кир→лат совпало: {ok}/{len(gold)} = {100 * ok / len(gold):.2f}%")
print(f"контроль latcyr лат→кир по тем же парам: {rt}/{len(gold)} = {100 * rt / len(gold):.2f}%")
print("частые расхождения (наше → словарь):", errs.most_common(15))
if "-v" in sys.argv:
    for c, l, h in bad[:80]:
        print(f"  {c} | словарь {l} | у нас {h}")


# --- текст Википедии туда-обратно
if len(sys.argv) > 2 and not sys.argv[2].startswith("-"):
    W = re.compile(r"[A-Za-zÂâÇçĞğIıİiÑñÖöŞşÜü]+")
    lines = [l.strip() for l in open(sys.argv[2], encoding="utf-8") if l.strip() and "sayısı" not in l]
    tot = good = 0
    werr = collections.Counter()
    for l in lines:
        back = cyr2lat(lat2cyr(l))
        a, b = W.findall(l), W.findall(back)
        if len(a) != len(b):
            continue
        for x, y in zip(a, b):
            if x[:1].isupper():           # имена собственные — отдельная история, не считаем
                continue
            tot += 1
            if x.lower() == y.lower():
                good += 1
            else:
                werr[(x.lower(), y.lower())] += 1
    print(f"Википедия туда-обратно: слов {tot}, совпало {good} = {100 * good / max(1, tot):.2f}%")
    print("частые ошибки (оригинал → у нас):", werr.most_common(25))
