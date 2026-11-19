"""
Сверка анализатора с примерами из морфологии А. Меметова («Крымскотатарский язык», монография, OCR).
В книге формы даны с границами морфем через дефис (кел-еджек, бар-гъайды-къ). Для каждой формы:
  HYPH     — слово через дефис (эки-учь), анализатор его не знает;
  UNK      — анализатор не нашёл словарный корень;
  ROOT     — корень анализатора не совпадает с основой у автора (первая часть до дефиса);
  BOUND    — граница у автора, которой нет у анализатора (внутри одного нашего сегмента);
  ok       — все границы автора есть у анализатора (наш разбор может быть дробнее).
Русские слова с переносом (образова-ния) и OCR-мусор отсеиваются: слово должно встречаться в корпусе КТ
или разбираться со словарным корнем, и не быть русским словом вне корпуса.

  python eval/memetov_check.py     → eval/local/memetov/check.tsv + сводка
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ct_morph.analyzer import analyze, russian_word  # noqa: E402

D = os.path.join(os.path.dirname(__file__), "local", "memetov")
freq = {}
for line in open(os.path.join(os.path.dirname(__file__), "..", "data", "corpus.tsv"), encoding="utf-8"):
    w, _, n = line.rstrip("\n").partition("\t")
    if n.isdigit():
        freq[w] = int(n)

rows, cnt = [], collections.Counter()
for seg, gloss in json.load(open(os.path.join(D, "examples.json"), encoding="utf-8")):
    parts = seg.split("-")
    w = "".join(parts)
    if len(parts) == 2 and parts[0] == parts[1]:          # тарс-тарс, тыкъ-тыкъ — повтор, не морфемы
        continue
    f = freq.get(w, 0)
    if russian_word(w):                                    # русское слово с переносом (корпус тоже не без русского)
        continue
    if freq.get(seg, 0) > f:                               # пишется через дефис (эки-учь, ана-баба, бем-беяз)
        a = analyze(seg)[0]
        st = "ok" if a.lemma else "HYPH"
        cnt[st] += 1
        rows.append((st, seg, "-".join(s.text for s in a.segments), a.lemma or "", "", gloss or "",
                     str(freq[seg])))
        continue
    a = analyze(w)[0]
    if len(w) <= 4 and a.lemma is None:                    # -ты-м, -ди-нъ: таблица аффиксов, не слово
        continue
    if f == 0 and a.lemma is None:                         # нет в корпусе и не разбирается — скорее мусор OCR
        cnt["skip"] += 1
        continue
    ours = [s.text for s in a.segments]
    ob, pos = set(), 0
    for s in ours[:-1]:
        pos += len(s)
        ob.add(pos)
    ab, pos = set(), 0
    for p in parts[:-1]:
        pos += len(p)
        ab.add(pos)
    if a.lemma is None:
        st = "UNK"
    elif ours[0] != parts[0] and not (ab - ob == set() and parts[0].startswith(ours[0])):
        st = "ROOT"
    elif ab - ob:
        st = "BOUND"
    else:
        st = "ok"
    cnt[st] += 1
    rows.append((st, seg, "-".join(ours), a.lemma or "", " ".join(s.gloss for s in a.segments[1:]),
                 gloss or "", str(f)))

order = {"HYPH": -1, "UNK": 0, "ROOT": 1, "BOUND": 2, "ok": 3}
rows.sort(key=lambda r: (order[r[0]], -int(r[6])))
with open(os.path.join(D, "check.tsv"), "w", encoding="utf-8") as fo:
    fo.write("статус\tМеметов\tанализатор\tлемма\tаффиксы\tперевод у автора\tв корпусе\n")
    for r in rows:
        fo.write("\t".join(r) + "\n")
print(dict(cnt), "всего проверено", len(rows))
