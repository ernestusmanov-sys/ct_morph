"""Аудит чистоты корпуса (data/sentences.txt): случайная выборка строк → виды проблем с долями и примерами.

Признаки строки:
  дубль          — та же строка (без знаков и регистра) уже встречалась (по всему файлу);
  кодировка      — испорченная кодировка (äàø…, Ð°Ð±…, �);
  латиница       — больше 30 % латинских букв (непереведённая латиница, чужой язык);
  русский        — больше 30 % слов узнаёт pymorphy3 и не узнаёт ct_morph;
  украинский     — буквы і/ї/є/ґ;
  родственный    — признаки казахского/карачаево-балкарского/ногайского/татарского в кириллице (қ ғ ү ұ ө һ ә ң,
                   частые служебные: болады, жэне/жане, бла, эди-бла…), турецкий (-йор, бир шей…);
  шум            — меньше 60 % слов узнаёт ct_morph (OCR, обрывки);
  обрывок        — меньше 4 слов или конец на одиночную букву/перенос;
  чисто          — ничего из перечисленного.
Выход: печать сводки; eval/local/corpus_audit_<n>.tsv — строки выборки с метками (для просмотра).
  python -X utf8 tools/corpus_audit.py [размер выборки=30000]
"""
import collections
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ct_morph.analyzer import default, is_known  # noqa: E402

WORD = re.compile(r"[а-яёъьА-ЯЁЪЬ]+(?:-[а-яёъьА-ЯЁЪЬ]+)*")
MOJ = re.compile(r"[À-ÿ]{3,}|Ð[°-¿]|Ñ[€-]|�")
UKR = re.compile(r"[іїєґІЇЄҐ]")
KIN_LET = re.compile(r"[қғүұөһәңҚҒҮҰӨҺӘҢ]")
KIN_W = re.compile(r"\b(болады|болды|жэне|жане|бла|блан|болуп|менен|учун)\b", re.I)   # «бир шей», «деген» — это КТ


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
    lines = open(ROOT / "data" / "sentences.txt", encoding="utf-8").read().splitlines()
    seen, dup = set(), set()
    for i, l in enumerate(lines):
        k = re.sub(r"\W+", " ", l.lower()).strip()
        if k in seen:
            dup.add(i)
        seen.add(k)
    random.seed(2711)
    idx = random.sample(range(len(lines)), min(n, len(lines)))
    an = default()
    import pymorphy3
    ru = pymorphy3.MorphAnalyzer()
    ok_c, ru_c = {}, {}

    def kt(w):
        if w not in ok_c:
            a = an.analyze(w, 1)
            ok_c[w] = bool(a) and is_known(a[0])
        return ok_c[w]

    def rus(w):
        if w not in ru_c:
            ru_c[w] = ru.word_is_known(w) and ru.parse(w)[0].score > 0.3
        return ru_c[w]

    stat = collections.Counter()
    ex = collections.defaultdict(list)
    out = []
    for i in idx:
        l = lines[i]
        ws = [w.lower() for w in WORD.findall(l)]
        lat = len(re.findall(r"[A-Za-zÇçĞğİıÑñÖöŞşÜüÂâ]", l))
        cyr = len(re.findall(r"[а-яёА-ЯЁ]", l))
        tags = []
        if i in dup:
            tags.append("дубль")
        if MOJ.search(l):
            tags.append("кодировка")
        if lat > 0.3 * max(1, lat + cyr):
            tags.append("латиница")
        if UKR.search(l):
            tags.append("украинский")
        if KIN_LET.search(l) or KIN_W.search(l):
            tags.append("родственный")
        if ws:
            known = sum(kt(w) for w in ws)
            if sum(1 for w in ws if rus(w) and not kt(w)) > 0.3 * len(ws):
                tags.append("русский")
            elif known < 0.6 * len(ws):
                tags.append("шум")
        if len(ws) < 4 or re.search(r"(\s\S|-)$", l.strip()):
            tags.append("обрывок")
        if not tags:
            tags = ["чисто"]
        for t in tags:
            stat[t] += 1
            if len(ex[t]) < 12:
                ex[t].append(l[:140])
        out.append((i, ",".join(tags), l))
    N = len(idx)
    print(f"выборка {N} из {len(lines)}; дублей по всему файлу {len(dup)} ({len(dup) / len(lines):.1%})")
    for t, c in stat.most_common():
        print(f"{t:12} {c:6}  {c / N:6.1%}")
    for t in ex:
        if t == "чисто":
            continue
        print(f"\n== {t}")
        for s in ex[t][:8]:
            print("  ", s)
    p = ROOT / "eval" / "local" / f"corpus_audit_{N}.tsv"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for i, t, l in out:
            f.write(f"{i}\t{t}\t{l}\n")
    print("\nвыборка с метками:", p)


if __name__ == "__main__":
    main()
