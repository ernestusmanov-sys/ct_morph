"""300 предложений для проверки разборщика (поручение владельца 27.11): 100 худлит (проза), 100 пресса, 100 эталонов
из книг и статей (примеры, которые цитируют учебники и научные статьи — kt_core/grammar/article_examples.tsv).

Отбор: 6–25 слов, начинается с заглавной, кончается . ! ?, нет латиницы/цифр-мусора, ct_morph узнаёт ≥ 85 % слов
(иначе это проверка распознавания, а не разбора). Не больше 3 предложений из одного файла. Зерно фиксировано.
Выход: eval/real300/sentences.tsv — группа<TAB>источник<TAB>предложение.
"""
import glob
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ct_morph.analyzer import default, is_known  # noqa: E402

TXT = Path("D:/Claude/ct_mt/sources/text")
FICTION = [f for f in glob.glob(str(TXT / "ka_*.txt"))
           if re.search(r"ikyae|ikaeler|povest|roman|levkha|masal|efsane|rivaet|esgiler|saylama|ocherk|suretler", f)
           and not re.search(r"shiir|poema|ballad|gazel|yir", f)]
LAT = Path("D:/Claude/ct_morph/data/raw/books/latin")   # латиница прессы, переведённая в кириллицу (build/latin_text.py)
PRESS = [str(LAT / n) for n in ("crhopen_krymr.txt", "qirimweb_avdet_org.txt", "qirimweb_crimea_suspilne_media.txt",
                                "qirimweb_qt_uatv_ua.txt", "qirimweb_suspilne_media.txt", "qirimweb_qirimca_news.txt")]
WORD = re.compile(r"[а-яёъьА-ЯЁЪЬ]+(?:-[а-яёъьА-ЯЁЪЬ]+)*")
AN = default()
_ok = {}


def known(w):
    w = w.lower()
    if w not in _ok:
        a = AN.analyze(w, 1)
        _ok[w] = bool(a) and is_known(a[0])
    return _ok[w]


def good(s):
    ws = WORD.findall(s)
    if not 6 <= len(ws) <= 25 or not re.match(r"^[«—–-]?\s*[А-ЯЁ]", s) or not re.search(r"[.!?…»]$", s):
        return False
    if re.search(r"[A-Za-z]|\d|[|<>@#_=^()\[\]]|\.\.\.\.|[À-ÿ]|[іїєґ]", s):
        return False
    # склейка двух предложений (точка внутри, дальше строчная), перенос внутри слова (те-сирлерден), ремарки
    if re.search(r"[.!?…]\s+[а-яё]|[а-яё]\.[а-яё]|[а-яё]{1,3}-[а-яё]{3,}.*|[­]", s):
        return False
    if len(re.findall(r"[.!?…]", s[:-1])) > 1:
        return False
    return sum(map(known, ws)) >= 0.92 * len(ws)


def sents(path):
    t = open(path, encoding="utf-8", errors="replace").read()
    t = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", t)
    t = re.sub(r"\s*\n\s*", " ", t)
    return [s.strip() for s in re.split(r"(?<=[.!?…])\s+(?=[«—А-ЯЁ])", t)]


def pick(files, n, rnd, per_file=3):
    out, files = [], list(files)
    rnd.shuffle(files)
    while len(out) < n and files:
        for f in list(files):
            ss = [s for s in sents(f) if good(s)]
            rnd.shuffle(ss)
            taken = [s for s in ss[:per_file] if s not in {x for _, x in out}]
            out += [(Path(f).stem, s) for s in taken]
            files.remove(f)
            if len(out) >= n:
                break
    return out[:n]


def main():
    rnd = random.Random(2711)
    fic = pick(FICTION, 100, rnd, 6)
    # пресса: большие файлы — берём случайные куски по 300 КБ, чтобы не читать 50 МБ целиком
    press = []
    for f in PRESS:
        data = open(f, encoding="utf-8", errors="replace").read()
        for _ in range(6):
            st = rnd.randrange(0, max(1, len(data) - 300_000))
            chunk = re.sub(r"\s*\n\s*", " ", data[st:st + 300_000])
            ss = [s.strip() for s in re.split(r"(?<=[.!?…])\s+(?=[«—А-ЯЁ])", chunk)[1:-1] if good(s.strip())]
            rnd.shuffle(ss)
            press += [(Path(f).stem, s) for s in ss[:4] if s not in {x for _, x in press}]
    rnd.shuffle(press)
    press = press[:100]
    # эталоны (27.11, вторая редакция): примеры практикума Акъмоллаева (1989) — учебные предложения, подобранные
    # филологом. Первая редакция брала примеры из статей (article_examples.tsv) — там обрывки по кавычкам, цитаты на
    # турецком и других тюркских языках, заголовки; для эталона негодно. Тематика не отсеивается (решение владельца 28.11: лингвистика, не политика).
    import json as _json
    IDEO = re.compile(r"револю|большевик|ленин|ильич|совет|партия|колхоз|совхоз|коммунис|коммунизм|комсомол|пролетар|"
                      r"октябрь|сталин|социализм|фашист|фронт|ватанперверлик дженк", re.I)
    ex = []
    for line in open("D:/Claude/kt_core/sources/akmollaev/exercises.jsonl", encoding="utf-8"):
        e = _json.loads(line)
        for x in e.get("examples", []):
            txt = re.sub(r"([а-яёъь])- ([а-яёъь])", r"\1\2", x.get("text", ""))   # переносы скана: ер- леринен
            # заглавная Ъ/Ь внутри слова — ошибка распознавания (адамларнынЪ), «Ве» посреди предложения (27.11)
            txt = re.sub(r"(?<=[а-яё])([ЪЬ])", lambda m: m.group(1).lower(), txt)
            txt = re.sub(r"(?<=[а-яё,] )Ве(?= [а-яё])", "ве", txt)
            for s in re.split(r"(?<=[.!?…])\s+(?=[«—А-ЯЁ])", txt):
                s = s.strip()
                # учебные пометки перед примером: «Меселя: …», «Мисаллер: …» (27.11)
                s = re.sub(r"^(Меселя|Мисаллер|Мисаллар|Мисаль|Ольчештиринъ|Нумюне|Орьнек)\s*:\s*", "", s)
                if ":" in s or re.search(r"\s[а-яё]{1,2}[.!?]$", s):
                    continue                   # перечень/задание внутри или обрыв в конце («тилегим къ.»)
                META = re.search(r"сёз|джумле|аффикс|мисаль|иляве|хабер|муптеда|азалар|бирикме|багълайыджы|замир|"
                                 r"сыфат|исим|фиил|таблица|\bалы\b|иш-арекет", s, re.I) or re.search(r"[А-ЯЁЪ]{4,}", s) or                     re.search(r"(ынъыз|инъиз|унъуз|юнъюз|ынъ|инъ|унъ|юнъ)[.:!]?$", s)   # задания, пояснения, заголовки
                strict = all(known(w) or (w[:1].isupper() and w[1:].islower()) for w in WORD.findall(s)) and                     not re.search(r"[а-яё][А-ЯЁ]|[А-ЯЁ]{2,}[а-яё]", s)   # эталон: все слова узнаны, без мусора распознавания
                if good(s) and strict and not META:
                    ex.append((f"akmollaev_{e.get('page', '')}", s))
    rnd.shuffle(ex)
    seen_src, gold = {}, []
    for src, s in ex:                      # не больше 4 примеров из одной статьи
        if seen_src.get(src, 0) < 4:
            gold.append((src, s))
            seen_src[src] = seen_src.get(src, 0) + 1
        if len(gold) == 100:
            break
    p = ROOT / "eval" / "real300" / "sentences.tsv"
    with open(p, "w", encoding="utf-8") as f:
        f.write("# группа\tисточник\tпредложение — eval/real300/select.py (27.11)\n")
        for g, rows in (("худлит", fic), ("пресса", press), ("эталон", gold)):
            for src, s in rows:
                f.write(f"{g}\t{src}\t{s}\n")
    print(len(fic), len(press), len(gold), "→", p)


if __name__ == "__main__":
    main()
