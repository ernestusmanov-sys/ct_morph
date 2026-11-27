"""
Морфологический анализатор: слово → разборы (корень + аффиксы), лучший первым.

Как ищется разбор:
 1. Каждое начало слова сверяется со словарём корней (data/lexicon.json) — с учётом чередований на стыке
    (аягъы ← аякъ, китабы ← китап, келип ← кель, агъзы ← агъыз).
 2. Остаток разбирается по морфотактике (grammar.py): из позиции берутся только допустимые аффиксы.
 3. Каждый разбор получает оценку: log P(корень) + Σ log P(аффикс | позиция) + log P(конец | позиция) + штрафы
    за нарушение гармонии гласных, звонкости и непомеченное чередование. Вероятности — из обучения на
    текстах (build/train.py → data/model.json); без модели — априорные веса грамматики.
 4. Если ни один корень не нашёлся — разбор с неизвестным корнем (большой штраф), чтобы показать хотя бы
    аффиксы.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .grammar import MORPHS, STATES, Allomorph, allomorphs
from .irregular import IRREGULAR
from .irregular import META as IRREGULAR_META
from .orth import VOWELS, back_vowel, ends_voiceless, ends_vowel, to_internal, to_surface, vowel_backness

# В репозитории данные лежат рядом с пакетом (data/); в собранном пакете (build/package.py) — внутри (ct_morph/data/).
DATA = Path(__file__).resolve().parent / "data"
if not (DATA / "lexicon.json").exists():
    DATA = Path(__file__).resolve().parents[1] / "data"

# Чередования на конце основы перед гласной: что пишется в слове → каким было в словаре.
ALTERNATIONS = {"гъ": "къ", "г": "к", "б": "п", "д": "т", "дж": "ч"}

ALPHA = 2.0
UNKNOWN_AFFIX_BONUS = 2.5   # за каждую букву, объяснённую аффиксами, когда корня нет в словаре
UNKNOWN_VERB = -2.0         # незнакомый корень — скорее имя (собственное, заимствование), чем глагол
UNKNOWN_LY_POSS = -1.5      # незнакомый корень на -л + POSS.3 (ливиял-ы) против X + -лы (ливия-лы)
# Имена собственные без словаря: русские окончания фамилий и отчеств (Аббасова, Хасабов, Гиреевна, Сеитович).
# Только когда корня нет в словаре; после имени — обычные крымскотатарские аффиксы (Аббасовагъа, Хасабовнынъ).
# -ин/-ын не берутся: так кончаются и обычные слова с мусором распознавания (джыйынтыгъын-ы, бильдирин-инъ);
# русские фамилии на -ин (Печкин) узнаёт pymorphy (russian_word)
NAME_RE = re.compile(r"^[а-яё]{2,}(?:ов|ев|ёв|ова|ева|ёва|ский|ская|цкий|цкая|"
                     r"овна|евна|ична|ович|евич|ич)$")
NAME_GLOSS = "имя собственное (фамилия, отчество)"
LOAN_GLOSS = "заимствование из русского"
# вторые элементы сложных слов (оценка 15.11: акъикъатсевер; в корпусе сотни форм на -хане, -наме, -заде, -кяр)
COMPOUND_ELEMENTS = {"север": "любящий", "перевер": "покровительствующий, любящий", "перест": "поклоняющийся",
                     "шынас": "знаток, -вед", "хане": "дом, помещение", "наме": "книга, грамота, послание",
                     "заде": "сын, потомок (в фамилиях)", "кяр": "делающий, деятель"}
COMPOUND_PREFIXES = ("фото", "авто", "радио", "теле", "кино", "электро", "аэро", "гидро", "микро", "мото",
                     "бутюн", "чокъ", "умум")   # бутюндюнья 212, чокъмиллетли 63, умумтасиль 259 (слитно; в словаре
                     # бутюнджиан «всемирный», бутюнукраина) — только для незнакомых слов
NUMERALS = {"бир", "эки", "учь", "дёрт", "беш", "алты", "еди", "секиз", "докъуз", "он", "йигирми", "отуз", "къыркъ",
            "элли", "алтмыш", "етмиш", "сексен", "докъсан", "юз", "бинъ"}
_VOWEL_RE = re.compile(r"[аеёиоуыэюяöüӧӱ]")
NAME_SCORE = -12.0         # выше разборов с выдуманным корнем (≈ −14 и ниже), ниже любого словарного

PENALTY = {
    "harmony": -3.0,        # ряд гласных аффикса не совпал с основой
    "voicing": -4.0,        # д/т, гъ/къ не по звонкости
    "alt": -1.2,            # чередование, не помеченное в словаре
    "alt_marked": -0.1,
    "syncope": -2.5,        # выпадение гласной (агъыз → агъзы)
    "syncope_known": -0.1,  # слово, у которого выпадение — норма (data/syncope.json: бурун → бурну)
    "syncope_never": -4.0,  # слово, у которого гласная не выпадает (ягъмур → ягъмуру)
    "no_syncope": -1.0,     # полная основа перед гласной у слова с обязательным выпадением (буруну)
    "unknown_root": -14.0,  # корня нет в словаре
    "short_root": -2.0,     # корень из одной буквы
    "inflected_lemma": -2.0,  # статья словаря, которая сама — форма глагола из словаря (кельген, деп, олур)
    "numeral_poss": -2.0,   # числительное + принадлежность 1/2 лица (юз-юнъ «твоя сотня» против юзь-юнъ «твоё лицо»)
    "lexical_derivative": -2.0,  # корень + словообразование, когда производное есть в словаре (бостан-лыкъ ← бостанлыкъ)
    "aor_poss1sg": -10.0,    # обычное время + «мой» (барыр-ым «моё хождение») против 1 л. ед. (барырым «пойду»)
    "name_poss12": -5.0,    # имя из списка имён + «мой/твой» (къайтар-ым) — почти всегда это глагол (къайт-арым)
}



@dataclass
class Segment:
    text: str
    kind: str           # root | affix
    gloss: str
    ru: str
    id: str = ""


@dataclass
class Analysis:
    word: str
    lemma: str | None
    root: str
    cat: str
    segments: list[Segment]
    score: float
    root_gloss: str | None = None
    notes: list[str] = field(default_factory=list)
    path: list[tuple[str, str]] = field(default_factory=list)   # (состояние, id аффикса) — для обучения
    root_key: str = ""

    @property
    def gloss(self) -> str:
        return "-".join([self.root] + [s.gloss for s in self.segments[1:]])

    @property
    def morphs(self) -> str:
        return "+".join(s.text for s in self.segments)

    def as_dict(self) -> dict:
        return {"word": self.word, "lemma": self.lemma, "root": self.root, "cat": self.cat, "morphs": self.morphs,
                "gloss": self.gloss, "score": round(self.score, 2), "root_gloss": self.root_gloss,
                "segments": [s.__dict__ for s in self.segments], "notes": self.notes}


class Analyzer:
    def __init__(self, lexicon_path: Path = DATA / "lexicon.json", model_path: Path | None = DATA / "model.json",
                 model: dict | None = None):
        self.lex: dict[str, list[dict]] = {}
        for e in json.load(open(lexicon_path, encoding="utf-8")):
            g = e.get("gloss") or ""
            # «эй (возглас…); Он; дом» (эв), «ав» — междометие первым смыслом при других значениях: в выдаче оно
            # заслоняет основное значение (эвлеримизден → «эй»). Междометие — в конец списка (26.11).
            if ";" in g and re.match(r"\s*(эй|ой|ах|ох|ау|возглас|межд)\b", g, re.I):
                parts = [x.strip() for x in g.split(";")]
                e["gloss"] = "; ".join(parts[1:] + parts[:1])
            self.lex.setdefault(e["root"], []).append(e)
        self.max_root = max(len(k) for k in self.lex)
        self.by_state = allomorphs()
        self._index = {s: _first_char_index(a) for s, a in self.by_state.items()}
        if model is not None:
            self.model = model
        else:
            self.model = json.load(open(model_path, encoding="utf-8")) if model_path and model_path.exists() else None
        sp = DATA / "syncope.json"
        self.syncope: dict[str, bool] = json.load(open(sp, encoding="utf-8")) if sp.exists() else {}
        self._set_probs()
        self._mark_inflected()

    def _mark_inflected(self):
        """
        Статья-имя, которая сама раскладывается на другой корень словаря + только словоизменительные аффиксы
        (онынъ = о-нынъ, олсун = ол-сун, кельген = кель-ген, тилим = тиль-им), помечается: при разборе лучше дойти
        до корня, а статья останется запасным вариантом. Производные (сувлу = сув-лу, бирлик) не помечаются —
        это отдельные слова со своим значением.
        """
        for root, es in self.lex.items():
            for e in es:
                if e["cat"] == "N" and self._decomposable(root, e):
                    e["inflected"] = True
                # слово есть только в орфографическом словаре (без перевода): разбор на корень с переводом лучше
                # и для производных (достлукъ = дост-лукъ, къайтартмакъ = къайтар-т-макъ)
                elif e.get("src") == ["imla"] and self._decomposable(root, e, allow_der=True):
                    e["inflected"] = True
                # отрицательный глагол-статья (олмамакъ = ол-ма-макъ, бильмемек), если есть утвердительный
                elif e["cat"] == "V" and root[-2:] in ("ма", "ме") and \
                        any(x["cat"] == "V" for x in self.lex.get(root[:-2], [])):
                    e["inflected"] = True
                # глагол невозможности-статья (оламамакъ = ол-ама-макъ, барамамакъ), 27.11
                elif e["cat"] == "V" and root[-3:] in ("ама", "еме") and \
                        any(x["cat"] == "V" for x in self.lex.get(root[:-3], [])):
                    e["inflected"] = True

    def _reduplication(self, word: str, top: int) -> list[Analysis]:
        """
        Повторы, которых нет в словаре (учебник 6 кл., Меметов: тамамен текрарланув, къысмен текрарланув;
        монография, «Образоподражательные слова»):
          * усилительная форма прилагательного: первый слог + п/м/с/р — тап-таза, сап-сары, мас-мавы, къып-къырмызы;
          * полный повтор незнакомой основы — звукоподражание или образоподражание: ломбыр-ломбыр, гумбур-гумбур;
          * парное с другими гласными при тех же согласных: шанъгъыр-шунъгъур, тарс-турс.
        24.11.
        """
        first, last = word.rsplit("-", 1)
        if not first or not last or "-" in first:
            return []
        out = self._intensive(word, top)
        if out:
            return out
        vow = _VOWEL_RE
        skel = lambda x: vow.sub("", x)          # noqa: E731
        full = first == last
        pair = not full and len(first) >= 3 and skel(first) == skel(last) and len(skel(first)) >= 2
        if (full and len(first) >= 2 and not implausible(first)) or pair:
            kind = "повтор (звукоподражание или образоподражание)" if full else "парное звукоподражание"
            out.append(Analysis(word=word, lemma=word, root=word, cat="N",
                                segments=[Segment(word, "root", "IDEO", kind, "root")],
                                score=PENALTY["unknown_root"] / 2, root_gloss=kind,
                                notes=[f"{kind}: {word}"], root_key=word + "|N"))
        return out

    def _intensive(self, word: str, top: int) -> list[Analysis]:
        """Усилительная форма: первый слог + п/м/с/р перед прилагательным (сап-сары, юм-юмшакъ, чып-чыплакъ)."""
        first, last = word.rsplit("-", 1)
        out = []
        m = _VOWEL_RE.search(last)
        if m and len(first) <= m.end() + 1 and first[-1:] in "пмср" and first[:-1] == last[:m.end()]:
            for a in self._analyze(last, top):
                if is_known(a):
                    segs = [Segment(first + "-", "affix", "INTENS", "усиление (совсем, очень)", "intens")]
                    root = a.segments[0]
                    segs.append(Segment(root.text, *list(root.__dict__.values())[1:]))
                    segs += a.segments[1:]
                    out.append(Analysis(word=word, lemma=a.lemma, root=a.root, cat=a.cat, segments=segs,
                                        score=a.score - 0.5, root_gloss=a.root_gloss,
                                        notes=a.notes + [f"усилительная форма: {first}-{last}"], path=a.path,
                                        root_key=a.root_key))
        return out

    def _decomposable(self, word: str, own: dict, allow_der: bool = False) -> bool:
        for i in range(len(word) - 1, 0, -1):
            prefix, rest = word[:i], word[i:]
            for _, entry, pen, _ in self._roots(prefix, rest):
                if entry is own or pen < -1.5 or (allow_der and entry.get("src") == ["imla"]):
                    continue
                # слово со своим переводом, которое встречается чаще «корня», — отдельное слово, а не форма:
                # къапы «дверь» (321) ≠ къап «футляр» (114) + POSS.3
                if own.get("gloss") and entry["freq"] < own["freq"]:
                    continue
                start = "V0" if entry["cat"] == "V" else "N0"
                for path, _, notes in self._parse(rest, start, prefix, entry["back"], 0):
                    if not notes and path and all((allow_der or not a.morph.id.startswith("der."))
                                                  and a.morph.id != "q" for _, a, _ in path):
                        return True
        return False

    # ------------------------------------------------------------------ вероятности
    def _set_probs(self):
        """log P(аффикс | позиция) и log P(конец | позиция); log P(корень)."""
        m = self.model or {}
        self.lp_morph: dict[tuple[str, str], float] = {}
        self.lp_end: dict[str, float] = {}
        trans = m.get("trans", {})
        for s in STATES:
            out = {mm.id: mm.w for mm in MORPHS if s in mm.frm}
            end_w = 1.5 if s not in ("VNEG", "VPROG") else 0.05
            if s in trans:
                # обученные счётчики + априорный вес как сглаживание (ALPHA «виртуальных» употреблений)
                out = {k: trans[s].get(k, 0.0) + ALPHA * w for k, w in out.items()}
                end_w = trans[s].get("$end", 0.0) + ALPHA * end_w
            z = sum(out.values()) + end_w
            for k, w in out.items():
                self.lp_morph[(s, k)] = math.log(w / z)
            self.lp_end[s] = math.log(end_w / z)
        roots = m.get("roots", {})
        total = sum(e["freq"] for es in self.lex.values() for e in es) + sum(roots.values()) + len(self.lex)
        self._lp_root_cache = {}
        self._roots_learned = roots
        self._root_total = total

    def lp_root(self, e: dict) -> float:
        key = e["root"] + "|" + e["cat"]
        c = e["freq"] + self._roots_learned.get(key, 0.0) + 1.0
        return math.log(c / self._root_total)

    # ------------------------------------------------------------------ разбор
    def _names_only(self, lemma: str | None) -> bool:
        """Лемма есть в лексиконе только как имя/топоним (не словарное слово)."""
        if not lemma:
            return False
        es = [e for e in self.lex.get(to_internal(lemma), ()) if e.get("lemma") == lemma]
        return bool(es) and all(set(e.get("src") or ()) <= {"names", "toponyms", "places"} for e in es)

    def analyze(self, word: str, top: int = 5) -> list[Analysis]:
        return list(self._analyze(word.lower().strip(), top))

    @lru_cache(maxsize=200_000)
    def _analyze(self, word: str, top: int) -> tuple[Analysis, ...]:
        w = to_internal(word)
        results: list[Analysis] = []
        detached = None
        if word in DETACHED:
            # аффикс, оторванный от слова пробелом (при наборе или распознавании): «осман нынъ поезды»
            tag, ru = DETACHED[word]
            detached = Analysis(word=word, lemma=None, root=word, cat="N",
                                segments=[Segment(word, "affix", tag, ru, "detached")], score=0.0,
                                root_gloss=f"отделённый аффикс ({ru})",
                                notes=[f"{DETACHED_NOTE}: -{word} ({ru})"], root_key="")
            if w not in self.lex and word not in self.lex:
                return (detached,)
        if word in IRREGULAR:
            lemma, parts = IRREGULAR[word]
            meta = IRREGULAR_META.get(lemma, {"cat": "N", "pos": "PRON", "gloss": "местоимение",
                                              "note": "нерегулярная форма местоимения (основа с -н-: о → оны)"})
            prefix_id = "aux." if meta["pos"] == "AUX" else ""
            segs = [Segment(parts[0][0], "root", meta["pos"], meta["gloss"], "root")] + \
                [Segment(t, "affix", g, ru, prefix_id + g.lower() if prefix_id else "irr") for t, g, ru in parts[1:]]
            results.append(Analysis(word=word, lemma=lemma, root=lemma, cat=meta["cat"], segments=segs, score=0.0,
                                    root_gloss=meta["gloss"], notes=[meta["note"]],
                                    root_key=to_internal(lemma) + "|" + meta["cat"]))
        for i in range(min(len(w), self.max_root + 2), 0, -1):
            prefix, rest = w[:i], w[i:]
            for root_text, entry, pen, note in self._roots(prefix, rest):
                start = "V0" if entry["cat"] == "V" else "N0"
                base = self.lp_root(entry) + pen + (PENALTY["short_root"] if len(root_text) < 2 else 0)                     + (PENALTY["inflected_lemma"] if entry.get("inflected") else 0)                     + (PENALTY["inflected_lemma"] * 2 if entry.get("inflected") and entry["cat"] == "V"
                       and root_text.endswith(("ама", "еме")) else 0)   # оламамакъ: ол-ама-й (оламай 1683), 27.11
                for path, score, notes in self._parse(rest, start, prefix, entry["back"], 0):
                    results.append(self._make(word, entry, prefix, path, base + score, [note] if note else [], notes))
        if not results:
            results.extend(self.name_analyses(word, pattern=True))
        if not any(a.lemma for a in results):
            # Корня нет в словаре (имя, редкое слово): перебор всех делений; аффиксы, объясняющие больше букв,
            # поощряются (иначе выигрывал бы самый короткий хвост: «мустафагъ-а» вместо «мустафа-гъа»).
            for i in range(len(w) - 1, 1, -1):
                prefix, rest = w[:i], w[i:]
                for start in ("N0", "V0"):
                    fake = {"lemma": None, "root": prefix, "cat": "V" if start == "V0" else "N",
                            "back": back_vowel(prefix), "freq": 0, "gloss": None}
                    for path, score, notes in self._parse(rest, start, prefix, fake["back"], 0):
                        bonus = UNKNOWN_AFFIX_BONUS * len(rest) + (UNKNOWN_VERB if start == "V0" else 0.0)
                        # незнакомое слово на -лы/-ли: скорее X + -лы (ливия-лы, силях-лы), чем корень на -л + POSS.3
                        if prefix.endswith("л") and len(rest) == 1 and rest in "ыиую" and len(prefix) > 3:
                            bonus += UNKNOWN_LY_POSS
                        results.append(self._make(word, fake, prefix, path, PENALTY["unknown_root"] + score + bonus,
                                                  ["корень не найден в словаре"], notes))
        if "-" in word.strip("-") and word.count("-") == 1 and not any(is_known(a) and a.lemma == word
                                                                    for a in results):
            inten = self._intensive(word, top)
            if inten:
                results = [a for a in results if a.lemma is not None and a.lemma == word] + inten
        if "-" in word.strip("-") and not any(is_known(a) for a in results):
            # Слово через дефис (бири-бирине, озь-озюни, янъы-янъы, чобан-заденинъ, кечер-кечмез): аффиксы — у
            # последней части, первая должна быть знакомым словом. Разбор последней части с приставленной первой.
            first, last = word.rsplit("-", 1)
            known_first = bool(first) and all(any(is_known(a) for a in self._analyze(p, 1)) for p in first.split("-"))
            if echo_pair(first, last) and known_first:
                # Парное слово с рифмованным повтором (союм-сопум, чой-чопур): вторая часть смысла не несёт,
                # разбор — по первой части, корень — всё слово.
                results = [a for a in results if a.lemma is not None]
                for a in self._analyze(first, top):
                    if not is_known(a):
                        continue
                    segs = [Segment(a.segments[0].text, *list(a.segments[0].__dict__.values())[1:])] + a.segments[1:]
                    segs.append(Segment("-" + last, "affix", "ECHO", "парное слово (повтор)", "echo"))
                    results.append(Analysis(word=word, lemma=a.lemma, root=a.root, cat=a.cat, segments=segs,
                                            score=a.score + PENALTY["unknown_root"] / 4, root_gloss=a.root_gloss,
                                            notes=a.notes + [f"парное слово: {first}-{last}"], path=a.path,
                                            root_key=a.root_key))
            # Первая часть может быть не в словаре (ага-къардашлыкъ, тембельнинъ-тембели): тогда разбор по второй
            # части с бóльшим штрафом — если первая часть правдоподобна (не мусор, от 3 букв).
            elif first and last and any(is_known(a) for a in self._analyze(last, top)) and (known_first or (
                    len(first) >= 3 and not implausible(first) and "-" not in first)):
                results = [a for a in results if a.lemma is not None]   # «корень не найден» хуже разбора по частям
                pen = PENALTY["unknown_root"] / (4 if known_first else 2)
                note = f"через дефис: {first}-" if known_first else f"через дефис (первая часть не в словаре): {first}-"
                for a in self._analyze(last, top):
                    if not is_known(a):
                        continue
                    segs = [Segment(first + "-" + a.segments[0].text, *list(a.segments[0].__dict__.values())[1:])] \
                        + a.segments[1:]
                    results.append(Analysis(word=word, lemma=a.lemma, root=first + "-" + a.root, cat=a.cat,
                                            segments=segs, score=a.score + pen,
                                            root_gloss=a.root_gloss, notes=a.notes + [note],
                                            path=a.path, root_key=a.root_key))
        if "-" in word.strip("-") and not any(is_known(a) for a in results):
            extra = self._reduplication(word, top)
            if extra:
                results = [a for a in results if a.lemma is not None] + extra
        if not any(a.lemma for a in results):
            results = self._unknown(word, results)
        self._prefer_lexical_derivatives(results)
        for a in results:
            # числительное с принадлежностью 1/2 лица («моя сотня») почти не бывает: юзюнъни — «твоё лицо» (юзь)
            if a.lemma in NUMERALS and a.cat == "N" and any(
                    s.id in ("poss.1sg", "poss.2sg", "poss.1pl", "poss.2pl") or (s.id == "poss.3" and a.lemma == "юз")
                    for s in a.segments[1:]):
                a.score += PENALTY["numeral_poss"]
        for a in results:
            # о, бу, шу: дательный, местный, исходный — только через «н» (онъа, онда, бундан; учебник 7 кл., урок 8;
            # практикум 1984): «ода» — комната, а не «о + -да», «буда» — не «бу + -да». 24.11.
            if a.lemma in ("о", "бу", "шу") and len(a.segments) > 1 and a.segments[1].id in ("dat", "loc", "abl"):
                a.score += PENALTY["unknown_root"]
            ids_ = [s.id for s in a.segments[1:]]
            # «имя + дательный + эди» (бар-гъа-йды) почти не бывает; при глаголе это -гъайды (желат. прошедшее)
            if any(x == "dat" and y in ("cop.pst", "pred.pst") for x, y in zip(ids_, ids_[1:])):
                a.score -= 6.0
            # «-ар/-ыр + -чюн» в корпусе не встречается; «-лар + -чюн» — да (къырымлыларчюн, статья 2012): балала-р-чюн
            # (глагол «балаламакъ») не должен перебивать бала-лар-чюн. 26.11
            # невозможность + побудительная форма не сочетаются: япамайым — «не могу сделать» (-ама-й-ым), не «давай
            # не смогу» (Арнаутова, Эмирамзаева 2023: аспект невозможности -ама/-еме). 27.11
            if any(x == "impos" and y.startswith("hort") for x, y in zip(ids_, ids_[1:])):
                a.score -= 4.0
            # причастие + -сыз «без» не бывает: кельгенсиз, туткъансыз — «вы пришли/сделали» (краткое 2 л. мн.,
            # в корпусе кельгенсиз 8 : кельгенсинъиз 7), 27.11
            if any(x.startswith("ptcp") and y == "der.syz" for x, y in zip(ids_, ids_[1:])) or                     (ids_[:1] == ["der.syz"] and a.segments[0].text.endswith(("гъан", "ген", "къан", "кен"))):
                a.score -= 10.0
            if any(x == "aor" and y == "postp.chun" for x, y in zip(ids_, ids_[1:])):
                a.score -= 4.0
            if any(s.id in ("distr", "der.ord") for s in a.segments[1:]) and a.lemma not in NUMERALS:
                a.score += PENALTY["unknown_root"]
                a.notes.append("разделительный аффикс только у числительных")
        for a in results:
            ids = [s.id for s in a.segments[1:]]
            if len(ids) >= 2 and ids[-2] == "aor" and ids[-1] == "poss.1sg":
                a.score += PENALTY["aor_poss1sg"]
            if any(i in ("poss.1sg", "poss.2sg", "poss.1pl", "poss.2pl") for i in ids) and self._names_only(a.lemma):
                a.score += PENALTY["name_poss12"]
        # тот же корень и та же цепочка у статьи с другим рядом (уймек / уймакъ — корень «уй»): разбор с нарушением
        # гармонии уступает разбору без него — словарная частота у них общая и не различает ряд. 27.11
        clean = {(a.root, a.cat, a.morphs) for a in results if not any(n.startswith("гармония") for n in a.notes)}
        # слово целиком есть в словаре (имя Али, Сабри — 1980 и 405 в корпусе) — разбор с нарушением гармонии
        # (ал+и, сабыр+и) ему уступает. 27.11
        whole = any(len(a.segments) == 1 and not a.notes and a.lemma for a in results)
        for a in results:
            if any(n.startswith("гармония") for n in a.notes) and (
                    (a.root, a.cat, a.morphs) in clean or whole):
                a.score -= 6.0
        results.sort(key=lambda a: -a.score)
        seen, uniq = set(), []
        for a in results:
            key = (a.lemma, a.cat, a.morphs, a.gloss)
            if key not in seen:
                seen.add(key)
                uniq.append(a)
        if detached is not None:     # совпадает с редким словарным словом (къа «ну-ка» (диал.)) — оно вторым
            uniq = [detached] + uniq
        nv = _norm_variants().get(word)
        if nv and uniq:              # диалектная/разговорная форма по статьям (data/norm_variants.tsv, 26.11)
            uniq[0].notes.append(f"{nv[1]}: норма — {nv[0]} ({nv[2]})")
        return tuple(uniq[:top])

    def _roots(self, prefix: str, rest: str):
        """Статьи словаря, которым может соответствовать начало слова: (текст корня, статья, штраф, заметка)."""
        nxt_vowel = bool(rest) and rest[0] in VOWELS
        if len(prefix) == 1 and prefix not in VOWELS:
            return  # «п», «ш» в словаре — названия букв, корнями слов не бывают
        for e in self.lex.get(prefix, ()):
            if nxt_vowel and self.syncope.get(prefix) is True and e["cat"] == "N":
                yield prefix, e, PENALTY["no_syncope"], f"без выпадения гласной (норма: {to_surface(prefix[:-2] + prefix[-1])}-)"
            else:
                yield prefix, e, 0.0, None
        if not nxt_vowel:
            # ь между одинаковыми согласными не пишется: суаль + лер → суаллер, медаль + лер → медаллер
            if rest and prefix and rest[0] == prefix[-1]:
                for e in self.lex.get(prefix + "ь", ()):
                    yield prefix, e, 0.0, None
            return
        # чередование на конце: аягъ- ← аякъ
        for written, orig in ALTERNATIONS.items():
            if prefix.endswith(written):
                cand = prefix[: -len(written)] + orig
                for e in self.lex.get(cand, ()):
                    marked = bool(e.get("alt")) and e["alt"].startswith(written)
                    yield prefix, e, PENALTY["alt_marked" if marked else "alt"], f"чередование {orig}→{written}"
        # ь на конце основы пропадает перед гласной: кел-ип ← кель
        for e in self.lex.get(prefix + "ь", ()):
            yield prefix, e, 0.0, None
        # выпадение узкой гласной: агъз-ы ← агъыз, огъл-у ← огъул
        if len(prefix) >= 3 and prefix[-1] not in VOWELS:
            # «йу» — внутренняя запись ю после составной буквы: гонъюль = гонъйуль → гонъл-ю (гонълю, гонълюм)
            for v in ("ы", "и", "у", "ю", "йу"):
                cand = prefix[:-1] + v + prefix[-1]
                # и с мягким знаком на конце основы: шекиль → шекл-и, фииль → фиил-и
                for c in (cand, cand + "ь"):
                    for e in self.lex.get(c, ()):
                        if len(cand) >= 4:
                            known = self.syncope.get(c)
                            pen = PENALTY["syncope_known" if known else "syncope_never" if known is False
                                          else "syncope"]
                            note = f"выпадение гласной ({to_surface(c)})" + \
                                (": у этого слова гласная не выпадает" if known is False else "")
                            yield prefix, e, pen, note

    def _parse(self, rest: str, state: str, left: str, root_back: bool, depth: int):
        """Все разборы остатка из позиции state: (путь [(state, allomorph)], оценка, заметки)."""
        if not rest:
            yield [], self.lp_end[state], []
            return
        if depth > 10:
            return
        for a in self._index[state].get(rest[0], ()):
            t = a.text
            matched = rest.startswith(t)
            # внутри цепочки къ/к на конце аффикса перед гласной → гъ/г (бармагъа, бараджагъым)
            if not matched and t.endswith(("къ", "к")) and len(rest) > len(t):
                t2 = t[:-2] + "гъ" if t.endswith("къ") else t[:-1] + "г"
                if rest.startswith(t2) and len(rest) > len(t2) and rest[len(t2)] in VOWELS:
                    t, matched = t2, True
            if not matched:
                continue
            if a.after == "V" and not ends_vowel(left):
                continue
            if a.after == "C" and ends_vowel(left):
                continue
            pen, notes = 0.0, []
            if a.back is not None:
                # сразу после корня — ряд из словаря (латиница орфоэпического и орфографического словарей,
                # мягкий знак: суаль → суаллер), дальше — по гласной предыдущего аффикса
                prev_back = root_back if depth == 0 and root_back is not None else _last_back(left, root_back)
                # ю/ё после й мягкого корня = й + ӱ/ӧ (кой → кою, коюм), а внутренняя запись даёт «йу»/«йо»
                # (твёрдые): это не нарушение гармонии. Учебник 6 кл. (Меметов): «-й сесинен биткен исимлерге
                # мулькиет ялгъамалары къошулгъанда, созукъ сеслер йотлашкъан чешитлерине чевирилир». 24.11.
                yot_front = prev_back is False and a.back and left.endswith("й") and t[:1] in "уо"
                # русские на -ь (январь, апрель): ряд аффикса колеблется — январьнинъ 331 / январьнынъ 5,
                # январьда 28 / январьде 14 (корпус 27.11) — оба ряда без штрафа
                soft = depth == 0 and (left.endswith("ь") or left.endswith("ью") or left in HARMONY_BOTH)   # интервьюсы 93
                if prev_back is not None and a.back != prev_back and not yot_front and not soft and not (a.morph.id.startswith("abil") and t == "ал"):
                    # -ал- без гармонии: эталмай 79, этэлме- 0 (корпус 27.11; статья ПА 2023 о модальности)
                    pen += PENALTY["harmony"]
                    notes.append(f"гармония: -{to_surface(t)}")
            if a.voiceless is not None and a.voiceless != ends_voiceless(left):
                pen += PENALTY["voicing"]
                notes.append(f"звонкость: -{to_surface(t)}")
            lp = self.lp_morph[(state, a.morph.id)] + pen
            for path, score, more in self._parse(rest[len(t):], a.morph.to, left + t, root_back, depth + 1):
                yield [(state, a, t)] + path, lp + score, notes + more

    def _prefer_lexical_derivatives(self, results: list[Analysis]):
        """Слово, которое есть в словаре отдельной статьёй с переводом (къырымджа «по-крымскотатарски», базыда
        «иногда», адла- «именовать»), лучше разбора через корень + аффиксы (къырым-джа): у статьи своё значение.
        Статьи-формы (онынъ = о-нынъ, помечены inflected) и статьи без перевода не в счёт."""
        lexical = {}
        for b in results:
            if b.lemma and b.root_gloss and not any(e.get("inflected") for e in self.lex.get(b.root_key.split("|")[0], ())
                                                    if e["cat"] == b.cat):
                lexical[(b.segments[0].text, tuple(s.gloss for s in b.segments[1:]))] = b
        for a in results:
            stem, i = a.segments[0].text, 1
            # только словообразование и залоги (яша-т → яшат-, чыкъ-ыл → чыкъыл-); словоизменение (къыз-гъан) — нет
            while i < len(a.segments) and (a.segments[i].id.startswith("der.") or
                                           a.segments[i].id in ("refl", "recip", "caus", "pass")):
                stem += a.segments[i].text
                i += 1
                if (stem, tuple(s.gloss for s in a.segments[i:])) in lexical:
                    a.score += PENALTY["lexical_derivative"]
                    break

    def _unknown(self, word: str, results: list[Analysis]) -> list[Analysis]:
        """Корня нет в словаре: честная пометка вместо выдуманного корня, если слово — русское или мусор
        распознавания. Русское имя (Печкин, Москва) — имя собственное. Разборы с выдуманным корнем остаются
        запасными (ниже)."""
        top = max((a.score for a in results), default=PENALTY["unknown_root"]) + 1.0
        adj = self.loan_adj_analyses(word)
        if adj:
            adj[0].score = top
            return adj + results
        kind = russian_word(word)
        if kind == "name":
            names = self.name_analyses(word)
            full = [a for a in names if len(a.segments) == 1]
            if full:
                full[0].score = top
                full[0].root_gloss = "имя собственное (русское)"
                return [full[0]] + results
        comp = self.compound_analyses(word)
        if comp:
            comp[0].score = top
            return comp + results
        # сложное слово с интернациональной приставкой: фото-тюфек, фото-ав-нен, радио-комитет
        for pre in COMPOUND_PREFIXES:
            if word.startswith(pre) and len(word) > len(pre) + 2:
                parts = [a for a in self._analyze(word[len(pre):], 3) if is_known(a)]
                if parts:
                    a = parts[0]
                    segs = [Segment(pre + a.segments[0].text, *list(a.segments[0].__dict__.values())[1:])] + a.segments[1:]
                    return [Analysis(word=word, lemma=pre + a.lemma, root=pre + a.root, cat=a.cat, segments=segs,
                                     score=top, root_gloss=f"{pre}- + {a.root_gloss or a.lemma}",
                                     notes=a.notes + [f"сложное слово: {pre}-"], path=a.path, root_key=a.root_key)] + results
        loans = self.loan_analyses(word)
        if loans:
            loans[0].score = top
            return loans + results
        note = UNK_RUSSIAN if kind == "word" else UNK_NOISE if implausible(word) or not results else None
        if note is None and (fix := self.ocr_suggest(word) or self.split_suggest(word)):
            note = f"{UNK_NOISE} (вероятно: {fix})"
        if note is None:
            return results
        unk = Analysis(word=word, lemma=None, root=word, cat="N", segments=[Segment(word, "root", "UNK", note, "root")],
                       score=top, root_gloss=note, notes=[note])
        return [unk] + results

    def compound_analyses(self, word: str) -> list[Analysis]:
        """Сложное слово: известное слово + второй элемент персидского типа + аффиксы: акъикъат-север,
        тюрк-шынас-лыкъ, такъдим-наме-ни, чобан-заде-нинъ, давет-кяр. Лемма — первая часть + элемент."""
        w = to_internal(word.lower())
        out = []
        if "-" in word:
            return out   # через дефис — правило для дефиса (ки-тапхане, алимлер-тюркшынас)
        for el, el_gloss in COMPOUND_ELEMENTS.items():
            e = to_internal(el)
            i = w.find(e, 3)
            if i < 3:
                continue
            first = w[:i]
            if len(to_surface(first)) < 4:
                continue   # бую-кяр-дым ← слитое «буюк ярдым»
            fa = [a for a in self._analyze(to_surface(first), 3) if is_known(a) and len(a.segments) == 1]
            if not fa:
                continue
            stem, rest = w[:i + len(e)], w[i + len(e):]
            lemma = to_surface(stem)
            entry = {"lemma": lemma, "root": stem, "cat": "N", "back": back_vowel(e), "freq": 0,
                     "gloss": f"{fa[0].lemma} ({(fa[0].root_gloss or '').split(';')[0]}) + -{el}: {el_gloss}"}
            for path, score, notes in ([([], 0.0, [])] if not rest else self._parse(rest, "N0", stem, entry["back"], 0)):
                if any(n.startswith(BAD_NOTE) for n in notes):
                    continue
                out.append(self._make(word.lower(), entry, stem, path, NAME_SCORE + score, [f"сложное слово: -{el}"], notes))
        out.sort(key=lambda a: -a.score)
        return out

    def split_suggest(self, word: str, min_freq: int = 20) -> str | None:
        """Два слова, склеенные при распознавании: джемааттназарында → «джемаат назарында». Обе части — частые
        слова корпуса (от 3 букв) с разбором; из нескольких делений — с самыми частыми частями."""
        freq = corpus_freq()
        w = word.lower()
        if len(w) < 7 or "-" in w:
            return None
        best, best_f = None, 0
        for i in range(4, len(w) - 3):   # обе части от 4 букв: иначе режутся обрывки (учты-гъы, рап-ларыны)
            a, b = w[:i], w[i:]
            f = min(freq.get(a, 0), freq.get(b, 0))
            if f >= min_freq and f > best_f:
                ka, kb = self.analyze(a, 1), self.analyze(b, 1)
                if ka and kb and is_known(ka[0]) and is_known(kb[0]):
                    best, best_f = f"{a} {b}", f
        return best

    def ocr_suggest(self, word: str, min_freq: int = 20) -> str | None:
        """Слово без корня, которое одной правкой (замена, пропуск, лишняя буква) становится частым словом корпуса
        с разбором, — скорее всего ошибка распознавания: къардышым → къардашым, стереетип → стереотип."""
        freq = corpus_freq()
        w = word.lower()
        if len(w) < 5 or freq.get(w, 0) > 2:
            return None
        letters = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
        cands = {w[:i] + c + w[i + 1:] for i in range(len(w)) for c in letters} | \
            {w[:i] + w[i + 1:] for i in range(len(w))} | {w[:i] + c + w[i:] for i in range(len(w) + 1) for c in letters}
        best = max((c for c in cands if c != w and freq.get(c, 0) >= min_freq), key=lambda c: freq[c], default=None)
        if best is None:
            return None
        a = self.analyze(best, 1)
        return best if a and is_known(a[0]) else None

    def loan_adj_analyses(self, word: str) -> list[Analysis]:
        """Заимствованное прилагательное на -ик (-ик ← -ический): синонимик сыра, классик эдебият, публицистик
        эсерлер, фразеологик бирлик (статьи: синонимик 53, публицистик 30, классик 29). Основа + «ический» должна
        быть русским словом; дальше — крымскотатарские аффиксы. 27.11"""
        m = _ru_morph()
        w = to_internal(word.lower())
        if m is None or "-" in word:
            return []
        out = []
        for i in range(len(w), 4, -1):
            prefix, rest = w[:i], w[i:]
            stem = to_surface(prefix)
            if not stem.endswith("ик") or not re.fullmatch(r"[а-яё]+", stem):
                continue
            ru = next((x for x in (stem[:-2] + "ический", stem[:-2] + "ичный", stem + "ический")
                       if m.word_is_known(x)), None)
            if ru is None:
                continue
            entry = {"lemma": stem, "root": prefix, "cat": "N", "back": back_vowel(prefix), "freq": 0, "gloss": ru}
            for path, score, notes in ([([], 0.0, [])] if not rest else self._parse(rest, "N0", prefix, entry["back"], 0)):
                if any(n.startswith(BAD_NOTE) for n in notes):
                    continue
                out.append(self._make(word.lower(), entry, prefix, path, NAME_SCORE + score,
                                      ["заимствованное прилагательное на -ик"], notes))
            if out:
                break
        out.sort(key=lambda a: -a.score)
        return out

    def loan_analyses(self, word: str) -> list[Analysis]:
        """Заимствование из русского с крымскотатарскими аффиксами: конфет-лер-ни, спаниель-ге, курорт-къа.
        Основа — русское существительное от 4 букв (pymorphy); без аффиксов — только в начальной форме (спаниель),
        иначе это русский текст (трещит, обширный). Лемма — сама основа, перевод — она же."""
        m = _ru_morph()
        w = to_internal(word.lower())
        if m is None or "-" in word or m.word_is_known(word.lower()):
            return []   # всё слово — русская форма (летом, мозги, художники): русский текст, не заимствование
        out = []
        for i in range(len(w) - 1, 3, -1):   # без аффиксов — русский текст (враг, глаз), не заимствование
            prefix, rest = w[:i], w[i:]
            stem = to_surface(prefix)
            if not re.fullmatch(r"[а-яё]+", stem) or not m.word_is_known(stem):
                continue
            # основа — начальная форма существительного (взвод, чемодан, кровать) или без конечного -а (конфет ←
            # конфета); косвенные русские формы (душо-ю, ягод-ки, знаком-ы) — нет
            # туфле ← туфля (я → е на конце, как в крымскотатарском написании заимствований)
            ps = [p for p in m.parse(stem) if "NOUN" in p.tag and p.normal_form in (stem, stem + "а", stem[:-1] + "я")]
            if not ps:
                continue
            name = any({"Name", "Surn", "Patr", "Geox"} & set(p.tag.grammemes) for p in ps)
            gloss = "имя собственное (русское)" if name else LOAN_GLOSS
            entry = {"lemma": stem, "root": prefix, "cat": "N", "back": back_vowel(prefix), "freq": 0, "gloss": gloss}
            for path, score, notes in ([([], 0.0, [])] if not rest else self._parse(rest, "N0", prefix, entry["back"], 0)):
                # глагол от заимствования (парт-ла-в ← партламакъ, абат-ла-ды) — скорее незнакомое КТ слово
                if any(n.startswith(BAD_NOTE) for n in notes) or any(a.morph.id in ("der.la", "der.ay") for _, a, _ in path):
                    continue
                out.append(self._make(word.lower(), entry, prefix, path, NAME_SCORE + score, [gloss], notes))
            if out:
                break   # самая длинная русская основа
        out.sort(key=lambda a: -a.score)
        return out

    def name_analyses(self, word: str, pattern: bool = False) -> list[Analysis]:
        """Слово как имя собственное + аффиксы имени (падежи, принадлежность, сказуемость).

        pattern=True — только основы с окончанием фамилии/отчества (NAME_RE); иначе любая основа от 2 букв
        (для слов с большой буквы внутри предложения, см. sentence.py). Имя не переводится — лемма = основа."""
        w = to_internal(word.lower())
        out = []
        for i in range(len(w), 1, -1):
            prefix, rest = w[:i], w[i:]
            surf = to_surface(prefix)
            if pattern and not NAME_RE.match(surf):
                continue
            entry = {"lemma": surf, "root": prefix, "cat": "N", "back": back_vowel(prefix), "freq": 0,
                     "gloss": NAME_GLOSS if pattern else "имя собственное"}
            for path, score, notes in ([([], 0.0, [])] if not rest else self._parse(rest, "N0", prefix, entry["back"], 0)):
                if any(n.startswith(BAD_NOTE) for n in notes):
                    continue
                out.append(self._make(word.lower(), entry, prefix, path, NAME_SCORE + score,
                                      ["имя собственное"], notes))
        return out

    def _make(self, word, entry, prefix, path, score, notes0, notes) -> Analysis:
        segs = [Segment(to_surface(prefix), "root", entry["cat"], entry.get("gloss") or "", "root")]
        for _, a, t in path:
            segs.append(Segment(t, "affix", a.morph.gloss, a.morph.ru, a.morph.id))
        # обратно к обычной записи по сегментам (й+а → я на стыке)
        surf = to_surface("".join(s.text if s.kind == "affix" else to_internal(s.text) for s in segs))
        _fix_surface(segs, surf)
        return Analysis(word=word, lemma=entry.get("lemma"), root=to_surface(entry["root"]), cat=entry["cat"], segments=segs,
                        score=score, root_gloss=entry.get("gloss"), notes=notes0 + notes,
                        path=[(s, a.morph.id) for s, a, _ in path], root_key=entry["root"] + "|" + entry["cat"])


def _first_char_index(allos: list[Allomorph]) -> dict[str, list[Allomorph]]:
    idx: dict[str, list[Allomorph]] = {}
    for a in allos:
        idx.setdefault(a.text[0], []).append(a)
    return idx


def _last_back(left: str, root_back: bool) -> bool | None:
    """Ряд последней гласной слева: в аффиксах — по самой гласной, в корне — из словаря."""
    for i in range(len(left) - 1, -1, -1):
        ch = left[i]
        if ch in VOWELS:
            b = vowel_backness(ch)
            # «йу»/«йо» после мягкого корня — это й + ӱ/ӧ (кою-нде, коюм-ден), ряд остаётся мягким
            if b and root_back is False and ch in "уо" and i > 0 and left[i - 1] == "й":
                return False
            return b
    return root_back


def _fix_surface(segs: list[Segment], surface: str):
    """Сегменты во внутренней записи → куски обычной записи. «й+гласная», ставшая я/ю/ё/е, достаётся
    сегменту, в котором стоит гласная."""
    internal = [s.text if s.kind == "affix" else to_internal(s.text) for s in segs]
    owner = [k for k, t in enumerate(internal) for _ in t]
    joined = "".join(internal)
    out = [""] * len(segs)
    i = 0
    while i < len(joined):
        prev = joined[i - 1] if i else ""
        if joined[i] == "й" and i + 1 < len(joined) and joined[i + 1] in "аоуе" and (i == 0 or prev in VOWELS or prev in "ъь"):
            out[owner[i + 1]] += {"а": "я", "у": "ю", "о": "ё", "е": "е"}[joined[i + 1]]
            i += 2
        else:
            out[owner[i]] += joined[i]
            i += 1
    for s, t in zip(segs, out):
        s.text = t
    assert "".join(out) == surface, (out, surface)


_DEFAULT: Analyzer | None = None


def default() -> Analyzer:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Analyzer()
    return _DEFAULT


def analyze(word: str, top: int = 5) -> list[Analysis]:
    return default().analyze(word, top)


# корни, у которых в корпусе массово живут оба ряда аффиксов: саат — сааттен 211 / сааттан 132, саатте 129 /
# саатта 144; КРУ 2017: «онъынъ ~ы (диал. ~и)» — мягкие формы диалектные, пометка — data/norm_variants.tsv. 27.11
HARMONY_BOTH = {"саат"}

BAD_NOTE = ("корень не найден", "гармония", "звонкость", "без выпадения", "разделительный аффикс только")


# Аффиксы, которые сами по себе словами не бывают, а в корпусе часто стоят отдельно — лишний пробел при наборе
# или распознавании (нынъ 1215 раз, къа 817, лар 699). Частицы да/де, ки и слова, совпадающие с аффиксом
# (те «тоже» (диал.), та, ка, сы), сюда не входят.
DETACHED_NOTE = "отделённый аффикс, вероятно лишний пробел"
DETACHED = {
    "нынъ": ("GEN", "родительный падеж"), "нинъ": ("GEN", "родительный падеж"),
    "ынъ": ("GEN", "родительный падеж"), "инъ": ("GEN", "родительный падеж"),
    "ны": ("ACC", "винительный падеж"), "ни": ("ACC", "винительный падеж"),
    "гъа": ("DAT", "дательный падеж"), "ге": ("DAT", "дательный падеж"), "къа": ("DAT", "дательный падеж"),
    "дан": ("ABL", "исходный падеж"), "ден": ("ABL", "исходный падеж"), "нен": ("INS", "совместный падеж (с)"), "нан": ("INS", "совместный падеж (с)"),
    "лар": ("PL", "множественное число"), "лер": ("PL", "множественное число"),
    "ларны": ("PL-ACC", "множественное число, винительный"), "лерни": ("PL-ACC", "множественное число, винительный"),
    "ларнынъ": ("PL-GEN", "множественное число, родительный"), "лернинъ": ("PL-GEN", "множественное число, родительный"),
    "ларгъа": ("PL-DAT", "множественное число, дательный"), "лерге": ("PL-DAT", "множественное число, дательный"),
    "лары": ("PL-POSS.3", "множественное число, его/их"), "лери": ("PL-POSS.3", "множественное число, его/их"),
    "деки": ("LOC-ADJ", "находящийся в"),
}

UNK_RUSSIAN = "русское слово (не крымскотатарское)"
UNK_NOISE = "незнакомое слово, вероятно ошибка распознавания"


@lru_cache(maxsize=1)
def _trigrams() -> dict:
    p = DATA / "trigrams.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else {}


def implausible(word: str) -> bool:
    """В слове есть буквенная тройка, которой нет ни в одном надёжном слове корпуса (build/build_trigrams.py):
    «къарьпш», «манасьшда», «эншгмеди». Тройки через дефис не проверяются."""
    tri = _trigrams()
    if not tri:
        return False
    s = "^" + word.lower() + "$"
    return any(s[i:i + 3] not in tri for i in range(len(s) - 2) if "-" not in s[i:i + 3])


def _edits(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@lru_cache(maxsize=1)
def corpus_freq() -> dict[str, int]:
    """Частоты слов корпуса (data/corpus.tsv); пусто, если файла нет."""
    out = {}
    p = DATA / "corpus.tsv"
    if p.exists():
        for line in open(p, encoding="utf-8"):
            w, _, c = line.rstrip("\n").partition("\t")
            if c.isdigit():
                out[w] = int(c)
    return out


def echo_pair(first: str, last: str) -> bool:
    """Рифмованный повтор: вторая часть — эхо первой, смысла не несёт.
    * на м-: китап-митап, отьмек-мотьмек (вторая часть = «м» + первая или первая без начальной согласной);
    * близкое созвучие: союм-сопум, парча-пурча — та же первая и последняя буква, отличие в 1–2 буквах в середине.
    Эхо-часть отдельно почти не встречается: в корпусе она не чаще всей пары (иначе это два слова:
    баба-бала, сени-мени, акъай-апай, тавны-ташны). Не повтор: одинаковые части (янъы-янъы)."""
    if first == last or "-" in first or len(first) < 3:
        return False
    if not (last.startswith("м") and last[1:] in (first, first[1:])) and not (
            first[0] == last[0] and first[-1] == last[-1] and abs(len(first) - len(last)) <= 1
            and len(first) >= 4 and _edits(first[1:-1], last[1:-1]) <= 2):
        return False
    freq = corpus_freq()
    return freq.get(last, 0) <= freq.get(f"{first}-{last}", 0) if freq else True


@lru_cache(maxsize=1)
def _ru_morph():
    try:
        import pymorphy3
        return pymorphy3.MorphAnalyzer()
    except Exception:       # анализатору pymorphy3 не обязателен: без него русские слова не распознаются
        return None


@lru_cache(maxsize=50_000)
def russian_word(word: str) -> str | None:
    """Словарное русское слово: "name" — имя, фамилия, отчество, название места (Печкин, Москва); "word" —
    остальные (обширный, свинью, потоп). Вызывается только для слов без крымскотатарского корня."""
    m = _ru_morph()
    w = word.lower()
    if m is None or len(w) < 4:
        return None
    known = [v for v in dict.fromkeys((w, w.replace("е", "ё"))) if m.word_is_known(v)]
    if not known:
        return None
    # имя — только в начальной форме и от 4 букв («лер» — не форма имени Лера, «оренбурга» — русский текст);
    # ё/е не различаем: «Федор» — начальная форма «Фёдор» (у pymorphy «федор» — отдельное слово с normal_form «фёдор»)
    yo = w.replace("ё", "е")
    for v in known:
        if any({"Name", "Surn", "Patr", "Geox"} & set(p.tag.grammemes) and "nomn" in p.tag
               and p.normal_form.replace("ё", "е") == yo for p in m.parse(v)):
            return "name"
    return "word"


def is_known(a) -> bool:
    """Разбор годится: корень из словаря и нет пометок о нарушении правил. Пояснения вроде «неправильная форма
    местоимения», «вспомогательный глагол», «выпадение гласной» — это нормальные разборы, не ошибки."""
    return a is not None and a.lemma is not None and not any(
        (n.startswith(BAD_NOTE) and not n.startswith("без выпадения гласной")) or "не выпадает" in n
        for n in a.notes)
    # «омюри, акъылына, вакъытында» — вариант без выпадения гласной: по корпусу массовый (омюри 611 / омрю 250,
    # акъылына 357 / акълына 264), разбор знакомый, помета о норме остаётся (27.11)


_VOWELS = "аыоуеиёюяэ"


_META = {"диал", "устар", "пере", "разг", "собир", "соби", "назв", "кото", "како", "кого", "чего", "чему", "част",
         "имен", "глаг", "форм", "употр", "упот", "смыс", "знач"}


def _ru_overlap(g1: str, g2: str) -> bool:
    """Переводы производного и корня перекликаются (деточка/ребёночек — ребёнок, кто учит — учить): общая
    основа русских слов (первые 4 буквы, ё=е). Длина корня не критерий (эв, ич, ад — двубуквенные, 26.11)."""
    def stems(g):
        return {w[:4] for w in re.findall(r"[а-я]{4,}", g.lower().replace("ё", "е"))} - _META
    return bool(stems(g1) & stems(g2))


@lru_cache(maxsize=1)
def _norm_variants() -> dict[str, tuple[str, str, str]]:
    """Ненормативные формы из научных статей (kt_core/grammar/norm_variants.tsv): форма → (норма, тип, пояснение)."""
    out = {}
    p = DATA / "norm_variants.tsv"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            c = line.split("	")
            if len(c) >= 4 and not line.startswith("#"):
                out[c[0]] = (c[1], c[2], c[3])
    return out


_PRODUCTIVE = {"der.ly", "der.syz", "der.lyq", "der.dzhy"}
# совпадение с корнем-омонимом, производным не являются: урлукъ «семя» ≠ ур «опухоль» + лукъ, ярлы «бедный» ≠
# яр «обрыв» + лы, сувлыкъ «удила» (диал.)
_NOT_DERIVED = {"урлукъ", "ярлы", "йарлы", "къайлы", "сувлыкъ"}


# глаголы на -ла(ш/н/т), которые с созвучным именем не связаны (омонимия корня): агъламакъ «плакать» ≠ агъ «сеть»
# основы-исключения (проверка 50 случайных длинных корней 27.11): къокъламакъ «нюхать» — от къокъу «запах», не от
# къокъ «кизяк»; къазаланмакъ «пукнуть» ≠ къаза «несчастный случай»; кевделенмек «возникать» ≠ кевде «тело»
_NOT_VERBALIZED = ("агъла", "къокъла", "къазала", "кевделен")
# короткие корни (≤ 3 букв), у которых связь глагола на -ла с именем видна по переводам словаря (27.11, просмотр
# всех 175 корней; спорные — агъ, ай, сал, та, бу, до, сай, ат, якъ, ая, яш, дем, кок — не раскладываются;
# правила и источники — kt_core/grammar/morfemika.md)
_VBZ_SHORT = set("""ав ад аз акъ анъ ар ахт аш аша ашы баа бал баш бир бол бор боя був буз газ дал дым ем ер зор
зыт из иза ири ич иш йыл йыр кир куе маз мая ме мум мых наз нал нем нур оба ой оке оп оф оя от пай пас пат пей
пис пул пус рус рух саз сап сес сис сув сый сыр сюс таз тай там тар тез тер тик тиш тоз топ тор тот туз туш тыз
тюз тюк удж улу ун урт ус утю фал хав хач хор хош чая чек чер чет чим чув чул чюй шек эв эйи эки эс юва юзь юк
ягъ яра ёд ёкъ ёл ёт таш уф ох инъ""".split())   # таш, уф, ох, инъ, эки — Османова, Ваапова 2020 (по Меметову 2006)


def _verbalized(b: "Analysis", a: "Analysis") -> bool:
    """Глагол от имени на -ла и его залоговые -лаш/-лан/-лат (якъынлашмакъ = якъын + лаш, сакъламакъ = сакъ + ла):
    словарная статья-глагол раскрывается до имени-корня со словарным переводом. 27.11"""
    if a.cat != "V" or (a.lemma or "").startswith(_NOT_VERBALIZED) or len(b.segments) < 2 or b.segments[1].id != "der.la":
        return False
    rg = (b.root_gloss or "").lstrip()
    if not rg or rg.startswith("=") or "незнаком" in rg or any(n.startswith(BAD_NOTE) for n in b.notes):
        return False
    # короткий корень (агъ «сеть» — агъламакъ «плакать», ай «луна» — айланмакъ, сал «плот» — салламакъ): только при
    # перекличке переводов (хач «крест» — хачланмакъ «скреститься»); проверка 80 случайных: ошибки — на корнях ≤ 3 букв
    surf = to_surface(b.root)
    return len(surf) >= 4 or surf in _VBZ_SHORT or _ru_overlap(a.root_gloss or "", rg)


def _productive(b: "Analysis", a: "Analysis") -> bool:
    """Продуктивные прозрачные суффиксы имён (-лы, -сыз, -лыкъ, -джы): словарное производное раскрываем и без
    созвучия переводов (эвли «семейный» = эв + ли, ишсиз = иш + сиз, заводджы = завод + джы). Корень — имя
    со словарным переводом, не диалектная отсылка «= ...». Проверено по 7 тыс. статей: ≈95 % верно (26.11)."""
    der = [s for s in b.segments[1:] if s.id.startswith("der.") or s.id in _PRODUCTIVE]
    return (a.root not in _NOT_DERIVED and bool(der) and all(s.id in _PRODUCTIVE for s in der) and b.cat == "N" and len(b.root) >= 2
            and not b.root_gloss.lstrip().startswith("=") and "незнаком" not in b.root_gloss
            and not (a.root_gloss or "").lstrip().startswith(("=", "К.к")))


def composition(word: str, an: "Analyzer | None" = None) -> Analysis | None:
    """Разбор по составу (школьный): корень — самый глубокий. Словарную статью-производное раскрываем до корня
    (балачыкъ → бала + чыкъ, огретиджи → огрет + иджи). Соотносительные огрен-/огрет- (производящего *огре- нет)
    не делим — корень огрет-, с пометой (Таирова 2016). На выбор разбора (analyze) не влияет — только для показа."""
    an = an or default()
    res = an.analyze(word, 12)
    if not res:
        return None
    a = res[0]
    deriv = ("refl", "recip", "caus", "pass", "agent.v")

    def split(x):
        i = 1
        while i < len(x.segments) and (x.segments[i].id.startswith("der.") or x.segments[i].id in deriv):
            i += 1
        return x.segments[i:]

    tail = [(s.text, s.gloss) for s in split(a)]
    best = a
    for b in res[1:]:
        ord_num = b.lemma in NUMERALS and any(s.id == "der.ord" for s in b.segments)
        vbz = _verbalized(b, a)
        if (len(b.root) < len(best.root) and a.root.startswith(b.root)
                and b.score > a.score - (20 if ord_num or vbz else 10)
                and [(s.text, s.gloss) for s in split(b)] == tail and b.root_gloss
                and (not a.root_gloss or _ru_overlap(a.root_gloss, b.root_gloss)
                     or ord_num or vbz or _productive(b, a))):
            best = b
    segs = list(best.segments)
    # -лаш/-леш, -лан/-лен — один словообразовательный аффикс глагола от имени (школьная грамматика): якъын + лаш
    if len(segs) > 2 and segs[1].id == "der.la" and segs[2].id in ("recip", "refl"):
        kind = "становиться, взаимно (-лаш)" if segs[2].id == "recip" else "возвратно-страдательный (-лан)"
        segs[1:3] = [Segment(segs[1].text + segs[2].text, "affix", "VBZ", f"глагол от имени: {kind}",
                             "der.lash" if segs[2].id == "recip" else "der.lan")]
    notes = list(a.notes)
    r = segs[0]
    stem = r.text[:-1]
    if (best.cat == "V" and r.text[-1] in "нт" and len(stem) >= 2 and stem[-1] in _VOWELS
            and not any(e["cat"] == "V" for e in an.lex.get(stem, ()))
            and any(e["cat"] == "V" and e.get("gloss") for e in an.lex.get(stem + "н", ()))
            and any(e["cat"] == "V" and e.get("gloss") for e in an.lex.get(stem + "т", ()))):
        # Таирова Г. М. «Роль залоговых аффиксов в КТ языке» (Вопр. КТ филологии, 2016, № 2): огрен– огрет,
        # узан – узат, уян – уят — производящего глагола нет, залоговый аффикс — неотделимая часть корня,
        # такие глаголы корневые (асыл фииль). Корень не делим, только помечаем соотносительную пару.
        other = stem + ("т" if r.text[-1] == "н" else "н")
        notes.append(f"{r.text}- / {other}-: соотносительные глаголы, -{r.text[-1]} входит в корень (асыл фииль)")
    return Analysis(word, best.lemma, segs[0].text, best.cat, segs, best.score, best.root_gloss,
                    notes, list(best.path), best.root_key)
