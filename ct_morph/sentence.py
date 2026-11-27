"""
Разбор предложения целиком: выбор разбора каждого слова с учётом соседей и составные (аналитические) формы.

Соседи. Каждому разбору присваивается грубый тег (часть речи + последние аффиксы: «N:LOC», «V:PST.1SG», «AUX»,
частые служебные слова — сами по себе: «L:бир»). Модель соседних тегов (data/context.json, build/train_context.py)
обучена на корпусе без разметки (EM, вперёд-назад). Лучшая цепочка разборов — алгоритм Витерби:
  оценка разбора анализатора + λ · log( P(тег | тег слева) / P(тег) ).

Составные формы — пары слов, которые по-русски передаются одним сказуемым (пособие, § в скобках):
  яза эди (§ 19), истер эди (§ 59), кельген эди (§ 85), бараджакъ эди (§ 74), язмакъта эди (§ 84),
  кельген экен (§ 89), алып олам (§ 39), яза биле (§ 39), бармакъ керек (§ 49), окъуп чыкъты (§ 35)…
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache

from .analyzer import DATA, UNK_NOISE, UNK_RUSSIAN, Analysis, default, is_known
from .orth import to_internal, words

TOP = 5            # разборов на слово
# Служебные слова: если слово есть в словаре само по себе, соседи его разбор не меняют
# («ичюн» — послелог «для», а не «ич-и-н»).
FUNCTION = frozenset("""ичюн киби сонъ эвель акъкъында иле къадар ве амма лякин я да де даа ёкъ керек дегиль бу шу
эм эр бир эгер исе чюнки башкъа къаршы бойле шойле ойле кене эп пек чокъ аз энди шимди эбет тек ялынъыз деп
бугунь ярын дюнь эле эки учь бутюн эбедий ич
бирден чокътан эвельден ничюн""".split())   # наречия-формы (бирден «вдруг», чокътан «давно») — 25.11
# служебное слово, которое само — форма другой леммы: «деп» — деепричастие от демек («говоря»), а не диалектное
# существительное «деп» из словаря (оценка 15.11: «юрт деп тиль»)
FUNCTION_LEMMA = {"деп": "демек"}
ALPHA = 5.0        # сглаживание вероятностей соседства


@dataclass
class Compound:
    start: int               # индексы слов в предложении
    end: int
    name: str
    section: str             # параграф пособия
    ru: str                  # как передаётся по-русски
    feature: str             # признак для подбора параграфов (grammar_index)

    @property
    def text(self) -> str:
        return f"{self.name} ({self.section}): {self.ru}"


@dataclass
class Token:
    word: str
    analyses: list[Analysis]          # кандидаты, выбранный — первый
    changed: bool = False             # соседи изменили выбор по сравнению с разбором слова отдельно

    @property
    def best(self) -> Analysis | None:
        return self.analyses[0] if self.analyses else None


@dataclass
class Sentence:
    text: str
    tokens: list[Token]
    compounds: list[Compound] = field(default_factory=list)


# ------------------------------------------------------------------ теги

def last_ids(a: Analysis) -> list[str]:
    return [s.id for s in a.segments[1:] if s.id]


CASES = {"GEN", "ACC", "DAT", "LOC", "ABL", "INS", "EQU", "MANNER", "KI"}
# Отрицание и залоги на синтаксическую роль слова не влияют — в теге их нет (иначе соседи выбирали бы между
# «биль-ме-й» и словарной леммой «бильмемек»).
NOT_IN_TAG = {"NEG", "REFL", "RECP", "CAUS", "PASS", "ABIL", "VBZ", "VBZ.BECOME"}
PERSON = {"1SG", "2SG", "1PL", "2PL", "3PL"}


def tag(a: Analysis, lexical: frozenset | set = frozenset()) -> str:
    """Грубый тег — синтаксическая роль слова: падеж (у имени и причастия одинаково), сказуемость, время + лицо."""
    if a.segments and a.segments[0].gloss == "AUX":
        return "AUX"
    if a.lemma in lexical and len(a.segments) == 1:
        return "L:" + a.lemma
    gl = [s.gloss for s in a.segments[1:] if s.gloss not in NOT_IN_TAG]
    if gl and gl[-1] == "Q":
        gl = gl[:-1]
    if not gl:
        return a.cat + ":0"
    last = gl[-1]
    if last in CASES:
        return "CASE:" + last
    if last.startswith("POSS"):
        return "POSS"
    if last.startswith("COP"):
        return "PRED"
    if last in PERSON and len(gl) > 1:
        return "V:" + gl[-2] + "." + last
    return ("N:" if a.cat == "N" and last == "PL" else "V:") + last


@lru_cache(maxsize=1)
def model() -> dict | None:
    p = DATA / "context.json"
    if not p.exists():
        return None
    m = json.load(open(p, encoding="utf-8"))
    m["lexical"] = frozenset(m.get("lexical", []))
    m["total"] = sum(m["unigram"].values())
    return m


def _lp_unigram(m: dict, t: str) -> float:
    return math.log((m["unigram"].get(t, 0.0) + 0.5) / (m["total"] + 0.5 * len(m["unigram"])))


def _lp_trans(m: dict, prev: str, t: str) -> float:
    """log P(t | prev) − log P(t): насколько сосед слева повышает (или понижает) вероятность тега."""
    row = m["bigram"].get(prev, {})
    n = sum(row.values()) if row else 0.0
    pu = math.exp(_lp_unigram(m, t))
    return math.log((row.get(t, 0.0) + ALPHA * pu) / (n + ALPHA)) - math.log(pu)


_WORD_CASED = re.compile(r"[а-яёъьА-ЯЁЪЬ]+(?:-[а-яёъьА-ЯЁЪЬ]+)*")


def segments(text: str, cased: bool = False) -> list[list[str]]:
    """Текст → отрезки слов между знаками препинания (через границу предложения соседство не учитывается).
    cased=True — слова в исходном регистре (те же границы, что у words())."""
    out = []
    for part in re.split(r"[.!?;:…–—«»\"()\[\]]+|\s-\s", text):
        ws = _WORD_CASED.findall(part) if cased else words(part)
        if ws:
            out.append(ws)
    return out


def _names(toks: list[Token], cased: list[str]) -> None:
    """Слово с большой буквы не в начале отрезка, без словарного разбора → имя собственное (Гога, Мерджан):
    не переводится, аффиксы после имени отделяются (Гогагъа → Гога + DAT)."""
    an = default()
    for i, (t, cw) in enumerate(zip(toks, cased)):
        if not cw[:1].isupper() or (t.best is not None and is_known(t.best)):
            continue
        if t.best is not None and (t.best.root_gloss or "").startswith(UNK_NOISE):
            continue   # мусор распознавания: в распознанных текстах большая буква бывает где попало (юрегнме)
        if i == 0 and t.best is not None and (t.best.lemma is not None or (t.best.root_gloss or "").startswith((UNK_NOISE, UNK_RUSSIAN))):
            continue   # в начале отрезка большая буква ничего не значит: имя — только вместо выдуманного корня
        names = an.name_analyses(cw)
        if names:
            best = _pick_name(an, names)
            t.analyses = [best] + [a for a in t.analyses if a.lemma is not None]
            t.changed = True


# падежи и множественное число после имени: длинные аффиксы (Матроскин-нинъ, Печкин-нен, Мерджан-дан) отделяем
# всегда, короткие и двусмысленные (Айше-ни, Фери-де?) — только если основа сама известное имя
_NAME_AFFIX_STRONG = {"gen", "instr", "abl", "pl", "dat"}
_NAME_AFFIX_WEAK = {"acc", "loc", "dat", "gen", "instr", "abl", "pl"}


def _known_name(an, lemma: str | None) -> bool:
    from .analyzer import russian_word
    if not lemma:
        return False
    es = an.lex.get(to_internal(lemma), ())
    return any(e.get("lemma") == lemma and set(e.get("src") or ()) & {"names", "toponyms", "places"} for e in es) \
        or russian_word(lemma) == "name"


def _seen_alone(stem: str | None, word: str) -> bool:
    """Основа встречается в корпусе отдельным словом не реже, чем вся форма (Простоквашино — Простоквашинода):
    короткий аффикс после неё — падеж, а не часть имени. 24.11."""
    from .analyzer import corpus_freq
    if not stem or len(stem) < 4:
        return False
    f = corpus_freq()
    return f.get(stem, 0) >= 2 and f.get(stem, 0) >= f.get(word.lower(), 0)


def _pick_name(an, names: list[Analysis]) -> Analysis:
    """Из разборов «имя + аффиксы» (name_analyses) выбрать правдоподобный: цельное слово, если оно само известное
    имя; иначе имя + один падежный аффикс (длинный — всегда, короткий — при известной основе); иначе лучший по баллу."""
    by_score = sorted(names, key=lambda a: -a.score)
    whole = next((a for a in by_score if len(a.segments) == 1), None)
    if whole is not None and _known_name(an, whole.lemma):
        return whole
    split = [a for a in by_score if len(a.path) == 1 and len(a.segments) == 2 and len(a.root) >= 3 and (
        (a.path[0][1] in _NAME_AFFIX_STRONG and len(a.segments[1].text) >= 3)
        or (a.path[0][1] in _NAME_AFFIX_WEAK and (_known_name(an, a.lemma) or _seen_alone(a.lemma, a.word))))]
    return split[0] if split else by_score[0]


def viterbi(cands: list[list[Analysis]], m: dict, lam: float) -> list[int]:
    lex = m["lexical"]
    tags = [[tag(a, lex) for a in cs] for cs in cands]
    best = [[(cands[0][j].score + lam * _lp_trans(m, "<s>", tags[0][j]), -1) for j in range(len(cands[0]))]]
    for i in range(1, len(cands)):
        row = []
        for j, a in enumerate(cands[i]):
            row.append(max((best[i - 1][k][0] + a.score + lam * _lp_trans(m, tags[i - 1][k], tags[i][j]), k)
                           for k in range(len(cands[i - 1]))))
        best.append(row)
    last = len(cands) - 1
    j = max(range(len(cands[last])), key=lambda k: best[last][k][0] + lam * _lp_trans(m, tags[last][k], "</s>"))
    path = [j]
    for i in range(last, 0, -1):
        j = best[i][j][1]
        path.append(j)
    return path[::-1]


# ------------------------------------------------------------------ составные формы

def _ends(a: Analysis | None, *ids: str) -> bool:
    return bool(a) and bool(last_ids(a)) and last_ids(a)[-1] in ids


def _is_aux(a: Analysis | None, kind: str) -> bool:
    return bool(a) and a.lemma == "эмек" and any(s.id == f"aux.{kind}" for s in a.segments[1:])


COMPOUND_VERBS = {"чыкъмакъ": "до конца", "бермек": "для другого / сразу", "бакъмакъ": "попробовать",
                  "кетмек": "полностью, прочь", "кельмек": "сделать и прийти", "алмакъ": "для себя",
                  "къалмакъ": "так и остаться", "отурмакъ": "сидеть делая", "турмакъ": "продолжать",
                  "башламакъ": "начать"}


COMPOUND_A = {"башламакъ": "начать", "бермек": "длительность, лёгкость", "турмакъ": "продолжать",
              "кетмек": "постепенно, продолжать", "къалмакъ": "так и остаться", "отурмакъ": "долго, сидя",
              "ятмакъ": "долго, лёжа", "кельмек": "постепенно, с давних пор"}


def compounds(tokens: list[Token]) -> list[Compound]:
    out = []
    for i in range(len(tokens) - 1):
        a, b = tokens[i].best, tokens[i + 1].best
        if not a or not b:
            continue
        w = f"{tokens[i].word} {tokens[i + 1].word}"
        if _is_aux(b, "pst"):
            if _ends(a, "prs"):
                out.append(Compound(i, i + 1, f"{w} — составное прошедшее", "§ 19",
                                    "длительное или повторявшееся действие в прошлом: «делал»", "*prs+cop.pst"))
            elif _ends(a, "aor", "aor.neg"):
                out.append(Compound(i, i + 1, f"{w} — настояще-будущее в прошедшем", "§ 59",
                                    "сослагательное: «сделал бы» (с отрицанием -маз — «не сделал бы»)",
                                    "*aor+cop.pst"))
            elif _ends(a, "ptcp.pst"):
                out.append(Compound(i, i + 1, f"{w} — давнопрошедшее", "§ 85",
                                    "действие задолго до другого или давно: «сделал (раньше)»", "*ptcp.pst+cop.pst"))
            elif _ends(a, "ptcp.fut"):
                out.append(Compound(i, i + 1, f"{w} — будущее в прошедшем", "§ 74",
                                    "«собирался сделать», «должен был сделать», «сделал бы»", "*ptcp.fut+cop.pst"))
            elif _ends(a, "prog.makta", "prog"):
                out.append(Compound(i, i + 1, f"{w} — длительное в прошедшем", "§ 84",
                                    "«продолжал делать», «делал (в тот момент)»", "*prog+cop.pst"))
            elif _ends(a, "necess"):
                out.append(Compound(i, i + 1, f"{w} — долженствование в прошедшем", "§ 49",
                                    "«должен был сделать»", "necess"))
            elif _ends(a, "cond"):
                out.append(Compound(i, i + 1, f"{w} — условное в прошедшем", "§ 46",
                                    "«если бы сделал», «хоть бы»", "cond"))
            elif a.cat == "N":
                out.append(Compound(i, i + 1, f"{w} — именное сказуемое в прошедшем", "§ 21",
                                    "«был (была, было) …»: лезетли эди — было вкусным", "*noun+cop.pst"))
        elif _is_aux(b, "evid") and _ends(a, "ptcp.pst", "prs", "aor"):
            out.append(Compound(i, i + 1, f"{w} — пересказательное составное", "§ 89",
                                "«оказывается, делал/сделал» (с чужих слов)", "evid"))
        elif b.lemma == "олмакъ" and _ends(a, "cvb.ip"):
            out.append(Compound(i, i + 1, f"{w} — форма возможности", "§ 39", "«мочь сделать»", "abil"))
        elif b.lemma == "бильмек" and _ends(a, "prs"):
            out.append(Compound(i, i + 1, f"{w} — форма возможности", "§ 39", "«уметь, мочь делать»", "abil"))
        elif b.lemma == "керек" and _ends(a, "inf"):
            out.append(Compound(i, i + 1, f"{w} — долженствование", "§ 49", "«нужно сделать»", "necess"))
        elif _ends(a, "prs") and b.cat == "V" and b.lemma in COMPOUND_A and not (a.lemma or "").startswith("эт"):
            # деепричастие на -а/-е/-й + башла-/бер-/тур-/кет-/къал-/отур-: тюше башладылар, джайдыра берип,
            # корюнмей башлады (разбор 300 предложений, 27.11)
            out.append(Compound(i, i + 1, f"{w} — составной глагол", "§ 35",
                                f"смысл несёт первый глагол, второй добавляет оттенок: {COMPOUND_A[b.lemma]}",
                                "*cvb.a+verb"))
        elif _ends(a, "cvb.ip") and b.cat == "V" and b.lemma in COMPOUND_VERBS:
            out.append(Compound(i, i + 1, f"{w} — составной глагол", "§ 35",
                                f"смысл несёт первый глагол, второй добавляет оттенок: {COMPOUND_VERBS[b.lemma]}",
                                "*cvb.ip+verb"))
    return out


# ------------------------------------------------------------------ разбор

AUX_AFTER = {"эди", "эдим", "эдинъ", "эдик", "эдинъиз", "эдилер", "экен", "экенсинъ", "экенмен"}
HORT_CUES = {"айды", "айдынъыз", "айдийнъиз"}


def _prefer(tok: Token, pick) -> None:
    """Поставить первым кандидата, для которого pick(a) истинно (если такой есть)."""
    for k, a in enumerate(tok.analyses):
        if pick(a):
            if k:
                tok.analyses = [a] + tok.analyses[:k] + tok.analyses[k + 1:]
                tok.changed = True
            return


def _rules(toks: list[Token]) -> None:
    """Правила для частых омонимов, которые статистика соседей не разводит (оценка 14.11).

    * биле — частица «даже» после падежной формы или условного (-са): «такъдирде биле», «десе биле»;
      глагол «знает / может» после именительного, деепричастия и перед эди/экен: «алла биле», «яза биле».
    * бар / вар — «есть»; «иди» (бармакъ / вармакъ) — после дательного падежа (оценка 16.11: «вар» в корпусе 732
      раза, почти всегда «есть», а выбирался глагол).
    * -майым / -йым: настоящее 1 л. ед. («анъламайым» — не понимаю) против побудительного («давай не…»):
      формы совпадают, побудительное выбирается только после «айды».
    """
    for i, t in enumerate(toks):
        prev = toks[i - 1].best if i else None
        nxt = toks[i + 1].word.lower() if i + 1 < len(toks) else ""
        b = t.best
        if t.word.lower() == "биле" and prev is not None and nxt not in AUX_AFTER:
            ids = [s.gloss for s in prev.segments[1:]]
            if ids and (ids[-1] in CASES or ids[-1] == "COND"):
                _prefer(t, lambda a: a.lemma == "биле" and len(a.segments) == 1)
        elif t.word.lower() in ("бар", "вар"):
            # «бар/вар» — «есть» (вар — южн. и старое написание: «вар эди», «даа вар ки»); повелительное «иди»
            # (бармакъ/вармакъ) — только после формы на дательный падеж: «мектепке вар»
            w = t.word.lower()
            dat = prev is not None and any(s.gloss == "DAT" for s in prev.segments[1:])
            if dat:
                _prefer(t, lambda a: a.lemma == w + "макъ" and len(a.segments) == 1)
            else:
                _prefer(t, lambda a: a.lemma == w and len(a.segments) == 1)
        elif b is not None and b.segments and b.segments[-1].gloss in ("HORT.1SG", "1SG"):
            lemma, cue = b.lemma, bool(i and toks[i - 1].word.lower() in HORT_CUES)
            if cue:
                _prefer(t, lambda a: a.lemma == lemma and a.segments[-1].gloss == "HORT.1SG")
            elif b.segments[-1].gloss == "HORT.1SG":
                _prefer(t, lambda a: a.lemma == lemma and a.segments[-1].gloss == "1SG"
                        and any(s.gloss == "PRS" for s in a.segments))


def analyze_sentence(text: str, lam: float | None = None) -> Sentence:
    an, m = default(), model()
    tokens: list[Token] = []
    comps: list[Compound] = []
    for seg, seg_cased in zip(segments(text), segments(text, cased=True)):
        cands = [an.analyze(w, TOP) for w in seg]
        toks = [Token(w, list(c)) for w, c in zip(seg, cands)]
        for i, (w, c) in enumerate(zip(seg, cands)):
            if w in FUNCTION:
                lemma = FUNCTION_LEMMA.get(w, w)
                bare = [a for a in c if a.lemma == lemma and (len(a.segments) == 1 or w in FUNCTION_LEMMA)]
                if bare:
                    toks[i].analyses = bare + [a for a in c if a is not bare[0]]
                    cands[i] = (bare[0],)
            elif c and c[0].lemma is None and (c[0].root_gloss or "").startswith((UNK_NOISE, UNK_RUSSIAN)):
                # честная пометка (мусор распознавания, русское слово) не заменяется соседями на выдуманный корень
                cands[i] = (c[0],)
        idx = [i for i, c in enumerate(cands) if c]
        if m and len(idx) > 1:
            path = viterbi([cands[i] for i in idx], m, m.get("lambda", 1.0) if lam is None else lam)
            for i, j in zip(idx, path):
                if j:
                    toks[i].analyses = [cands[i][j]] + [a for k, a in enumerate(cands[i]) if k != j]
                    toks[i].changed = True
        _rules(toks)
        _names(toks, seg_cased)
        for c in compounds(toks):       # составные формы — только внутри отрезка между знаками препинания
            c.start += len(tokens)
            c.end += len(tokens)
            comps.append(c)
        tokens.extend(toks)
    return Sentence(text, tokens, comps)
