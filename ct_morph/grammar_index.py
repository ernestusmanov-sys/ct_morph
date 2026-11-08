"""
Подбор материалов учебников к переводимому тексту.

* Параграфы методического пособия (data/grammar/sections.json, build/build_grammar.py): к каждому — признаки,
  по которым он нужен. КТ: id аффиксов в разборе анализатора (grammar.py). РУ: признаки русского предложения
  (pymorphy3 и служебные слова).
* Разбор ошибок из «Сейран оджанынъ дерслери» (data/grammar/corrections.json): строки, где встречаются
  слова переводимого текста (русские леммы исходника, крымскотатарские леммы перевода).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from .analyzer import DATA, default
from .orth import words as kt_words

# ключ параграфа → (аффиксы анализатора, признаки русского текста)
TOPICS: dict[str, tuple[set[str], set[str]]] = {
    "1.11": ({"*alt"}, set()),
    "1.12": ({"prs"}, set()),
    "1.13": ({"pst"}, set()),
    "1.14": ({"poss.1sg", "poss.2sg", "poss.3", "poss.1pl", "poss.2pl"}, {"possessive"}),
    "1.17": ({"*poss+case"}, {"possessive"}),
    "1.18": ({"neg"}, {"neg"}),
    "1.19": ({"*prs+cop.pst"}, {"past_impf"}),
    "1.20": ({"ptcp.pst"}, {"which", "participle"}),
    "1.21": ({"pred.1sg", "pred.2sg", "pred.1pl", "pred.2pl", "pred.3", "*noun+cop.pst"}, {"copula"}),
    "1.24": ({"instr"}, {"with"}),
    "1.25": ({"der.ki"}, {"that_conj"}),
    "1.26": ({"cvb.ip"}, {"gerund"}),
    "1.27": ({"recip"}, {"each_other"}),
    "1.28": ({"q"}, {"question"}),
    "1.29": (set(), {"post_abl"}),
    "1.30": ({"aor"}, {"habitual"}),
    "1.33": ({"aor.neg", "aor.neg.1sg"}, set()),
    "1.31": (set(), {"numeral"}),
    "1.32": (set(), {"numeral"}),
    "1.34": (set(), {"post_nom"}),
    "1.35": ({"*cvb.ip+verb"}, {"compound_verb"}),
    "1.36": (set(), {"pronoun_case"}),
    "1.37": ({"evid"}, {"reported"}),
    "1.38": ({"imp.3", "imp.2pl"}, {"imperative"}),
    "1.39": ({"abil"}, {"can"}),
    "1.42": (set(), {"compar"}),
    "1.43": ({"der.ly"}, set()),
    "1.44": ({"der.syz"}, {"without"}),
    "1.45": ({"ptcp.fut", "fut.1sg", "fut.2sg"}, {"future"}),
    "2.46": ({"cond"}, {"if"}),
    "2.48": ({"manner"}, {"until"}),
    "2.49": ({"necess"}, {"must"}),
    "2.50": (set(), {"all_every"}),
    "2.51": (set(), {"self"}),
    "2.52": (set(), {"nobody"}),
    "2.53": ({"prog", "prog.makta"}, {"progressive"}),
    "2.56": (set(), {"somebody"}),
    "2.58": ({"opt", "hort.1sg", "hort.1pl"}, {"wish"}),
    "2.59": ({"*aor+cop.pst"}, {"would"}),
    "2.60": ({"*ptcp.pst+loc"}, {"when"}),
    "2.62": (set(), {"post_gen"}),
    "2.64": ({"der.lyq"}, set()),
    "2.65": ({"der.dzhy"}, set()),
    "2.69": ({"der.chyq"}, set()),
    "2.70": ({"*ptcp.fut+noun"}, {"which_future"}),
    "2.72": (set(), {"intend"}),
    "2.73": ({"*ptcp.pst+poss"}, {"which_subject"}),
    "2.74": ({"*ptcp.fut+cop.pst"}, {"would", "intend_past"}),
    "2.75": ({"*ptcp.fut+poss"}, {"which_future"}),
    "2.77": ({"cvb.arak"}, {"gerund"}),
    "2.78": (set(), {"until"}),
    "2.79": (set(), {"gerund", "while"}),
    "2.81": ({"cvb.madan"}, {"before", "without_doing"}),
    "2.82": (set(), {"after"}),
    "2.83": ({"pass"}, {"passive"}),
    "2.84": ({"*prog+cop.pst"}, set()),
    "2.85": ({"*ptcp.pst+cop.pst"}, set()),
    "2.88": ({"caus"}, {"causative"}),
    "2.89": ({"evid"}, {"reported"}),
    "2.90": (set(), {"conj"}),
    "2.91": (set(), {"particle"}),
    "2.92": ({"vn.ma", "vn.uv", "vn.ysh"}, set()),
    "2.94": ({"der.la", "der.ay"}, set()),
}

RU_WORDS = {
    "if": {"если", "ежели", "коли"},
    "would": {"бы", "б"},
    "neg": {"не", "нет", "ни"},
    "question": {"ли", "разве", "неужели"},
    "possessive": {"мой", "твой", "его", "её", "ее", "наш", "ваш", "их", "свой"},
    "which": {"который", "которая", "которое", "которые"},
    "that_conj": {"что", "чтобы"},
    "with": {"с", "со", "вместе"},
    "each_other": {"друг"},
    "post_abl": {"после", "кроме", "раньше", "прежде", "начиная", "из-за", "чем"},
    "post_nom": {"для", "как", "о", "об", "про", "через", "по"},
    "post_gen": {"около", "вокруг", "вместо", "между", "среди", "возле", "напротив", "ради", "вдоль", "внутри"},
    "compound_verb": {"начать", "начинать", "продолжать", "перестать", "закончить", "успеть"},
    "pronoun_case": {"меня", "мне", "мной", "тебя", "тебе", "тобой", "него", "нему", "ним", "нём", "неё", "ней",
                     "нас", "нам", "нами", "вас", "вам", "вами", "них", "ним", "ними"},
    "reported": {"оказывается", "говорят", "якобы", "будто"},
    "can": {"мочь", "уметь", "можно", "нельзя", "суметь", "смочь", "невозможно", "возможно"},
    "compar": {"чем", "самый", "более", "менее", "лучше", "хуже", "больше", "меньше"},
    "without": {"без", "безо"},
    "must": {"надо", "нужно", "должен", "должна", "должно", "должны", "необходимо", "обязан", "следует"},
    "all_every": {"весь", "все", "всё", "каждый", "любой"},
    "self": {"сам", "сама", "сами", "себя", "себе", "собой"},
    "nobody": {"никто", "ничто", "ничего", "никакой", "нигде", "никогда", "никуда", "ничей"},
    "somebody": {"кто-то", "что-то", "какой-то", "где-то", "кое-что", "кое-кто", "кто-нибудь", "что-нибудь"},
    "progressive": {"продолжать", "сейчас", "теперь"},
    "wish": {"пусть", "давай", "давайте", "хоть", "хотелось"},
    "when": {"когда"},
    "until": {"пока", "покуда"},
    "while": {"пока", "в то время как"},
    "before": {"прежде", "перед", "до"},
    "after": {"после"},
    "intend": {"собираться", "намереваться", "хотеть"},
    "intend_past": {"собирался", "собиралась", "собирались"},
    "causative": {"заставить", "заставлять", "велеть", "позволить", "разрешить"},
    "conj": {"и", "но", "а", "или", "потому", "поэтому", "хотя", "однако", "зато", "либо", "так"},
    "particle": {"же", "ведь", "даже", "только", "лишь", "тоже", "также", "ещё", "еще", "уже", "вот"},
    "habitual": {"обычно", "всегда", "часто", "иногда", "каждый"},
}


@lru_cache(maxsize=1)
def sections() -> dict[str, dict]:
    return {s["key"]: s for s in json.load(open(DATA / "grammar" / "sections.json", encoding="utf-8"))}


@lru_cache(maxsize=1)
def corrections() -> list[dict]:
    return json.load(open(DATA / "grammar" / "corrections.json", encoding="utf-8"))


# ------------------------------------------------------------------ признаки текста

def kt_features(text: str) -> set[str]:
    from .sentence import analyze_sentence
    sent = analyze_sentence(text)
    feats = {c.feature for c in sent.compounds}
    for tok in sent.tokens:
        a = tok.best
        if not a:
            continue
        ids = [s.id for s in a.segments[1:] if s.id]
        feats.update(ids)
        if any("чередование" in n for n in a.notes):
            feats.add("*alt")
        for x, y in zip(ids, ids[1:]):
            feats.add(f"*{x}+{y}")
            if x.startswith("poss") and y in ("gen", "acc", "dat", "dat.poss", "dat.poss3", "loc", "loc.poss3",
                                              "abl", "abl.poss3"):
                feats.add("*poss+case")
            if x == "ptcp.pst" and y in ("loc", "loc.poss3"):
                feats.add("*ptcp.pst+loc")
            if x in ("ptcp.pst", "ptcp.fut") and y.startswith("poss"):
                feats.add(f"*{x}+poss")
        if ids and ids[-1] == "ptcp.fut" and a.cat != "V":
            feats.add("*ptcp.fut+noun")
    return feats


def ru_features(text: str) -> set[str]:
    from .translator import _morph
    m, feats = _morph(), set()
    low = text.lower()
    toks = re.findall(r"[а-яё]+(?:-[а-яё]+)?", low)
    tokset = set(toks)
    for f, ws in RU_WORDS.items():
        if tokset & ws or any(" " in w and w in low for w in ws):
            feats.add(f)
    if "?" in text:
        feats.add("question")
    lemmas = set()
    for t in toks:
        p = m.parse(t)[0]
        lemmas.add(p.normal_form)
        tag = p.tag
        if tag.POS == "VERB":
            if tag.tense == "futr" and tag.aspect == "perf":
                feats.add("future")
            if tag.tense == "past":
                feats.add("past")
                if tag.aspect == "impf":
                    feats.add("past_impf")
            if tag.mood == "impr":
                feats.add("imperative")
            if t.endswith(("ся", "сь")) and tag.aspect == "impf" and tag.person == "3per":
                feats.add("passive")
        elif tag.POS in ("PRTF", "PRTS"):
            feats.add("participle")
            if tag.voice == "pssv":
                feats.add("passive")
        elif tag.POS == "GRND":
            feats.add("gerund")
        elif tag.POS == "NUMR" or t.isdigit():
            feats.add("numeral")
        elif tag.POS == "COMP":
            feats.add("compar")
    if {"будет", "будут", "буду", "будем", "будешь", "будете"} & tokset:
        feats.add("future")
    for f, ws in RU_WORDS.items():          # леммы: «собирался» → собираться и т. п.
        if lemmas & ws:
            feats.add(f)
    if "which" in feats and ({"future"} & feats or "будет" in low):
        feats.add("which_future")
    if "which" in feats:
        feats.add("which_subject")
    if re.search(r"\s—\s|\s–\s", text):
        feats.add("copula")
    if re.search(r"\bдо того,? как\b|\bпрежде чем\b|\bперед тем,? как\b", low):
        feats.add("before")
    if re.search(r"\bпосле того,? как\b|\bкак только\b", low):
        feats.add("after")
    if re.search(r"\bне\s+\w+я\b", low) and "gerund" in feats:
        feats.add("without_doing")
    return feats


# ------------------------------------------------------------------ подбор

def pick_sections(feats: set[str], direction: str, budget: int = 16000, limit: int = 6) -> list[dict]:
    """Параграфы, чьи признаки есть в тексте; больше совпадений — выше; общий объём ≤ budget знаков."""
    idx = 0 if direction == "kt-ru" else 1
    scored = []
    for key, trig in TOPICS.items():
        hit = trig[idx] & feats
        if hit and key in sections():          # составной признак (*…) точнее простого
            scored.append((-sum(2 if h.startswith("*") else 1 for h in hit), key))
    out, size = [], 0
    for _, key in sorted(scored, key=lambda x: (x[0], [int(p) for p in x[1].split(".")])):
        s = sections()[key]
        n = len(s["text"]) + len(s["title"])
        if size + n > budget and out:
            continue
        out.append(s)
        size += n
        if len(out) >= limit:
            break
    return out


def pick_corrections(ru_lemmas: frozenset | set = frozenset(), kt_lemmas: frozenset | set = frozenset(), limit: int = 15) -> list[str]:
    """Строки разбора ошибок, где есть слова текста (русские леммы исходника или крымскотатарские леммы)."""
    scored = []
    for c in corrections():
        hit = len(ru_lemmas & set(c["ru_lemmas"])) + 2 * len(kt_lemmas & set(c["kt_lemmas"]))
        if hit:
            scored.append((-hit, c["text"]))
    return [t for _, t in sorted(scored)[:limit]]


def format_sections(secs: list[dict]) -> str:
    return "\n\n".join(f"### § {s['num']}. {s['title']} (урок {s['lesson']})\n{s['text']}" for s in secs)
