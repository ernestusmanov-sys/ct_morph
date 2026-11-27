"""
Синтаксический разбор предложения по правилам школьной грамматики (Акъмоллаев 1989, учебники Меметова,
kt_core/grammar/syntax.md): деление на простые предложения (баш / таби джумле), их вид и средство связи,
члены предложения у каждого слова, тип предложения — в порядке раздела 17 («синтактик талильнинъ тертиби»).

Опора — морфология ct_morph (sentence.analyze_sentence: разбор каждого слова с учётом соседей). Правила, без
обучения: падеж и форма слова дают роль, порядок слов (определение — перед определяемым, сказуемое — в конце)
даёт связи. Часть речи имени, которой нет в словаре, угадывается по русскому переводу статьи (pymorphy).

  python -m ct_morph.syntax "Эгер ягъмур ягъса, биз эвде отурырмыз."

Ограничения: роль слова в именительном падеже без согласования (подлежащее или неоформленное дополнение) и
различие «косвенное дополнение / обстоятельство места» у дательного и исходного падежей решаются эвристикой —
в выдаче такие места помечены «?». Эталон — tests/test_syntax.py.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache

from .analyzer import NUMERALS, Analysis, default
from .sentence import Token, analyze_sentence

# ------------------------------------------------------------------ служебные слова

PERSONAL = {"мен": "1SG", "сен": "2SG", "о": "3", "биз": "1PL", "сиз": "2PL", "олар": "3PL"}
DEMONSTR = {"бу", "шу", "о", "ошу", "бойле", "шойле", "ойле", "шундай", "ондай", "бундай", "эр", "эр бир", "бир",
            "бутюн", "чокъ", "аз", "бир къач", "къач", "насыл", "анги", "озь"}
COORD = {"ве": "къошма", "эм": "къошма", "да": "къошма", "амма": "къаршылыкъ", "лякин": "къаршылыкъ", "факъат": "къаршылыкъ",
         "исе": "къаршылыкъ", "я": "айырыджы", "яхут": "айырыджы", "ёкъса": "айырыджы", "не": "инкяр"}
SUBORD = {"чюнки": "себеп", "эгер": "шарт", "ки": "тамамлайыджы", "санки": "ошатув", "гуя": "ошатув",
          "сайын": "вакъыт", "такъдирде": "шарт", "мадамки": "себеп"}   # мадамки — «раз уж» (27.11)
POSTP = {"ичюн": "макъсад алы / себеп", "иле": "тамамлайыджы", "нен": "тамамлайыджы", "киби": "тарз алы (ошатув)",
         "сонъ": "вакъыт алы", "сонъра": "вакъыт алы", "эвель": "вакъыт алы", "берли": "вакъыт алы",
         "бери": "вакъыт алы", "къадар": "микъдар-дередже алы", "акъкъында": "тамамлайыджы",
         "къаршы": "тамамлайыджы", "башкъа": "тамамлайыджы", "тарафындан": "тамамлайыджы", "ичинде": "ер алы",
         "огюнде": "ер алы", "артында": "ер алы", "янында": "ер алы", "устюнде": "ер алы", "алтында": "ер алы", "астында": "ер алы", "арасында": "ер алы",
         "ёлунен": "тарз алы", "себебинден": "себеп алы", "джеэттен": "ал", "джеэтинден": "ал", "нокътаи-назардан": "ал", "себеп": "себеп алы", "себептен": "себеп алы", "ерине": "ал (не ерине?)", "кельгенде": None}
# послелоги, которые бывают и полнозначными словами — послелог только после дательного (эвге догъру «к дому»;
# догъру — и «верный», и вводное «верно»), 27.11
POSTP_DAT = {"догъру": "ер алы (къайда? — истикъамет)", "таба": "ер алы (къайда? — истикъамет)",
             "бинаэн": "себеп алы (не эсасында?)", "коре": "тамамлайыджы (неге коре?)"}
# прилагательные-сказуемые при управляемом обороте (-гъанында эмин «уверен, что»; -мекке азыр «готов»), 27.11
PRED_ADJ = {"эмин", "разы", "мемнун", "азыр", "шубели", "мейиль", "къадир"}
# обращения во множественном числе: «Балалар, бу дерсимизге … киреджек экен» — при 3-м лице тоже обращение (27.11)
VOC_PL = {"бала", "дост", "аркъадаш", "къардаш", "талебе", "оджа", "эфенди", "ханым", "къыз", "огълан", "ватандаш",
          "миллетдаш", "къартбаба", "къартана", "яш", "балачыкъ"}
# имена места/времени, после которых голое имя — определение изафета (хасыр астында, тинтювлер вакътында), 27.11
RELN = {"аст", "уст", "ич", "ян", "огю", "огь", "арт", "ара", "тараф", "вакъыт", "девам", "сыра", "орта", "тюп",
        "кенар", "чет", "ал", "асты", "усть", "алт"}
# вежливое множественное при старшем: «Оджа кельдилер», «Агъа айттылар» — подлежащее в ед. ч. (27.11)
RESPECT = {"оджа", "агъа", "ана", "баба", "эфенди", "ходжа", "къартбаба", "къартана", "апте", "даи", "эмдже",
           "тизе", "эмир", "хан", "муаллим", "директор", "председатель", "оджапче"}
# слова меры между числительным и именем (сексен кубометр агъач, бир фильджан къаве) — определение, 27.11
MEASURE = {"кило", "килограмм", "грамм", "метр", "километр", "литр", "кубометр", "тонна", "гектар", "фильджан",
           "стакан", "чанакъ", "кесек", "парча", "тане", "къашыкъ", "чувал", "шише", "квадрат", "сантиметр"}
# послелоги при исходном (Акъмоллаев § послелоги; словарь: гъайры «кроме», ташкъары «вне, кроме»), 27.11
POSTP_ABL = {"гъайры", "ташкъары", "башкъа"}
SPEECH_LEMMAS = {"айтмакъ", "бильдирмек", "къайд этмек", "язмакъ", "сёйлемек", "демек", "хабер бермек", "анълатмакъ",
                 "эсапламакъ", "ишандырмакъ", "косьтермек"}
SUB_AFTER = {"сайын": ("вакъыт", "причастие + сайын"), "заман": ("вакъыт", "причастие + заман"),
             "заманда": ("вакъыт", "причастие + заманда"), "вакъытта": ("вакъыт", "причастие + вакъытта"),
             "такъдирде": ("шарт", "причастие + такъдирде"), "алда": ("ал", "причастие + алда"),
             "тарзда": ("ал", "причастие + тарзда")}
CLAUSE_START = {"санки": ("ошатув", "санки (главное первым)"), "гуя": ("ошатув", "гуя (главное первым)"),
                "чюнки": ("себеп", "союз чюнки")}
PARTICLES = {"да", "де", "биле", "тек", "ялынъыз", "даа", "иле", "энди", "мы", "ми", "ла", "дегиль", "къана", "тап"}   # тап — частица «аж» (КРУ 2017: къуванчындан тап секирди)
# «обязательно» (словарь: мытлакъ; корпус мытлакъа 1386), не имя; шай — «так» (словарь при ойле: диал. шай), 27.11
FIXED_ADV = {"мытлакъкъа", "мытлакъа", "мытлакъ", "шай", "олдукъча"}   # олдукъча — «довольно, весьма» (КРУ 2017)
INTRO_COMMA = {"иште"}                  # вводное только между запятыми (иште — и «вот», и «на работе»)
# модальные слова двух значений — вводные только в обособлении (догъру — и «верно», и «верный», и «к, в сторону»;
# керчек — «правда» и «настоящий»; итимал — «вероятно» и «вероятность»): Саттарова 2016, Гаркавец 1989. 27.11
INTRO_COMMA |= {"догъру", "керчек", "асыл", "аксине", "терсине", "итимал", "ихтимал", "лячаре"}
INTRO_KI = {"языкъ", "афсус", "табий", "эльбет", "хайыр"}     # «Языкъ ки, …» — вводное, не придаточное
INTRO_PAIRS = {("олмалы", "ки"), ("не", "ичюндир"), ("умумен", "алгъанда"), ("бир", "сёзнен"), ("меним", "фикиримдже"), ("шубесиз", "ки"),
               ("тилинен", "айткъанда"), ("сёзнен", "айткъанда"), ("башкъа", "сёзнен"), ("умумий", "алгъанда"),
               ("зан", "этсем"), ("зан", "этсенъ")}
COMPOUND_V = {"этмек", "этильмек", "олунмакъ", "эттирмек"}   # иштирак эткен, тасвир этильген, къайд олунмай
TITLES = {"эфенди", "агъа", "ханым", "бей", "оджа", "къартана", "къартбаба", "апте", "эмдже", "даиси", "акъай"}
SPEECH_VERB = r"(?:деп|деди|дедилер|дей|дейлер|деген|дегенде|дер|деймен|дейим|сорады|джевап берди)"
INTRO = {"затен", "бельким", "беким", "аджеба", "аджеп", "билякис", "шойлеликнен", "учюнджиден", "бесбелли", "керчектен",
         "догърусы", "мегер",            # модальные слова (Саттарова 2016 по Гаркавцу, Меметову, Усеинову), 27.11
         "эбет", "бельки", "белки", "шубесиз", "акъикъатен", "демек", "хуляса", "гъалиба", "мейиль", "яни",
         "эльбет", "эльбетте", "махсус", "къысмен", "умумен", "биринджиден", "экинджиден", "нийает", "аслында",
         "бойлеликнен", "бойлеликле", "бойледже", "нетиджеде", "билесинъизми", "билесинъми", "коресинъизми",
         "меселя", "ниает", "акъикъатта", "умумиетле"}
PRED_WORDS = {"бар", "ёкъ", "керек", "дегиль", "мумкюн", "лязим", "вар"}
TIME_RU = {"сегодня", "завтра", "вчера", "сейчас", "теперь", "потом", "рано", "поздно", "всегда", "никогда",
           "утро", "утром", "вечер", "вечером", "ночь", "ночью", "день", "днём", "давно", "скоро", "время", "год",
           "весна", "весной", "лето", "летом", "осень", "осенью", "зима", "зимой", "неделя", "месяц", "час",
           "минута", "прежде", "раньше", "позже", "затем", "иногда", "часто", "опять", "снова", "уже", "пока",
           "послезавтра", "позавчера", "полдень", "рассвет", "сначала", "навсегда"}
PLACE_RU = {"дом", "школа", "город", "село", "деревня", "улица", "поле", "лес", "море", "гора", "река", "сад",
            "двор", "комната", "базар", "рынок", "место", "страна", "край", "крым", "родина", "мир", "земля",
            "дорога", "путь", "берег", "огород", "степь", "долина", "квартира", "магазин", "клуб", "институт",
            "университет", "класс", "библиотека", "больница", "работа", "вокзал", "станция", "аул", "колхоз",
            "посёлок", "площадь", "сторона", "дверь", "окно", "стол", "небо", "вода", "кухня", "двор", "лагерь",
            "заграница", "москва", "ташкент", "столица", "озеро", "остров", "мечеть", "театр", "завод", "фабрика"}
PLACE_ADV = {"мында", "анда", "шунда", "бунда", "онда", "мындан", "андан", "шундан", "бундан", "ондан", "мунда",
             "бурада", "ораларда", "шурада", "ичери", "тышары", "ашагъы", "юкъары", "ялда"}
MOTION = {"бармакъ", "вармакъ", "кельмек", "кетмек", "къайтмакъ", "чыкъмакъ", "кирмек", "учмакъ", "юрмек",
          "топланмакъ", "кочмек", "ашыкъмакъ", "етмек", "чапмакъ", "тюшмек", "минмек", "атылмакъ", "йыгъылмакъ",
          "ёнельмек", "косьтерильмек", "къачмакъ", "келип", "чекильмек", "сокъулмакъ", "ерлешмек", "ёл алмакъ",
          "ёлламакъ", "алып бармакъ", "алып кельмек", "отурмакъ", "бакъмакъ"}
# падеж → роль (вопрос в скобках — как в учебнике)
FINITE = {"PST", "PRS", "AOR", "AOR.NEG", "AOR.1SG", "AOR.NEG.1SG", "AOR.NEG.1PL", "FUT.1SG", "FUT.2SG",
          "NECESS", "EVID", "PROG", "OPT", "OPT.PST", "COND.PST", "HORT.1SG", "HORT.1PL", "HORT.1SG.EMPH",
          "IMP.3", "IMP.2PL", "IMP.2SG.EMPH", "IMP.2PL.EMPH", "IMPOS.AOR.NEG", "IMPOS.AOR.NEG.1SG",
          "IMPOS.AOR.NEG.1PL", "1SG", "2SG", "1PL", "2PL", "3PL", "PTCL.DIR"}
CASES = {"GEN", "ACC", "DAT", "LOC", "ABL", "INS", "EQU", "MANNER", "TERM", "FOR", "DISTR"}

ROLE_RU = {"муптеда": "подлежащее", "хабер": "сказуемое", "айырыджы": "определение",
           "тамамлайыджы": "дополнение", "ал": "обстоятельство", "хитап": "обращение",
           "кириш сёз": "вводное слово", "багълайыджы": "союз", "ярдымджы": "служебное слово"}


@lru_cache(maxsize=1)
def _pos_map() -> dict:
    """Часть речи статьи лексикона (build/build_pos.py → data/pos.json)."""
    from .analyzer import DATA
    p = DATA / "pos.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else {}


@lru_cache(maxsize=1)
def _ru():
    import pymorphy3
    return pymorphy3.MorphAnalyzer()


def _gloss_pos(gloss: str | None) -> tuple[str, str]:
    """Часть речи имени по первому слову русского перевода статьи; второе — нормальная форма этого слова."""
    if not gloss:
        return "NOUN", ""
    pos, p = "NOUN", None
    for sense in gloss.lower().split(";")[:3]:
        if sense.strip().startswith("="):               # «= тюневин (диал.)» — отсылка, не перевод (дюнь, 26.11)
            continue
        w = re.findall(r"[а-яё]+", sense)
        w = [x for x in w if x not in ("диал", "устар", "разг", "перен", "книжн", "местоимение", "знач", "к")]
        if not w:
            continue
        ps = _ru().parse(w[0])
        p = next((x for x in ps if x.tag.POS in ("ADJF", "ADJS") and x.score >= 0.1), ps[0])
        pos = str(p.tag.POS)
        if pos in ("ADJF", "ADJS") and len(w) > 1 and _ru().parse(w[1])[0].tag.POS == "NOUN":
            pos, p = "NOUN", _ru().parse(w[1])[0]       # «младший брат» — существительное
        if pos not in ("INTJ", "CONJ", "PRCL", "PREP", "NPRO", "None"):
            break                                       # «эй (возглас…); дом» — берём значимый смысл
    if p is None:
        return "NOUN", ""
    return ({"ADJF": "ADJ", "ADJS": "ADJ", "PRTF": "ADJ", "COMP": "ADJ", "ADVB": "ADV", "PRED": "ADV",
             "NPRO": "PRON", "CONJ": "CONJ", "PRCL": "PRCL", "INTJ": "INTJ", "PREP": "POSTP",
             "NUMR": "NUM"}.get(pos, "NOUN"), p.normal_form)


# ------------------------------------------------------------------ слово

@dataclass
class Word:
    i: int
    text: str
    a: Analysis | None
    comma: bool = False            # после слова запятая
    dash: bool = False             # после слова тире (Данияр — кедерли)
    pos: str = "NOUN"
    form: str = ""                 # finite / ptcp / cvb / cond / inf / vn / aux / ""
    case: str | None = None
    person: str | None = None
    ru_head: str = ""
    role: str | None = None
    detail: str = ""               # «прямое», «места», «времени» …
    head: int | None = None        # к какому слову относится (определение → определяемое, служебное → имя)
    unsure: bool = False

    @property
    def glosses(self) -> list[str]:
        return [s.gloss for s in self.a.segments[1:]] if self.a else []

    @property
    def lemma(self) -> str:
        return (self.a.lemma or self.text) if self.a else self.text

    def role_text(self) -> str:
        if not self.role:
            return "—"
        r = self.role + (f" ({self.detail})" if self.detail else "")
        return r + (" ?" if self.unsure else "")


def _classify(w: Word, pair_ne: bool = False) -> None:
    a, low = w.a, w.text.lower()
    if low in FIXED_ADV:
        w.pos, w.case, w.ru_head = "ADV", None, ""
        return
    if low == "не" and not pair_ne:
        w.pos, w.case = "PRON", None
        return
    if low in PLACE_ADV or (_pos_map().get(low) == "ADV" and a is not None and a.lemma != low and a.cat != "V"):
        w.pos, w.case, w.ru_head = "ADV", None, ("здесь" if low in PLACE_ADV else "")
        w.place_adv = low in PLACE_ADV                  # type: ignore[attr-defined]
        return
    gl = [g for g in w.glosses if g not in ("NEG", "REFL", "RECP", "CAUS", "PASS", "ABIL", "Q", "IMPOS")]
    w.case = None if gl[-1:] == ["KI"] else next((g for g in reversed(gl) if g in CASES), None)
    if gl and gl[-1].startswith("COP"):
        w.person = {"COP.1SG": "1SG", "COP.2SG": "2SG", "COP.1PL": "1PL", "COP.2PL": "2PL"}.get(gl[-1], "3")
    if low in INTRO:
        w.pos = "INTRO"
    elif low in COORD or low in SUBORD:
        w.pos = "CONJ"
    elif low in POSTP and w.case is None:
        w.pos = "POSTP"
    elif low in PARTICLES and len(w.glosses) == 0:
        w.pos = "PRCL"
    elif a is None:
        w.pos = "NOUN"
    elif a.segments and a.segments[0].gloss == "AUX":
        w.pos, w.form = "VERB", "aux"
        # лицо у связки: эдим, эдик, эдилер (окъуй эдим — подлежащее мен), 27.11
        w.person = next((g for g in reversed(gl) if g in ("1SG", "2SG", "1PL", "2PL", "3PL")), None)
    elif a.cat == "V" or any(g in ("VBZ", "VBZ.BECOME") for g in gl):   # ясакъладылар = ясакъ-ла-ды-лар (27.11)
        w.pos = "VERB"                  # шекилленген: имя + -лен (глагол) + -ген — причастие, не имя (27.11)
        if len(gl) >= 2 and gl[-1] == "PL" and gl[-2] in FINITE:
            gl = gl[:-1] + ["3PL"]      # оламазлар, кельмезлер: спрягаемая форма 3 л. мн. ч., не причастие
        last = gl[-1] if gl else ""
        if any(g.startswith("CVB") for g in gl[-1:]):
            w.form = "cvb"
        elif "COND" in gl:
            w.form = "cond"
        elif last in ("INF", "INF.FOR", "INF.DAT") or (w.case and "INF" in gl):
            w.form = "inf"
        elif "VN" in gl:
            w.form = "vn"
        elif w.case or any(g.startswith("POSS") for g in gl) or last in ("PTCP.PST", "FUT", "AGENT.V") or \
                (last in ("AOR", "AOR.NEG") and False):
            w.form = "ptcp"
        elif last in FINITE or last.startswith("COP") or last.startswith("IMP") or last == "":
            w.form = "finite"
            w.person = next((g for g in reversed(gl) if g in ("1SG", "2SG", "1PL", "2PL", "3PL")), None) or \
                ({"COP.1SG": "1SG", "COP.2SG": "2SG", "COP.1PL": "1PL", "COP.2PL": "2PL"}.get(last) or
                 ("1SG" if last.endswith("1SG") else "1PL" if last.endswith("1PL") else
                  "2PL" if last.startswith("IMP.2PL") else "2SG" if last == "" or last.startswith("IMP.2SG")
                  else "3"))
        else:
            w.form = "ptcp"
    elif (a.lemma or "") in PERSONAL or (a.segments and a.segments[0].gloss == "PRON"):
        w.pos = "PRON"
    elif (a.lemma or "") in NUMERALS:
        w.pos = "NUM"
    elif (not a.root_gloss or "незнаком" in a.root_gloss) and re.search(r"(ик|ий|аль|ель)$", low) and len(low) > 6 and not w.glosses:
        w.pos = "ADJ"                   # этимологик, фонетик, генераль — заимствованное прилагательное без перевода
    else:
        w.pos, w.ru_head = _gloss_pos(a.root_gloss)
        known = _pos_map().get(a.lemma or "")
        if known and known not in ("VERB", "IDEO"):
            w.pos = {"INTJ": "INTJ"}.get(known, known)
        if w.pos in ("CONJ", "PRCL", "POSTP") and w.glosses:
            w.pos = "NOUN"
    if not w.ru_head and a is not None:
        w.ru_head = _gloss_pos(a.root_gloss)[1]


def _adj_sense(a: Analysis | None) -> bool:
    if a is None or not a.root_gloss:
        return False
    senses = [re.findall(r"[а-яё]+", x) for x in a.root_gloss.lower().split(";")[:3]]
    heads = {x[0][:4] for x in senses if x}
    for ws in senses:
        if len(ws) == 1 and _ru().parse(ws[0])[0].tag.POS == "ADJF" and                 not any(h == ws[0][:4] for h in heads - {ws[0][:4]}) and                 sum(1 for x in senses if x and x[0][:4] == ws[0][:4]) == 1:
            return True                 # «машина; машинный» — относительное от того же слова, не в счёт
    return False


def _nominal(w: Word) -> bool:
    return w.pos in ("NOUN", "PRON", "ADJ", "NUM") or (w.pos == "VERB" and w.form in ("ptcp", "vn", "inf"))


def _any_adj(a: Analysis | None) -> bool:
    """Есть ли у слова значение прилагательного (в любом толковании): сувукъ «холод; холодный» (27.11)."""
    if a is None or not a.root_gloss:
        return False
    for sense in a.root_gloss.lower().split(";")[:4]:
        ws = re.findall(r"[а-яё]+", sense)
        if ws and _ru().parse(ws[0])[0].tag.POS == "ADJF":
            return True
    return False


def _modifier(w: Word, nxt: Word | None) -> bool:
    """Слово — определение к следующему (стоит перед определяемым, без падежа, или в родительном)."""
    if nxt is None or w.comma or not _nominal(nxt) or nxt.pos == "PRON" and nxt.lemma in PERSONAL:
        return False
    if w.text.lower() in DEMONSTR and (nxt.text.lower() in DEMONSTR or nxt.pos == "PRON" and nxt.lemma not in ("шей", "нерсе", "кимсе", "кими")) and \
            not ((w.text.lower(), nxt.text.lower()) in (("бир", "къач"), ("бир", "нече"), ("бир", "чокъ"), ("эр", "бир"), ("эр", "кес"))):
        return False                    # «о бу суальге», «о озюни»: о — «он», не «тот» (27.11)
    # голое имя перед прилагательным не определяет его: «бу джесюр къадын кучюк огълуны алып» — къадын подлежащее
    # (имя-материал перед прилагательным — алтын, демир — редкость; разбор 300 предложений, 27.11)
    if w.pos == "NOUN" and w.case is None and not w.glosses and nxt.pos == "ADJ":
        return False
    if w.case == "GEN":
        return True
    if "PL" in w.glosses and w.pos in ("ADJ", "NOUN"):
        return False                    # яшлар халкъымызнынъ …: множественное не бывает определением (27.11)
    if w.case is not None or w.person:
        return False
    if w.glosses[-1:] == ["KI"]:
        return True                     # звеносындаки самолётлар — -даки после принадлежности (27.11)
    if any(g.startswith("POSS") for g in w.glosses) and w.pos != "VERB":
        return False
    if w.pos == "ADJ" or w.pos == "NUM":
        return True
    if w.pos == "ADV" and w.a is not None and (w.a.root_gloss or "").startswith("по ") and nxt.pos == "NOUN":
        return True                     # бирер саифе — разделительное числительное
    nxt_n = nxt.pos == "NOUN" or (nxt.pos == "VERB" and nxt.form == "vn")   # керчек ынтылувлары (27.11)
    if w.pos == "NOUN" and nxt_n and not w.glosses and _adj_sense(w.a):
        return True                     # сыджакъ мемлекетлер: «жара; жаркий» — второе значение прилагательное
    if w.text.lower() in DEMONSTR and not w.glosses:
        return True
    if w.pos == "VERB" and w.form == "ptcp" and not w.glosses[-1:] == ["VN"]:
        return True
    if w.pos == "NOUN" and nxt_n and any(g.startswith("POSS.3") for g in nxt.glosses):
        return True                     # таш копюр-ю, мектеп оджа-сы: изафет без родительного
    if w.pos == "NOUN" and any(g in ("ADJ.HAVING", "ADJ.WITHOUT", "ADJ.REL", "KI") for g in w.glosses):
        return True
    if w.pos == "NOUN" and nxt_n and not w.glosses and (w.lemma or "").endswith(("сыз", "сиз", "суз", "сюз")):
        return True                     # маниасыз пара — словарное прилагательное на -сыз (27.11)
    return False


# ------------------------------------------------------------------ простое предложение

@dataclass
class Clause:
    words: list[Word]
    kind: str = "баш"              # баш / таби
    sub_type: str = ""             # вид таби джумле: шарт, вакъыт, себеп …
    link: str = ""                 # средство связи
    coord: str = ""                # вид сочинительной связи с предыдущим
    predicate: list[int] = field(default_factory=list)
    subject: int | None = None
    notes: list[str] = field(default_factory=list)
    speech: bool = False           # часть прямой речи (кочюрильме лаф)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


def _predicate_of(ws: list[Word]) -> list[int]:
    """Индексы слов сказуемого: последний спрягаемый глагол (+ эди/экен), либо подчинительная форма, либо именное."""
    core = [w for w in ws if w.pos not in ("PRCL", "CONJ", "INTRO") or w.lemma in PRED_WORDS]
    for k in range(len(core) - 1, -1, -1):
        w = core[k]
        if w.form == "aux" and k:
            return [core[k - 1].i, w.i]
        if w.pos == "VERB" and w.form in ("finite", "cond"):
            if not w.glosses and k < len(core) - 1:
                continue                # голая основа внутри (повелительное «режь» и т. п.) — скорее омоним
            nxt = core[k + 1] if k + 1 < len(core) else None
            return [w.i] + ([nxt.i] if nxt and nxt.form == "aux" else [])
    for k, w in reversed(list(enumerate(core))):
        if w.person or w.lemma in PRED_WORDS:
            pv = core[k - 1] if k else None
            if w.text.lower() == "дегиль" and pv is not None and pv.case is None and not pv.comma and \
                    pv.pos in ("ADJ", "NOUN") and k == len(core) - 1 and \
                    any(x.case is None and _nominal(x) for x in core[:k - 1]):
                return [pv.i, w.i]     # зияретлери ресмий дегиль — именное сказуемое с отрицанием (27.11)
            return [w.i]
    dash = next((k for k, w in enumerate(core) if w.dash), None)
    if dash is not None and dash + 1 < len(core):
        return [core[-1].i]            # Данияр — кедерли: именное сказуемое после тире
    if len(core) > 1 and (core[-1].text.lower() in SUB_AFTER or core[-1].pos == "POSTP") and             core[-2].form in ("ptcp", "inf", "vn"):
        return [core[-2].i]
    if len(core) > 1 and core[-1].pos == "ADJ" and core[-1].case is None and \
            ("PL" in core[-1].glosses or core[-1].lemma in PRED_ADJ) and \
            any(w.pos == "VERB" and w.form in ("ptcp", "vn") and w.case for w in core[:-1]):
        return [core[-1].i]            # … пекитеджегинде эминлер — «уверены, что …»: сказуемое-прилагательное (27.11)
    for w in reversed(core):           # таби: причастие с падежом (кельгенде, кельгени ичюн)
        if w.pos == "VERB" and w.form in ("ptcp", "inf") and w.case:
            return [w.i]
    if core and core[-1].form == "ptcp" and core[-1].glosses[-1:] == ["PTCP.PST"]:
        return [core[-1].i]            # -гъан/-ген в конце — прошедшее (баарь кельген)
    if core and _nominal(core[-1]) and core[-1].case is None:
        return [core[-1].i]            # именное сказуемое без связки: Бу эв буюк.
    # наречие-признак в конце безглагольной части после имени в именительном: Бу иш къыйын. (27.11)
    if len(core) > 1 and core[-1].pos == "ADV" and core[-1].case is None and             not any(w.pos == "VERB" for w in core) and core[-2].pos in ("NOUN", "PRON") and core[-2].case is None:
        return [core[-1].i]
    return []


SUB_BY_CASE = {"LOC": ("вакъыт", "причастие + -да/-де"), "ABL": ("себеп", "причастие + -дан/-ден"),
               "TERM": ("вакъыт", "-гъандже/-гендже"), "DAT": ("вакъыт", "причастие + -гъа къадар"),
               "INS": ("вакъыт", "причастие + -нен"), "ACC": ("тамамлайыджы", "причастие в винительном"),
               "FOR": ("себеп", "причастие + ичюн")}


def _split(words: list[Word]) -> list[Clause]:
    """Деление на простые предложения по союзам, запятым и подчинительным формам сказуемого."""
    clauses: list[Clause] = []
    cur: list[Word] = []
    pending_coord = ""

    def has_pred(ws: list[Word]) -> bool:  # noqa: E306
        if ws and ws[-1].form == "ptcp" and not ws[-1].case and not ws[-1].glosses[-1:] != ["PTCP.PST"]                 and ws[-1].comma:
            return True                 # баарь кельген, къырлар ешерген эди: -ген как сказуемое
        return any(w.pos == "VERB" and w.form in ("finite", "cond", "aux") or w.person or
                   (w.lemma in PRED_WORDS and not (w.pos == "PRCL" and w.text.lower() == "дегиль")) for w in ws)

    def close(coord_next: str = ""):
        nonlocal cur, pending_coord
        if cur:
            clauses.append(Clause(cur, coord=pending_coord))
            pending_coord = coord_next
        cur = []

    def close_sub():
        """Закрыть придаточное-оборот; если перед ним через запятую стоит своё подлежащее главной части
        (Айдер Меджитов ве пионер Асан, ерге къаранлыкъ тюшкен сонъ, койге кирдилер), перенести его вперёд (27.11)."""
        nonlocal cur
        p = next((i for i, x in enumerate(cur[:-2]) if x.comma), None)
        carry = []
        if p is not None:
            pre, post = cur[:p + 1], cur[p + 1:]

            def nomn(ws):
                return any(x.case is None and x.pos in ("NOUN", "PRON") and x.glosses[-1:] != ["KI"] and
                           x.text.lower() not in DEMONSTR for x in ws)
            if any(_nominal(x) for x in pre) and nomn(post[:-2]) and not has_pred(pre) and \
                    not any(x.pos == "VERB" for x in pre) and \
                    not any(x.pos in ("CONJ", "INTRO") and x.text.lower() not in ("ве", "иле") for x in pre):
                carry, cur = pre, post
        close()
        cur = carry

    in_list = False                            # после «обобщающее слово:» — перечень, границ частей нет
    for k, w in enumerate(words):
        low = w.text.lower()
        nxt = words[k + 1] if k + 1 < len(words) else None
        if in_list:
            cur.append(w)
            continue
        if low in COORD and w.pos == "CONJ" and has_pred(cur) and nxt is not None:
            if low in ("да", "исе"):          # энклитики: «о да кельди» — не союз между предложениями
                cur.append(w)
                if low == "да" and k and words[k - 1].form == "cond":
                    close()                    # -са да: уступительное
                continue
            # «левхасы айдынлана, конкретлеше ве … мухкем олгъаныны коремиз»: слева голая форма -а/-е без лица, справа
            # причастие в винительном — однородные члены изъяснительного оборота, не тизме (27.11)
            left = words[k - 1] if k else None
            if low == "ве" and left is not None and left.pos == "VERB" and left.glosses[-1:] == ["PRS"] and \
                    any(x.pos == "VERB" and x.form == "ptcp" and x.case == "ACC" for x in words[k + 1:]):
                cur.append(w)
                continue
            close(COORD[low])
            cur.append(w)
            continue
        if low in CLAUSE_START and cur:
            close()
        cur.append(w)
        if nxt is None:
            break
        if low == "ки" and w.pos != "INTRO":
            close()
            continue
        if low in SUB_AFTER and k and words[k - 1].form == "ptcp":
            close()
            continue
        if w.pos == "VERB" and re.fullmatch(r"\w+-\w+(маз|мез)", low) and w.comma:
            close()
            continue
        sub_form = w.pos == "VERB" and (w.form == "cond" or (w.form == "ptcp" and w.case in SUB_BY_CASE and
                                                           (w.comma or nxt.pos == "POSTP")))
        own_subj = any(x.case is None and x.pos in ("NOUN", "PRON") and not x.glosses[-1:] == ["KI"]
                       for x in cur[:-1])
        if w.form == "cvb" and w.comma and own_subj and nxt.pos != "CONJ":
            # Акъмоллаев § 49: оборот без своего подлежащего — простое обособление (не часть сложного);
            # своё подлежащее у оборота есть, только если и у следующей части оно своё (27.11)
            if _subject_ahead(words, k + 1) or low == "деп":
                close_sub()                    # «… келиширмиз деп,» — у части своё спрягаемое сказуемое
            continue
        if sub_form and nxt.text.lower() not in ("да", "де", "биле"):
            if nxt.pos == "POSTP":
                continue                       # кельгени ичюн — закрыть после послелога
            close_sub()
        elif w.pos == "POSTP" and k and words[k - 1].form == "ptcp" and (w.comma or True) and \
                any(x.form == "ptcp" for x in cur[-2:]):
            close_sub()
        elif w.pos == "PRCL" and low in ("да", "де") and k and words[k - 1].form == "cond":
            close()                            # -са да: уступительное
        elif w.comma and low == "дегиль" and any(x.text.lower() in ("факъат", "тек", "ялынъыз", "ялныз")
                                                  for x in cur):
            w.pos = "PRCL"                     # «факъат … дегиль, … де» — «не только …, но и» (однородные)
        elif getattr(w, "colon", False) and not any(
                x.pos == "VERB" and x.form in ("finite", "cond") or x.person for x in words[k + 1:]):
            w.list_colon = True                # type: ignore[attr-defined]  # булардыр: А, Б, В — обобщающее + ряд
            in_list = True
        elif w.comma and has_pred(cur) and nxt.pos != "CONJ" and not _attr_series(words, k):
            close("")
    close()
    return clauses


def _attr_series(words: list[Word], k: int) -> bool:
    """«Чалышкъан, окъугъан, бильги алгъан яшлар …»: голое причастие с запятой, за которым ряд продолжается и
    кончается причастием прямо перед именем — однородные определения, не граница частей (27.11)."""
    w = words[k]
    if not (w.pos == "VERB" and w.form == "ptcp" and not w.case and w.glosses[-1:] in (["PTCP.PST"], ["FUT"])):
        return False
    for j in range(k + 1, min(len(words) - 1, k + 8)):
        x = words[j]
        if x.pos == "VERB" and x.form in ("finite", "cond", "aux"):
            return False
        if x.pos == "VERB" and x.form == "ptcp" and not x.case and not x.comma:
            nx = words[j + 1]
            return nx.pos in ("NOUN", "ADJ") and not nx.comma or nx.pos == "NOUN"
    return False


def _subject_ahead(words: list[Word], start: int) -> bool:
    """У следующей части своё подлежащее: её первое имя-«голова» (после определений, наречий, служебных) стоит в
    именительном, не перед самым глаголом (там это неоформленное дополнение: мана ташый) и не определение изафета
    (бурун астындан). Иначе подлежащее общее — оборот лишь обособлен (Акъмоллаев § 49)."""
    for k in range(start, len(words)):
        x = words[k]
        nx = words[k + 1] if k + 1 < len(words) else None
        low = x.text.lower()
        if getattr(x, "quoted", False):
            continue                           # «яз чиллеси, къыш чиллеси башланды» киби — цитата
        if x.pos in ("INTRO", "CONJ", "PRCL") or low in DEMONSTR or x.pos in ("ADJ", "NUM", "ADV") or                 x.case == "GEN" or (x.pos == "VERB" and x.form == "ptcp" and not x.case):
            if x.comma and x.pos not in ("INTRO", "CONJ", "PRCL"):
                return False
            continue
        if x.case is None and x.pos in ("NOUN", "PRON") and not x.glosses[-1:] == ["KI"]:
            if x.comma or nx is None:
                return False
            if nx.a is not None and nx.a.lemma in COMPOUND_V:
                continue                       # икяе этильген — часть составного глагола
            if x.pos == "PRON":
                return True                    # мен келирим — местоимение в именительном всегда подлежащее
            if nx.case and any(g.startswith("POSS") for g in nx.glosses):
                continue                       # изафет: бурун астындан
            if "PL" in x.glosses or any(g.startswith("POSS") for g in x.glosses):
                return True                    # булутлар, суву: неоформленное дополнение — голое ед. число
            if nx.pos == "VERB" and not nx.case and nx.form in ("finite", "cvb", "cond"):
                return False                   # мана ташый — дополнение без падежа
            if nx.text.lower() in ("ве", "я", "яхут", "иле"):
                for after in words[k + 2:k + 5]:   # чамур ве сазлыкъларгъа, маиети ве образлылыкъ кучюни
                    if after.case:
                        return False           # однородные с падежом в конце — дополнение
                    if after.pos == "VERB" or after.comma:
                        break
            return True
        return False
    return False


CORREL_Q = {"ким", "не", "насыл", "къайда", "къайсы", "анги", "нереде", "къач"}
CORREL = [("къадар", ("микъдар-дередже", "не къадар … -са, о къадар")), ("вакъыт", ("вакъыт", "не вакъыт … -са, о вакъыт")),
          ("якъ", ("ер", "не якъкъа … -са, о якъкъа")), ("ер", ("ер", "не ерге … -са, о ерде")),
          ("ойле", ("айырыджы", "насыл … -са, ойле")), ("шундай", ("айырыджы", "насыл … -са, шундай")),
          ("онынъ", ("айырыджы", "кимнинъ … -са, онынъ")), ("шунынъ", ("айырыджы", "кимнинъ … -са, шунынъ"))]


def _correlative(c: Clause, main: Clause | None) -> tuple[str, str] | None:
    ws = c.words
    dep = next((k for k, w in enumerate(ws) if w.text.lower() == "деп"), None)
    if dep is not None:
        ws = ws[dep + 1:]                      # «… насыл сёз чешити, деп сорасанъыз»: вопрос — чужая речь
    if main is None or not any(w.lemma in CORREL_Q or w.text.lower() in CORREL_Q for w in ws):
        return None
    for w in main.words[:4]:
        low = w.text.lower()
        for key, res in CORREL:
            if low.startswith(key) or (key in ("вакъыт", "якъ", "ер", "къадар") and low.startswith(("о ", "шу "))):
                return res
        if w.lemma in ("о", "шу", "бу") or low in ("шу", "о", "шуны", "оны", "онъа", "шуна", "ондан", "шундан"):
            if w.case == "ACC" or low in ("шуны", "оны"):
                return ("тамамлайыджы", "не … -са, шуны")
            if w.case in ("DAT", "ABL", "INS"):
                return ("тамамлайыджы", "кимге … -са, онъа")
            nx = main.words[main.words.index(w) + 1] if main.words.index(w) + 1 < len(main.words) else None
            if nx is not None and nx.text.lower() in ("къадар", "дередже"):
                return ("микъдар-дередже", "не къадар … -са, о къадар")
            if nx is not None and nx.lemma in ("вакъыт", "заман"):
                return ("вакъыт", "не вакъыт … -са, о вакъыт")
            if nx is not None and nx.lemma in ("ер", "якъ", "тараф"):
                return ("ер", "не ерге … -са, о ерде")
            return ("муптеда", "ким … -са, о")
    return None


def _ki_type(c: Clause, nxt: Clause | None = None) -> tuple[str, str]:
    """Вид придаточного с «ки» по главному (Акъмоллаев § 48, kt_core/grammar/syntax.md 15.2): ойле (бир) — тарз-арекет,
    о/шу къадар, шу дередже — микъдар-дередже, местоимение-сказуемое (шунда, шудыр) — хабер, «шусы да бар» — муптеда,
    иначе — тамамлайыджы."""
    lows = [w.text.lower() for w in c.words]
    body = lows[:-1]                                   # без «ки»
    for k, w in enumerate(body):
        nx = body[k + 1] if k + 1 < len(body) else ""
        if w in ("о", "шу", "бу") and nx in ("къадар", "дередже") or w in ("шу-къадар", "о-къадар"):
            return "микъдар-дередже", "о къадар … ки"
        if w in ("ойле", "шойле", "бойле"):
            return "тарз-арекет", "ойле … ки"
    if body and body[-1] in ("шунда", "шудыр", "бунда", "будыр", "шу", "шойле", "ошу"):
        return "хабер", "местоимение-сказуемое + ки"
    if "шусы" in body or "шусы-да" in body:
        return "муптеда", "шусы да бар ки"
    head = c.words[-2] if len(c.words) > 1 else None
    if nxt is not None and head is not None and head.pos in ("NOUN", "ADJ") and \
            nxt.words[0].text.lower() in ("о", "олар", "мында", "онда", "анда", "онынъ", "оларнынъ", "оны", "буларны",
                                          "олардан", "онъа", "бу"):
        return "айырыджы", "имя + ки, в придаточном местоимение"
    return "тамамлайыджы", "союз ки (главное первым)"


def _sub_type(c: Clause, nxt: Clause | None) -> None:
    ws = c.words
    if c.kind == "таби" and (c.link.endswith("ки") or "+ ки" in c.link or "… ки" in c.link or
                             c.link.startswith(("союз ки", "имя + ки", "местоимение-сказуемое + ки"))):
        if not any(w.form == "cond" or getattr(w, "when", False) for w in ws if w.i in c.predicate):
            return                             # вид задан союзом ки (кроме -са да / -ыр экен внутри)
        c.ki_saved = (c.sub_type, c.link)      # type: ignore[attr-defined]  # перейдёт к следующей главной части
    first = ws[0].text.lower()
    pred = [w for w in ws if w.i in c.predicate]
    p = next((w for w in reversed(pred) if w.form != "aux"), None)
    last = ws[-1].text.lower()
    if nxt is not None and any(getattr(w, "when", False) for w in ws if w.i in c.predicate):
        c.kind, c.sub_type, c.link = "таби", "вакъыт", "-ыр экен(де) (пока)"
    elif p is not None and re.fullmatch(r"\w+-\w+(маз|мез)", p.text.lower()) and nxt is not None:
        c.kind, c.sub_type, c.link = "таби", "вакъыт", "-ыр-…-маз (сразу после)"
    elif p is not None and p.form == "finite" and "Q" in p.glosses and nxt is not None and ws[-1].comma and             p.person in (None, "3", "3PL") and len(ws) > 1:
        c.kind, c.sub_type, c.link = "таби", "вакъыт", "частица -мы/-ми"
    elif first in CLAUSE_START:
        c.kind = "таби"
        c.sub_type, c.link = CLAUSE_START[first]
    elif last in SUB_AFTER and len(ws) > 1 and ws[-2].form == "ptcp":
        c.kind = "таби"
        c.sub_type, c.link = SUB_AFTER[last]
        c.predicate = [ws[-2].i]
    elif last == "ки" and nxt is not None:
        nxt.kind, nxt.sub_type, nxt.link = "таби", *_ki_type(c, nxt)
        if nxt.sub_type == "хабер" and len(ws) > 1:
            c.predicate = [ws[-2].i]           # меселе шунда ки: местоимение — сказуемое главного
    elif p is not None and p.form == "cond":
        conc = ws[-1].text.lower() in ("да", "де") or (len(ws) > 1 and ws[-1].text.lower() == "биле")
        c.kind = "таби"
        c.sub_type = "къаршы (керилеме)" if conc else "шарт"
        c.link = ("-са да/-се де" if conc else "аффикс -са/-се") + (" + эгер" if first == "эгер" else "")
        cor = None if conc else _correlative(c, nxt)
        if cor:
            c.sub_type, c.link = cor
    elif p is not None and p.pos == "VERB" and (p.form in ("ptcp", "inf") and p.case or
                                                p.form in ("ptcp", "inf", "vn") and ws[-1].pos == "POSTP"):
        after = ws[-1].text.lower() if ws[-1].pos == "POSTP" else ""
        c.kind = "таби"
        if after in ("ичюн",) and p.form == "inf":
            c.sub_type, c.link = "макъсад", "-макъ ичюн"
        elif after == "ичюн":
            c.sub_type, c.link = "себеп", "-гъаны ичюн"
        elif after in ("себеп", "себептен", "себебинден"):
            c.sub_type, c.link = "себеп", "-гъанындан себеп"
        elif after in ("сонъ", "сонъра"):
            c.sub_type, c.link = "вакъыт", "-гъандан сонъ"
        elif after in ("эвель", "берли", "бери"):
            c.sub_type, c.link = "вакъыт", f"-маздан / -гъандан {after}"   # кетмезден эвель (27.11)
        elif after in ("киби",) and p.lemma in SPEECH_LEMMAS:
            c.sub_type, c.link = "уйгъун-дереджели", "-гъаны киби (как сказал)"   # айткъаны киби (27.11)
        elif after in ("киби",) and not any(g.startswith("POSS") for g in p.glosses):
            c.sub_type, c.link = "тенъештирме", "-гъан киби (как будто)"   # бир шей олмагъан киби (27.11)
        elif after in ("киби",):
            c.sub_type, c.link = "вакъыт", "причастие + киби (сразу после)"
        elif after == "коре":
            c.sub_type, c.link = "уйгъун-дереджели", "-гъанына коре"   # айткъанына коре — «по его словам» (27.11)
        elif after == "къадар":
            c.sub_type, c.link = "вакъыт", "-гъангъа къадар"
        else:
            c.sub_type, c.link = SUB_BY_CASE.get(p.case, ("тамамлайыджы", "причастие"))
    elif (p is None and ws[-1].form == "cvb" or (p is not None and p.form == "cvb")) and ws[-1].text.lower() != "деп":
        g = ws[-1].glosses[-1:] if ws[-1].form == "cvb" else p.glosses[-1:]
        c.kind = "таби"
        c.predicate = [ws[-1].i] if ws[-1].form == "cvb" else c.predicate
        c.sub_type, c.link = {"CVB.UNTIL": ("вакъыт", "-гъандже/-гендже"), "CVB.WHILE": ("вакъыт", "-ркен"),
                              "CVB.WITHOUT": ("ал", "-мадан/-меден"), "CVB.UNTIL.NEG": ("вакъыт", "-майынджа"),
                              "CVB.ARAK": ("ал", "-аракъ")}.get(g[0] if g else "", ("ал", "деепричастие -ып/-ип"))
    elif ws[-1].text.lower() == "деп" or (p is not None and any(w.text.lower() == "деп" for w in ws[-1:])):
        c.kind, c.sub_type, c.link = "таби", "тамамлайыджы", "деп"
        before = ws[-2] if len(ws) > 1 else None
        if before is not None and before.glosses[-1:] in (["IMP.3"], ["OPT"], ["HORT.1SG"], ["HORT.1PL"]):
            c.sub_type = "макъсад"
            c.link = "желательное 1-го лица + деп" if before.glosses[-1].startswith("HORT") else                 "повеление 3-го лица + деп"


# ------------------------------------------------------------------ члены предложения

CONJ_HOMO = ("ве", "я", "да", "де", "яхут", "ёкъса", "эм")


def _homogeneous_subjects(ws: list[Word], subj: Word) -> None:
    """Однородные подлежащие через союз (Асан ве Усеин; ананъ я да бабанъ): имя в именительном по другую сторону
    союза от подлежащего, той же формы (или оба — имена собственные), — тоже подлежащее (27.11)."""
    k0 = next((k for k, w in enumerate(ws) if w is subj), None)
    if k0 is None:
        return
    while k0 + 1 < len(ws) and not ws[k0].comma and ws[k0 + 1].text[:1].isupper() and ws[k0 + 1].pos == "NOUN" \
            and ws[k0 + 1].case is None:
        k0 += 1                             # Айдер Меджитов ве пионер Асан — за приложением (27.11)
    for step in (1, -1):
        k = k0 + step
        while 0 <= k < len(ws) and ws[k].pos in ("CONJ", "PRCL") and ws[k].text.lower() in CONJ_HOMO:
            k += step
        if abs(k - k0) < 2 or not 0 <= k < len(ws):
            continue
        w = ws[k]
        same = w.glosses == subj.glosses or (w.text[:1].isupper() and subj.text[:1].isupper())
        if w.case is None and w.pos == "NOUN" and w.role in (None, "тамамлайыджы") and same:
            w.role, w.unsure, w.detail = "муптеда", False, "сойдаш (однородное)"


def _roles(c: Clause) -> None:
    ws = c.words
    by_i = {w.i: w for w in ws}
    for i in c.predicate:
        by_i[i].role = "хабер"
    pred = by_i[c.predicate[0]] if c.predicate else None
    # служебные: союзы, частицы, послелоги
    for k, w in enumerate(ws):
        if w.pos == "CONJ":
            w.role = "багълайыджы"
        elif w.pos == "INTRO" or (w.comma and w.text.lower() in INTRO):
            w.role = "кириш сёз"
        elif w.pos == "PRCL" and w.role is None:
            w.role = "ярдымджы"
            w.detail = "частица"
        elif w.pos == "POSTP" and w.role is None:
            w.role, w.detail = "ярдымджы", "послелог"
            if k:
                w.head = ws[k - 1].i
    # именная часть составного сказуемого: гузель олгъан, яхшы олур, оджа эди
    for k, w in enumerate(ws[1:], 1):
        prev = ws[k - 1]
        if w.role == "хабер" and w.a is not None and w.a.lemma in ("олмакъ", "этмек") and prev.role is None and                 prev.case is None and prev.pos in ("ADJ", "NOUN", "NUM") and not prev.comma and                 not (w.a.lemma == "этмек" and prev.pos != "NOUN") and not any(g.startswith("POSS") for g in prev.glosses):
            prev.role = "хабер"            # гузель олгъан; къайд этмели, арекет эттим — составной глагол (27.11)
            c.predicate.insert(0, prev.i)
        elif w.role == "хабер" and w.lemma in ("мумкюн", "керек", "лязим") and prev.role is None and                 prev.form == "inf" and not prev.case and not prev.comma:
            prev.role = "хабер"            # демек мумкюн, бармакъ керек — составное сказуемое
            c.predicate.insert(0, prev.i)
    # устойчивые обстоятельства времени: эр вакъыт, о заман, бир кунь, эр сене
    for k, w in enumerate(ws[:-1]):
        nx = ws[k + 1]
        if w.role is None and nx.role is None and w.text.lower() in ("эр", "бир", "о", "бу", "шу", "эп", "не", "къач", "энъ") and                 nx.lemma in ("вакъыт", "заман", "кунь", "сене", "йыл", "акъшам", "сабах", "кере", "сефер", "афта",
                             "ай", "дакъкъа", "саат", "кедже", "кече") and nx.case is None:
            w.role, w.head = "айырыджы", nx.i
            nx.role, nx.detail = "ал", "вакъыт (не вакъыт?)"
    for k, w in enumerate(ws[:-1]):
        nx = ws[k + 1]
        if w.role is None and w.pos == "NOUN" and w.case is None and not w.glosses and not w.comma and \
                nx.a is not None and nx.a.lemma in COMPOUND_V and nx.role != "хабер":
            w.compound = nx.i               # type: ignore[attr-defined]  # иштирак эткен, тасвир этильген
            w.role = "—"
    # определения: слово перед определяемым (сказуемое определяемым не бывает)
    for k, w in enumerate(ws[:-1]):
        if w.role is None and ws[k + 1].role != "хабер" and _modifier(w, ws[k + 1]):
            w.role, w.head = "айырыджы", ws[k + 1].i
            if w.case == "GEN":
                w.detail = "иесининъ (кимнинъ? ненинъ?)"
    for k, w in enumerate(ws[:-1]):
        nx = ws[k + 1]
        if w.role is None and w.text[:1].isupper() and nx.text[:1].isupper() and w.case is None and                 not w.glosses and nx.case and not w.comma and w.pos == "NOUN":
            w.role, w.head = "айырыджы", nx.i   # Джума Джамиге: первая часть названия (27.11)
    for k, w in enumerate(ws[:-2]):
        b, d = ws[k + 1], ws[k + 2]
        if w.role is None and w.pos == "VERB" and w.form == "ptcp" and not w.case and                 b.text.lower() in ("ве", "я", "яхут") and d.role == "айырыджы" and d.form == "ptcp":
            w.role, w.head = "айырыджы", d.head  # окъугъан ве чалышкъан ерлерине — однородные определения
    # цепочка определений относится к последнему слову группы
    for w in reversed(ws):
        if w.role == "айырыджы" and w.head in by_i and by_i[w.head].role == "айырыджы":
            w.head = by_i[w.head].head
    # обращение: имя в начале/конце, отделённое запятой, при повелительном или 2-м лице
    pl = by_i[c.predicate[-1]] if c.predicate else None          # «алып кель»: лицо — у последнего слова
    second = pl is not None and (pl.person in ("2SG", "2PL") or pl.form == "finite" and
                                 any(g.startswith("IMP") for g in pl.glosses))
    if second:
        for w in ws:
            if w.role is None and w.text.lower() == "бар" and not w.glosses and w.i < pl.i:
                w.role = "хабер"            # «бар … алып кель» — повелительное «иди», однородное сказуемое
                c.predicate.insert(0, w.i)
                break
    if ws and ws[0].text.lower() in ("эй", "ай", "я", "ей") and ws[0].comma:
        for w in ws[1:4]:
            if w.case is None and w.pos == "NOUN" and w.role is None:
                w.role = "хитап"           # Эй, Шефтали дост, … — обращение после междометия
            if w.comma:
                break
    if second:
        for w in ws:
            if w.pos == "PRCL" or w.role == "ярдымджы" or                     (w.pos == "PRON" and w.lemma in ("сен", "сиз") and w.comma):   # Сен, Айше, … ата бер (27.11)
                continue
            if not (w.comma and w.case is None and w.pos == "NOUN" and w.role is None):
                break
            w.role = "хитап"                # обращения подряд в начале, каждое за запятой (27.11)
    for k, w in enumerate(ws):
        edge_comma = (k == 0 and w.comma) or (k == len(ws) - 1 and k and ws[k - 1].comma)
        # имя с запятой в начале при сказуемом 3-го лица — подлежащее (Хуана, … кирди; Герман, … сюрди), если это
        # не прямая речь; обращение — при 1/2-м лице, повелительном или без сказуемого (27.11)
        third = pl is not None and pl.pos == "VERB" and (pl.person or "3") in ("3", "3PL") and not c.speech and             not any(g in ("POSS.1SG", "POSS.1PL") for g in w.glosses) and             not (k == 0 and w.lemma in VOC_PL and "PL" in w.glosses)   # Эвлядым, … / Балам, … / Балалар, … — обращение
        if w.role is None and edge_comma and w.case is None and w.pos in ("NOUN", "PRON") and \
                w.lemma not in PERSONAL and (second or k == 0 and w.text[:1].isupper() and not third):
            w.role = "хитап"
    # остальные — по падежу и форме
    nom = []
    for k, w in enumerate(ws):
        if w.role is not None:
            continue
        nxt = ws[k + 1] if k + 1 < len(ws) else None
        postp = nxt.text.lower() if nxt is not None and nxt.pos == "POSTP" else ""
        place = w.ru_head in PLACE_RU or (w.a is not None and w.a.lemma is None and w.text[:1].isupper())
        time = w.ru_head in TIME_RU or bool(w.a and w.a.root_gloss and
                                            set(re.findall(r"[а-яё]+", w.a.root_gloss.lower())[:6]) & TIME_RU)
        if postp:
            r = POSTP.get(postp) or POSTP_DAT.get(postp) or "ал"
            if postp in ("сонъ", "эвель", "берли", "бери", "сонъра") and w.case in ("ABL", "DAT", None):
                w.role, w.detail = "ал", "вакъыт (не вакъыт?)"
            elif postp == "ичюн":
                w.role, w.detail = "ал", "макъсад (не ичюн?)" if w.form in ("inf", "vn") else "себеп / макъсад"
                w.unsure = w.form not in ("inf", "vn")
            elif r.startswith("тамамлайыджы"):
                w.role, w.detail = "тамамлайыджы", "васталы"
            else:
                w.role, w.detail = "ал", r.replace(" алы", "")
            continue
        if w.text.lower() in ("себептен", "себебинден", "себебинен", "нетиджесинде"):
            w.role, w.detail = "ал", "себеп (не ичюн?)"     # бу себептен — «по этой причине», 27.11
            continue
        if w.pos == "VERB" and w.form == "cvb":
            w.role, w.detail = "ал", "тарз (насыл? не япып?)"
            if w.comma or (k and ws[k - 1].comma):
                c.notes.append(f"айырылма ал (обособленное обстоятельство): …{w.text}")
            continue
        if getattr(w, "place_adv", False):
            w.role, w.detail = "ал", "ер (къайда?)"
            continue
        if w.form == "inf" and ("INF.FOR" in w.glosses or "INF.DAT" in w.glosses or w.case == "DAT"):
            w.role, w.detail = "ал", "макъсад (не ичюн?)"
            continue
        if (w.pos == "ADV" and w.case is None) or (w.pos == "ADJ" and w.case is None and pred is not None and pred.pos == "VERB"
                              and k < len(ws) - 1):
            w.role, w.detail = "ал", "вакъыт (не вакъыт?)" if time else "тарз (насыл?)"
            continue
        case = w.case
        if case == "ACC":
            w.role, w.detail = "тамамлайыджы", "вастасыз, шекилленген (кимни? нени?)"
        elif case == "LOC":
            w.role, w.detail = "ал", "вакъыт (не вакъыт?)" if time else "ер (къайда?)"
        elif case in ("DAT", "ABL"):
            q = {"DAT": ("кимге? неге?", "къайда? (куда)"), "ABL": ("кимден? неден?", "къайдан?")}[case]
            motion = pred is not None and pred.pos == "VERB" and pred.lemma in MOTION
            if place or motion:
                w.role, w.detail = "ал", f"ер ({q[1]})"
            elif time:
                w.role, w.detail = "ал", "вакъыт"
            else:
                w.role, w.detail, w.unsure = "тамамлайыджы", f"васталы ({q[0]})", True
        elif case == "INS":
            w.role, w.detail = "тамамлайыджы", "васталы (ким иле? не иле?)"
        elif case in ("EQU", "MANNER"):
            w.role, w.detail = "ал", "тарз (насыл?)"
        elif case == "TERM":
            w.role, w.detail = "ал", "вакъыт (не вакъыткъадар?)"
        elif case == "FOR":
            w.role, w.detail = "ал", "макъсад (не ичюн?)"
        elif case == "GEN":
            w.role, w.detail = "айырыджы", "иесининъ"
        elif case is None and _nominal(w):
            poss_bar = (nxt is not None and nxt.text.lower() in ("бар", "ёкъ") and
                        any(g.startswith("POSS") for g in w.glosses))   # «вакъыты ёкъ» — подлежащее (27.11)
            if time and w.pos != "PRON" and not poss_bar and "PL" not in w.glosses:
                w.role, w.detail = "ал", "вакъыт (не вакъыт?)"
            elif w.pos == "NOUN" and not w.glosses and nxt is not None and nxt.pos == "VERB" and                     nxt.form == "inf" and not w.comma and not w.text[:1].isupper():   # не vn: инсан догъув ве олюм
                # голое имя прямо перед инфинитивом — неоформленное дополнение: къыймет кесмек, ярдым сорамакъ (27.11)
                w.role, w.detail, w.head = "тамамлайыджы", "вастасыз, шекилленмеген (не?)", nxt.i
            else:
                nom.append(w)
    # ряд причастий-определений через запятую: Чалышкъан, окъугъан, бильги алгъан яшлар (27.11)
    for k in range(len(ws) - 2, -1, -1):
        w = ws[k]
        if w.role is None and w.comma and w.pos == "VERB" and w.form == "ptcp" and not w.case:
            d = next((x for x in ws[k + 1:k + 5] if x.pos == "VERB" and x.form == "ptcp" and x.role == "айырыджы"), None)
            if d is not None and not any(x.pos == "VERB" and x.form in ("finite", "cond") for x in ws[k + 1:k + 5]
                                         if x.i < d.i):
                w.role, w.head = "айырыджы", d.head
    # однородные определения через запятую: Сувукъ, къаранлыкъ, узун геджелер (27.11)
    for k in range(len(ws) - 2, -1, -1):
        w, b = ws[k], ws[k + 1]
        if w.role is None and w.comma and w.case is None and not w.glosses and b.role == "айырыджы" and \
                b.case is None and (w.pos == "ADJ" or (w.pos == "NOUN" and _any_adj(w.a))):
            w.role, w.head = "айырыджы", b.head
    # однородные определения через союз: Айырыджы ве айырылгъан сёзни, тюшкен ве келип кечкен белялар
    for k, w in enumerate(ws[:-2]):
        if w.role is not None or w.case is not None or w.pos not in ("ADJ", "NOUN", "VERB") or \
                (w.pos == "VERB" and w.form != "ptcp") or ws[k + 1].text.lower() not in ("ве", "я", "яхут"):
            continue
        d = next((x for x in ws[k + 2:k + 4] if x.role == "айырыджы"), None)
        if d is not None:
            w.role, w.head = "айырыджы", d.head
    # имя-определение перед прилагательными и определяемым с принадлежностью: къырымтатар миллий-медений дурумы
    for k, w in enumerate(nom):
        if w.role is None and w.pos == "NOUN" and not w.glosses and w.i + 1 in by_i:
            j = w.i + 1
            while j in by_i and by_i[j].pos == "ADJ" and by_i[j].role == "айырыджы":
                j += 1
            if j > w.i + 1 and j in by_i and any(g.startswith("POSS.3") for g in by_i[j].glosses):
                w.role, w.head = "айырыджы", j
    for w in nom:
        b, d, e = (by_i.get(w.i + 1), by_i.get(w.i + 2), by_i.get(w.i + 3))
        if w.role is None and b is not None and b.text.lower() == "ве" and d is not None and e is not None and \
                d.case is None and e.case and any(g.startswith("POSS.3") for g in e.glosses):
            w.role, w.head = "айырыджы", e.i   # озю ве къараман арасында — однородные определения послелога
            d.role, d.head = "айырыджы", e.i
    nom = [w for w in nom if w.role is None]
    # голое причастие перед именем — определение, подлежащим не бывает
    nom = [w for w in nom if not (w.pos == "VERB" and w.form == "ptcp" and len(w.glosses) <= 1 and
                                  w.i + 1 in by_i and _nominal(by_i[w.i + 1]))]

    weak: set[int] = set()                  # кандидаты, которые скорее внутри изафета/оборота (27.11)

    def _subj_score(w: Word) -> float:
        sc = 0.0
        if "PL" in w.glosses or any(g.startswith("POSS.3") for g in w.glosses):
            sc += 2                         # голова именной группы: джесюрликлери, белялар
        elif any(g.startswith("POSS") for g in w.glosses):
            sc += 1
        if w.text[:1].isupper() and w.i > 0 and w.pos == "NOUN":
            sc += 3                         # имя собственное не в начале предложения: Умер Ипчи
        if any(x.head == w.i and x.case == "GEN" for x in ws):
            sc += 2                         # есть родительный-определение: къараманларымызнынъ джесюрликлери
        if pred is not None and w.i + 1 == pred.i and not w.glosses and pred.pos == "VERB":
            sc -= 2                         # голое имя прямо перед глаголом — скорее дополнение (китап окъуйым)
        nw = by_i.get(w.i + 1)
        if w.pos == "NUM" or (w.text.lower() in DEMONSTR and not (w.text.lower() == "о" and
                                                                   (w.comma or nw is None or not _nominal(nw) or
                                                                    nw.pos == "PRON"))):
            sc -= 3                         # «О, … къайд этти», «О манъа: …» — «он», не «тот» (27.11)
        def _n(x: Word) -> bool:
            return x.pos == "NOUN" or (x.pos == "VERB" and x.form == "vn")
        if _n(w) and w.glosses in ([], ["PL"], ["VN"], ["VN", "PL"]) and not w.comma and nw is not None and \
                (_n(nw) or "POSS.3" in nw.glosses):
            j = w.i + 1
            while j in by_i and by_i[j].pos == "NOUN" and not by_i[j].glosses and not by_i[j].comma:
                j += 1
            if j in by_i and any(g.startswith("POSS.3") for g in by_i[j].glosses) and \
                    set(by_i[j].glosses) & {"LOC", "ABL", "DAT", "INS"}:   # вакътында — и наречие
                sc -= 3                     # изафет: Акъмесджит такъикъат тевкъивкъанесинде — определение (27.11)
                if (by_i[j].lemma or "") in RELN and j == w.i + 1:
                    weak.add(w.i)           # хасыр астында, тинтювлер вакътында — подлежащим не бывает
        if nw is not None and nw.pos == "VERB" and nw.form in ("ptcp", "vn") and nw.case and \
                any(g.startswith("POSS") for g in nw.glosses):
            sc -= 3                         # чочкъа эти къошулгъаныны — подлежащее придаточного оборота (27.11)
        hd = by_i.get(nw.head) if nw is not None and nw.head is not None else None
        if nw is not None and nw.pos == "VERB" and nw.form == "ptcp" and not nw.case and \
                nw.role == "айырыджы" and not w.comma and not w.glosses and hd is not None and hd.case in ("LOC", "DAT", "ABL"):
            sc -= 3                      # Троллейбус токътагъан ерде — подлежащее причастного оборота (27.11)
            weak.add(w.i)
        if w.i == 0 and w.comma and w.pos == "NOUN" and w.text[:1].isupper() and not w.glosses:
            sc += 2                         # «Рустем, … бильдирди» — обособленное подлежащее в начале (27.11)
        return sc - 0.01 * w.i              # при равенстве — ближе к началу
    # подлежащее: именительный, согласованный со сказуемым по лицу; ближе к началу
    # лицо — у последнего слова сказуемого, если оно его несёт: «окъуй эдим», «бильмей эдим» (лицо у эди), 27.11
    want = (pl.person if pl is not None and pl.person else None) or (pred.person if pred is not None else None)
    subj = None
    dashed = next((w for w in nom if w.dash), None)
    if dashed is not None:
        nom = [dashed] + [w for w in nom if w is not dashed]
    cands = []
    for w in nom:
        nw = by_i.get(w.i + 1)
        det = w.text.lower() in DEMONSTR and nw is not None and not w.comma and _nominal(nw) and nw.pos != "PRON"
        if det and w.text.lower() != "о":
            continue                        # «Бу себептен о …»: указательное перед именем — определение (27.11)
        pers = PERSONAL.get(w.lemma, "3") if w.pos == "PRON" else ("3PL" if "PL" in w.glosses else "3")
        ok = want is None or pers == want or (want == "3" and pers in ("3", "3PL")) or \
            (want == "3PL" and pers in ("3", "3PL"))
        if ok and want == "3PL" and "PL" not in w.glosses and w.pos == "NOUN" and not w.text[:1].isupper() and \
                (not w.glosses or w.glosses == ["POSS.3"]) and nw is not None and nw.pos == "VERB" and \
                nw.form in ("finite", "cvb", "inf", "") and w is not ws[0] and w.lemma not in RESPECT and \
                not (by_i.get(w.i - 1) is not None and by_i[w.i - 1].text.lower() in ("ве", "да", "де", "я", "иле")):
            ok = False                      # джевап алып оламайлар, атеши ачалар, ярыкъ якъмайлар (27.11)
        if ok:
            exact = 1.5 if want in ("1SG", "2SG", "1PL", "2PL", "3PL") and pers == want else 0
            cands.append((_subj_score(w) + exact + (5 if w.dash or w.pos == "PRON" and not det else 0), w))
    if cands:
        subj = max(cands, key=lambda x: x[0])[1]
        if subj.i in weak:
            subj = None                     # только определение изафета / подлежащее оборота — подлежащего нет (27.11)
        pv = by_i.get(subj.i - 1) if subj is not None else None
        if subj is not None and subj.text[:1].isupper() and pv is not None and pv.text[:1].isupper() and pv.case is None and \
                not pv.comma and pv.pos == "NOUN" and pv.role is None:
            subj = pv                       # Батыр Азизович, Умер Ипчи — подлежащее имя, второе — приложение
    if subj is None and want in ("3", "3PL", None):
        dems = [w for w in ws if w.text.lower() in ("о", "бу", "шу") and w.role == "айырыджы" and
                (w.text.lower() == "о" or not (by_i.get(w.i + 1) is not None and _nominal(by_i[w.i + 1])))]
        # «о» — и «тот», и «он»: в подлежащее первым (Бу себептен о къомшулардан артта къалды), 27.11
        dem = next((w for w in dems if w.text.lower() == "о"), dems[0] if dems else None)
        if dem is not None and not any(x.role == "айырыджы" and x.head == dem.head and x is not dem for x in ws):
            dem.role, dem.head, dem.unsure = None, None, True
            subj = dem
    if subj is None and want in ("3", "3PL") and pred is not None and pred.pos == "VERB":
        # «Талебе дерсини азырлады», «Асан агъасынен барды»: имя перед словом с принадлежностью и падежом —
        # при глаголе 3-го лица без другого подлежащего это подлежащее, а не определение
        for k, x in enumerate(ws[:-1]):
            nx = ws[k + 1]
            if x.role == "айырыджы" and x.head == nx.i and x.pos == "NOUN" and not x.glosses and nx.case and (nx.lemma or "") not in RELN and                     any(g.startswith("POSS") for g in nx.glosses):
                x.role, x.head, subj = None, None, x
                break
    if subj is not None:
        subj.role = "муптеда"
        c.subject = subj.i
        _homogeneous_subjects(ws, subj)
        if any(w.text.lower() == "дегиль" and w.pos == "PRCL" for w in ws):
            for w in nom:
                if w is not subj and w.role is None:
                    w.role = "муптеда"       # «не только …, но и …» — однородные подлежащие
    for w in nom:
        if w.role is None:
            # именительный без согласования перед глаголом — неоформленное дополнение (китап окъуйым)
            if pred is not None and pred.pos == "VERB":
                w.role, w.detail, w.unsure = "тамамлайыджы", "вастасыз, шекилленмеген (не?)", True
            else:
                w.role, w.unsure = "муптеда" if subj is None else "тамамлайыджы", True
    for k, w in enumerate(ws[1:], 1):
        prev = ws[k - 1]
        title = w.text.lower() in TITLES and prev.text[:1].isupper()
        name = w.text[:1].isupper() and w.case is None
        if (title or name) and w.case is None and not prev.comma and prev.case is None and                 prev.pos == "NOUN" and prev.role in ("муптеда", "тамамлайыджы", "хитап") and                 (w.role is None or w.unsure or w.role == "муптеда" and prev.role == "муптеда"):
            w.role, w.detail, w.unsure, w.head = prev.role, "иляве (приложение)", prev.unsure, prev.i
    # подлежащее могло достаться приложению: «Ресуль эфенди» — имя главное, титул — приложение
    if c.subject is not None:
        sw = by_i.get(c.subject)
        if sw is not None and sw.detail == "иляве (приложение)" and sw.head in by_i:
            c.subject = sw.head
    for w in ws:
        if w.role == "—" and getattr(w, "compound", None) in by_i:
            v = by_i[w.compound]
            w.role, w.detail, w.head = v.role, "къошма фииль (составной глагол)", v.i
    # однородные: соседние слова одной роли через запятую или «ве»
    for k in range(len(ws) - 2):
        a, b, d = ws[k], ws[k + 1], ws[k + 2]
        if a.role and a.role == d.role and a.role not in ("ярдымджы", "багълайыджы") and \
                b.text.lower() in ("ве", "я", "яхут", "иле") and b.role == "багълайыджы":
            c.notes.append(f"сойдаш азалар (однородные члены): {a.text} {b.text} {d.text} — {a.role}")
    for k in range(len(ws) - 1):
        a, b = ws[k], ws[k + 1]
        if a.comma and a.role and a.role == b.role and a.role not in ("ярдымджы", "хабер", "багълайыджы"):
            c.notes.append(f"сойдаш азалар (однородные члены): {a.text}, {b.text} — {a.role}")


def _fix_imperative(c: Clause, exclam: bool) -> None:
    """Последнее слово без глагола в предложении: если у него есть глагольный разбор (яз — «лето» и «пиши»),
    а в предложении есть дополнение в падеже или стоит «!», — это сказуемое-глагол."""
    ws = c.words
    if any(w.pos == "VERB" and w.form in ("finite", "cond", "aux") for w in ws) or len(ws) < 2:
        return
    last = ws[-1]
    tok: Token | None = getattr(last, "_tok", None)
    if tok is None or last.pos in ("VERB", "POSTP") or last.case or last.text.lower() in PRED_WORDS:
        return                          # POSTP: «айткъанына коре» — послелог, не «видит» (27.11)
    args = any(w.case in ("ACC", "DAT", "ABL", "INS") for w in ws[:-1])
    if not (args or exclam):
        return
    for a in tok.analyses:
        if a.cat == "V" and (len(a.segments) == 1 or a.segments[-1].gloss.startswith(("IMP", "PST", "PRS"))):
            last.a = a
            _classify(last)
            return


def _fix_words(words: list[Word]) -> None:
    """Служебные сочетания и частые ошибки выбора разбора (27.11, разбор 20 предложений из книг и статей)."""
    # «Зеври Куртбединов: Даа бала …», «Данилов: …» — подпись говорящего в интервью/новости, не член предложения
    k_colon = next((k for k, w in enumerate(words[:3]) if getattr(w, "colon", False)), None)
    if k_colon is not None and k_colon + 1 < len(words) and words[k_colon + 1].text[:1].isupper() and \
            all(w.text[:1].isupper() and w.pos == "NOUN" and w.case is None for w in words[:k_colon + 1]):
        for w in words[:k_colon + 1]:
            w.pos, w.speaker = "INTRO", True      # type: ignore[attr-defined]
    for k, w in enumerate(words):
        low = w.text.lower()
        prev = words[k - 1] if k else None
        nx = words[k + 1] if k + 1 < len(words) else None
        if low in POSTP_DAT and prev is not None and prev.case == "DAT" and not prev.comma:
            w.pos, w.form, w.case, w.person = "POSTP", "", None, None   # эвге догъру — «к дому»
        elif (k == 0 or prev.comma) and low in INTRO_KI and nx is not None and nx.text.lower() == "ки":
            w.pos = nx.pos = "INTRO"              # Языкъ ки, … — «к сожалению»
        elif nx is not None and (low, nx.text.lower()) in INTRO_PAIRS:
            w.pos = nx.pos = "INTRO"              # умумен алгъанда — «в целом»
            if low == "тилинен" and prev is not None and prev.case is None:
                prev.pos = "INTRO"                # халкъ тилинен айткъанда
        elif low in INTRO_COMMA and w.comma and (prev is None or prev.comma):
            w.pos = "INTRO"                       # бабам, иште, … — «вот»
        elif low == "ич" and nx is not None and nx.text.lower() in ("те", "де", "да", "та", "бир"):
            w.pos, w.case = "PRCL", None          # ич те — «вовсе»
            if nx.text.lower() != "бир":
                nx.pos = "PRCL"
        elif w.pos == "VERB" and re.search(r"(ма|ме)й$", low) and w.glosses[-1:] == ["PRS"] and not w.comma and \
                nx is not None and any(x.pos == "VERB" and x.form in ("finite", "cond") for x in words[k + 1:]) and \
                not (nx.form == "aux" or nx.text.lower().startswith(("эди", "экен"))):
            w.form, w.person = "cvb", None        # ашыкъмай ёлгъа чыкъа — «не спеша выходит» (27.11)
        elif "-" in low and low.split("-")[0] == low.split("-")[-1] and re.search(r"[аеуюы]$", low) and \
                getattr(w, "_tok", None) is not None and w.pos != "VERB":
            half = default().analyze(low.split("-")[0], 3)
            if any(a.cat == "V" and a.segments[-1].gloss in ("PRS", "CVB.A") for a in half):
                w.pos, w.form, w.case = "VERB", "cvb", None   # юре-юре, къувана-къувана — повтор деепричастия
        elif "-" in low and low.split("-")[0] == low.split("-")[-1] and w.pos == "NOUN" and not w.glosses:
            w.pos, w.case = "ADV", None           # адым-адым, кунь-кунь — повтор имени: «шаг за шагом» (27.11)
        elif low == "ерине" and prev is not None and prev.case is None and _nominal(prev) and not prev.comma and k > 1:
            w.pos, w.form, w.case, w.person = "POSTP", "", None, None   # комюр оджагъы ерине — «вместо» (27.11)
        elif w.lemma in MEASURE and prev is not None and prev.pos == "NUM" and nx is not None and _nominal(nx) and \
                not w.glosses and not w.comma:
            w.pos = "NUM"                         # сексен кубометр агъач, бир фильджан къаве — мера (27.11)
        elif low == "базар" and nx is not None and nx.text.lower() == "эртеси":
            w.pos, w.case = "ADV", None           # базар эртеси — «понедельник» (27.11)
            nx.pos, nx.case = "ADV", None
        elif low == "бир" and nx is not None and nx.text.lower() == "даа":
            w.pos, w.case = "ADV", None           # бир даа — «ещё раз» (27.11)
        elif low in ("ярым", "чейрек") and nx is not None and _nominal(nx) and not w.comma and w.case is None:
            w.pos = "NUM"                         # ярым йылда, чейрек асыр — «пол-, четверть» (27.11)
        elif low == "бир" and nx is not None and nx.text.lower() in ("къач", "нече", "чокъ"):
            w.pos = nx.pos = "NUM"                # бир къач боручыкъ — «несколько» (27.11)
            w.case = nx.case = None
        elif low in POSTP_ABL and prev is not None and (prev.case == "ABL" or "ABL" in prev.glosses) and not prev.comma:
            w.pos, w.form, w.case, w.person = "POSTP", "", None, None   # бундан гъайры — «кроме того» (27.11)
        elif low == "биле" and prev is not None and prev.pos == "VERB" and prev.glosses == ["PRS"] and \
                not prev.comma:
            prev.form, prev.person = "cvb", None  # кече биле — «может пройти» (-а бил-), не «даже» (27.11)
        elif low == "биле" and prev is not None and not (prev.pos == "VERB" and prev.form in ("cvb", "")) and \
                not (prev.a is not None and prev.a.segments and prev.a.segments[-1].gloss.startswith("CVB")):
            w.pos, w.form, w.case, w.person = "PRCL", "", None, None   # тиль биле — «даже», не «знает»
        elif low == "пейда" and nx is not None and nx.a is not None and nx.a.lemma in ("олмакъ", "этмек"):
            w.pos, w.case = "NOUN", None            # пейда ола — «появляется» (составной глагол)
            w.a = next((a for a in (getattr(w, "_tok", None).analyses if getattr(w, "_tok", None) else [])
                        if len(a.segments) == 1), w.a)
        elif low == "демек" and nx is not None and nx.text.lower() in ("мумкюн", "керек", "истейим", "истеймен"):
            w.pos, w.form, w.case = "VERB", "inf", None   # демек мумкюн — «можно сказать», не вводное
        if low.startswith("экен") and low != "экен" and prev is not None and prev.pos == "VERB" and                 prev.form in ("finite", "ptcp") and any(g.startswith(("AOR", "PTCP")) for g in prev.glosses):
            w.pos, w.form, w.case = "VERB", "aux", None
            w.person = {"экеним": "1SG", "экенсинъ": "2SG", "экенмиз": "1PL", "экенсинъиз": "2PL",
                        "экенлер": "3PL"}.get(low)
            w.when = True                     # type: ignore[attr-defined]  # чалышыр экеним/экенде — «пока»
        # эмиш — пересказательная связка, как экен (вакъыты ёкъ эмиш), 27.11; условное + экен — одно сказуемое
        if low in ("эмиш", "эмишлер", "эмишсинъ", "эмишим") and prev is not None and not prev.comma:
            w.pos, w.form, w.case = "VERB", "aux", None
        if low == "керек" and prev is not None and not prev.comma and prev.form == "cond" and \
                (nx is None or nx.text.lower() in ("эди", "экен", "ки")):
            w.pos, w.form, w.case = "VERB", "aux", None
            g = prev.glosses[-1] if prev.glosses else ""
            prev.form = "finite"              # шунда олса керек — «должно быть, там» (27.11)
            prev.person = ("1SG" if g.endswith("1SG") else "1PL" if g.endswith("1PL") else
                           "2SG" if g.endswith("2SG") else "2PL" if g.endswith("2PL") else "3")
        if low == "экен" and prev is not None and not prev.comma and prev.form == "cond":
            w.pos, w.form, w.case = "VERB", "aux", None
            prev.form = "finite"              # не кетирсем экен? — «что бы мне принести?»
            g = prev.glosses[-1] if prev.glosses else ""
            prev.person = ("1SG" if g.endswith("1SG") else "1PL" if g.endswith("1PL") else
                           "2SG" if g.endswith("2SG") else "2PL" if g.endswith("2PL") else "3")
        # голая основа глагола внутри части (суву «остынь») при имени с принадлежностью (сув-у «его вода»)
        tok = getattr(w, "_tok", None)
        if (w.pos == "VERB" and w.a is not None and len(w.a.segments) == 1 and not w.comma and nx is not None
                and tok is not None and k):
            alt = next((a for a in tok.analyses if a.cat == "N" and len(a.segments) > 1 and
                        any(s.gloss.startswith("POSS") for s in a.segments[1:])), None)
            if alt is not None:
                w.a = alt
                w.form, w.person = "", None
                _classify(w)
        if low in ("джеэттен", "джеэтинден", "нокътаи-назардан") and prev is not None:
            w.pos, w.case = "POSTP", None         # семантика джеэттен — «с точки зрения»
        if low in POSTP and w.pos != "POSTP" and prev is not None and prev.pos == "VERB" and \
                prev.form in ("ptcp", "inf", "vn"):
            w.pos, w.case = "POSTP", None         # къуллангъаны себебинден — послелог после причастия


CLAUSE_END_GLOSS = ("COND", "CVB.WITHOUT")


def _fix_clause_end(words: list[Word]) -> None:
    """Слово перед запятой с формой условного (-са) или деепричастия «-мадан/-меден» среди разборов — конец
    придаточной части: «Къасевет олмаса, …» (не наречие «олмаса» «тогда»), «О кельмеден, …» (не «от прихода»).
    Меняется только разбор отглагольного имени в падеже или словарного слова без аффиксов."""
    for w in words:
        tok: Token | None = getattr(w, "_tok", None)
        if not w.comma or tok is None or w.a is None or w.pos == "POSTP":   # айткъанына коре, — послелог (27.11)
            continue
        cur = w.a.segments[-1].gloss if len(w.a.segments) > 1 else ""
        if cur.startswith(CLAUSE_END_GLOSS) or not (len(w.a.segments) == 1 or any(s.gloss == "VN" for s in w.a.segments)):
            continue
        for a in tok.analyses:
            if a.cat == "V" and len(a.segments) > 1 and a.segments[-1].gloss.startswith(CLAUSE_END_GLOSS):
                w.a = a
                _classify(w)
                break


def _fix_shared_subject(clauses: list[Clause]) -> None:
    """«Бабам китапны окъуп битирген сонъ, бизге икяе айтты»: у главной части подлежащее общее с придаточным
    (бабам), а голое имя прямо перед переходным глаголом — вастасыз шекилленмеген тамамлайыджы (не?), а не
    муптеда (пример для педагога, 26.11). Только когда в придаточном подлежащее есть, а глагол 3-го лица."""
    for k, c in enumerate(clauses):
        if k == 0 or c.subject is None or not c.predicate:
            continue
        prev = clauses[k - 1]
        subj = next((w for w in c.words if w.i == c.subject), None)
        verb = next((w for w in c.words if w.i == c.predicate[-1]), None)
        if (prev.subject is None or subj is None or verb is None or verb.pos != "VERB"
                or verb.person not in ("3", None) or subj.i + 1 != c.predicate[0] or subj.case
                or subj.pos != "NOUN" or (subj.a and len(subj.a.segments) > 1)):
            continue
        ps = _ru().parse(verb.ru_head or "")
        if not ps or "tran" not in ps[0].tag:
            continue
        subj.role, subj.detail = "тамамлайыджы", "вастасыз, шекилленмеген (не?)"
        c.subject = None
        c.notes.append("муптеда общий с предыдущей частью")


def _fix_oborot_pronoun(clauses: list[Clause]) -> None:
    """«Сен эр шейни бильген киби лаф этесинъ», «О бир шей олмагъан киби отура эди»: личное местоимение в начале
    оборота без личного сказуемого — подлежащее основной части, если совпадает с её сказуемым по лицу (1-е, 2-е) или
    у оборота есть своё подлежащее (27.11)."""
    for k, c in enumerate(clauses[:-1]):
        if c.kind != "таби" or not c.words or c.words[0].pos != "PRON" or c.words[0].case is not None:
            continue
        first = c.words[0]
        pv = next((w for w in c.words if c.predicate and w.i == c.predicate[-1]), None)
        n = clauses[k + 1]
        if pv is None or pv.person or n.kind != "баш" or n.subject is not None or not n.predicate:
            continue
        npv = next((w for w in n.words if w.i == n.predicate[-1]), None)
        pers = PERSONAL.get(first.lemma or "", "3")
        own = any(w is not first and w.case is None and (w.pos == "NOUN" or w.pos == "PRON" and w.lemma not in PERSONAL)
                  and w.role in ("муптеда", "тамамлайыджы") for w in c.words)
        if npv is not None and ((npv.person or "3") == pers and pers not in ("3", "3PL") or
                                (pers in ("3", "3PL") and (npv.person or "3") in ("3", "3PL") and own)):
            first.role, first.unsure, first.detail = "муптеда", False, "баш джумленинъ (основной части)"
            n.subject = first.i
            for w in c.words[1:]:
                if w.role in ("тамамлайыджы", "муптеда") and w.case is None and w.pos in ("NOUN", "PRON") and                     w.lemma not in PERSONAL:
                    w.role, w.unsure = "муптеда", False      # шей — подлежащее оборота
                    c.subject = w.i
                    break


def _fix_dep_subject(clauses: list[Clause]) -> None:
    """«Батыр Азизович махсус, къуруджыларгъа ярдым этейим деп, отпускагъа чыкъа»: в части с «деп» сказуемое
    1-го/2-го лица (чужая речь), а имя в начале с ним не согласовано — это подлежащее следующей главной части."""
    for k, c in enumerate(clauses[:-1]):
        if c.kind != "таби" or not c.link.startswith(("деп", "повеление", "желательное")):
            continue
        n = next((x for x in clauses[k + 1:] if x.kind == "баш"), None)
        pred = next((w for w in reversed(c.words) if w.i in c.predicate and w.form != "aux"), None)
        first = c.words[0]
        if n is None or (n.subject is not None and n.subject != first.i) or pred is None or                 pred.person in (None, "3", "3PL"):
            continue
        if first.case is None and first.pos == "NOUN" and first.role in ("тамамлайыджы", "муптеда", None):
            first.role, first.unsure, first.detail = "муптеда", False, ""
            n.subject = first.i
            for w in c.words[1:3]:
                if w.text[:1].isupper() and w.case is None and w.pos == "NOUN":
                    w.role, w.detail, w.unsure, w.head = "муптеда", "иляве (приложение)", False, first.i


def _merge_homogeneous(clauses: list[Clause]) -> list[Clause]:
    """«Фатиме … бурманы чыкъарды ве софрагъа къойып къапатты»: у следующей части нет своего подлежащего, сказуемое
    того же лица — это однородные сказуемые одной основы (осложнённое простое, syntax.md 11а), а не тизме (27.11)."""
    out: list[Clause] = []
    for c in clauses:
        prev = out[-1] if out else None
        if prev is None or prev.kind != "баш" or c.kind != "баш" or not c.predicate or not prev.predicate or \
                c.coord not in ("", "къошма"):
            out.append(c)
            continue
        by = {w.i: w for w in prev.words + c.words}
        pv, cv = by[prev.predicate[-1]], by[c.predicate[-1]]
        if pv.form == "aux" and len(prev.predicate) > 1:
            pv = by[prev.predicate[-2]]
        if cv.form == "aux" and len(c.predicate) > 1:
            cv = by[c.predicate[-2]]
        subj = by.get(c.subject) if c.subject is not None else None
        weak = subj is not None and subj.unsure and subj.text.lower() in ("о", "бу", "шу")
        same = pv.pos == "VERB" and cv.pos == "VERB" and pv.form == cv.form == "finite" and \
            (pv.person or "3") == (cv.person or "3")
        if not same and pv.pos == "VERB" and pv.form == "finite" and (pv.person or "3") in ("3", "3PL") and \
                cv.pos in ("ADJ", "NOUN") and not cv.case and c.coord == "къошма":
            same = True                     # …беджерелер ве … багълылар — именное однородное сказуемое
        own = any(w.case is None and w.pos in ("NOUN", "PRON") and w.role in ("муптеда", "тамамлайыджы") and
                  w.text.lower() not in DEMONSTR and w.i < cv.i and not w.detail.startswith("къошма фииль")
                  for w in c.words)   # «Кими ята, кими отура»
        if not same or (subj is not None and not weak) or own:
            out.append(c)
            continue
        if weak:                        # «шу тарзда»: указательное — определение, не подлежащее
            nx = next((w for w in c.words if w.i == subj.i + 1), None)
            subj.role, subj.unsure, subj.head = "айырыджы", False, (nx.i if nx else None)
        prev.words += c.words
        prev.predicate += c.predicate
        prev.notes += c.notes + [f"сойдаш хаберлер (однородные сказуемые): {pv.text} … {cv.text}"]
    return out


def _fix_predicative(c: Clause) -> None:
    """«Мен оджам»: при личном местоимении и без глагола слово с принадлежностью того же лица в конце — сказуемое
    (краткая сказуемость: оджа-м «я — учитель»), а не «мой учитель»."""
    ws = c.words
    if any(w.pos == "VERB" and w.form in ("finite", "cond") for w in ws):
        return
    pron = next((w for w in ws if w.pos == "PRON" and w.lemma in ("мен", "сен", "биз", "сиз") and w.case is None),
                None)
    if pron is None:
        return
    want = {"мен": "COP.1SG", "сен": "COP.2SG", "биз": "COP.1PL", "сиз": "COP.2PL"}[pron.lemma]
    last = ws[-1]
    tok: Token | None = getattr(last, "_tok", None)
    if tok is None or last is pron:
        return
    for a in tok.analyses:
        if a.segments and a.segments[-1].gloss == want:
            last.a = a
            _classify(last)
            return


# ------------------------------------------------------------------ предложение

@dataclass
class Parse:
    text: str
    words: list[Word]
    clauses: list[Clause]
    purpose: str = ""
    structure: str = ""
    schema: str = ""
    notes: list[str] = field(default_factory=list)


_TOKEN = re.compile(r"[а-яёъьА-ЯЁЪЬ]+(?:-[а-яёъьА-ЯЁЪЬ]+)*|[,;:]|\s[—–]\s")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s*\([^)]*\)\s*$", "", text.strip())          # источник в конце: (Ю. Б.)
    return [x for x in re.split(r"(?<=[.!?…])\s+(?=[А-ЯЁ«—-])", text) if x.strip()]


_D = r"[—–-]"
SPEECH_PATTERNS = [   # (схема § 16, регулярное выражение): a — слова автора до речи, p — речь, a2 — после
    ("А: «П» — а", re.compile(r"^(?P<a>[^«:]+?):\s*«(?P<p>[^»]+)»\s*[,.!?…]*\s*(?:" + _D + r"\s*(?P<a2>\S.*))?$")),
    ("А: — П, — а", re.compile(r"^(?P<a>[^«:]+?):\s*" + _D + r"\s+(?P<p>.+?)(?:[,!?…]\s*" + _D +
                                r"\s+(?P<a2>\S.*))?$")),
    ("«П» — а", re.compile(r"^«(?P<p>[^»]+)»\s*[,!?…]*\s*" + _D + r"\s*(?P<a2>\S.*)$")),
    ("— П, — а", re.compile(r"^" + _D + r"\s+(?P<p>.+?)[,!?…]\s*" + _D + r"\s+(?P<a2>" + SPEECH_VERB +
                            r"\b.*)$")),
    ("«П» деп", re.compile(r"^(?P<a>.*?)«(?P<p>[^»]+)»\s*[,!?…]*\s*(?P<a2>" + SPEECH_VERB + r"\b.*)$")),
]


def _speech_split(text: str) -> tuple[str, str, str] | None:
    """Прямая речь (кочюрильме лаф, syntax.md § 16): (слова автора, речь, схема) или None."""
    t = re.sub(r"[“„]", "«", text.strip()).replace("”", "»")
    if t.count('"') % 2 == 0 and '"' in t:
        parts = t.split('"')
        t = "".join(x + ("«" if n % 2 == 0 else "»") if n < len(parts) - 1 else x for n, x in enumerate(parts))
    for name, rx in SPEECH_PATTERNS:
        m = rx.match(t)
        if not m:
            continue
        a = (m.groupdict().get("a") or "").strip(" ,")
        a2 = (m.groupdict().get("a2") or "").strip()
        p = m.group("p").strip(" ,")
        if len(re.findall(r"[а-яё]+", p.lower())) < 2 and not a2:
            continue
        author = (a + (", " if a and a2 else "") + a2).strip()
        if not re.search(r"[а-яёА-ЯЁ]", author):
            continue
        if not author.endswith((".", "!", "?", "…")):
            author += "."
        if not p.endswith((".", "!", "?", "…")):
            p += "."
        return author, p, name
    return None


def _shift(p: "Parse", off: int, speech: bool) -> None:
    for w in p.words:
        w.i += off
        if w.head is not None:
            w.head += off
    for c in p.clauses:
        c.predicate = [i + off for i in c.predicate]
        c.subject = c.subject + off if c.subject is not None else None
        c.speech = speech


def parse(text: str) -> Parse:
    """Одно предложение (если в тексте несколько — разбирается первое; для текста — parse_text)."""
    text = re.sub(r"\s+", " ", text.strip())
    # «Сув кодекси»не, "…косьтергичи"нинъ — аффикс после кавычки принадлежит слову перед ней (27.11)
    text = re.sub(r"([а-яёъь])[»\"”’]([а-яёъь]{1,6})(?![а-яёъь])", r"\1\2»", text)
    text = re.sub(r"(?<=[а-яё])([ЪЬ])", lambda m: m.group(1).lower(), text)   # адамларнынЪ — распознавание (27.11)
    text = re.sub(r"(?<=[а-яё,] )Ве(?= [а-яё])", "ве", text)                       # тахта Ве агъач
    text = text.replace("‘", "«").replace("’", "»").replace("“", "«").replace("”", "»")   # О манъа: ‘…’ — деди
    sents = split_sentences(text)
    text = sents[0] if sents else text
    sp = _speech_split(text)
    if sp is not None:
        author, speech, scheme = sp
        pa, ps = _parse_one(author), _parse_one(speech)
        _shift(pa, 0, False)
        _shift(ps, len(pa.words), True)
        p = Parse(text, pa.words + ps.words, pa.clauses + ps.clauses, purpose=pa.purpose)
        p.structure = (f"кочюрильме лаф (прямая речь), схема «{scheme}». Сёзлер муэллифнинъ (слова автора): "
                       f"{pa.structure}. Кочюрильме лаф: {ps.structure}")
        p.schema = f"{pa.schema} + «{ps.schema}»"
        p.notes = pa.notes + ps.notes
        return p
    return _parse_one(text)


def _parse_one(text: str) -> Parse:
    text = re.sub(r"\([^)]*\)", " ", text)
    s = analyze_sentence(text)
    words: list[Word] = []
    toks = iter(s.tokens)
    quotes = [(a.start(), a.end()) for a in re.finditer(r"«[^»]*»", text)]
    for m in _TOKEN.finditer(text):
        t = m.group(0)
        if t in ",;:":
            if words:
                words[-1].comma = True
                if t == ":":
                    words[-1].colon = True     # type: ignore[attr-defined]
            continue
        if t.strip() in "—–":
            if words:
                words[-1].dash = True
            continue
        tok = next(toks, None)
        w = Word(len(words), t, tok.best if tok else None)
        if tok and t.lower() in PRED_WORDS | set(POSTP) | INTRO:
            # служебное слово как есть (керек — «нужно», а не повелительное от «керекмек»)
            bare = next((a for a in tok.analyses if a.lemma == t.lower() and len(a.segments) == 1), None)
            if bare is not None:
                w.a = bare
        w._tok = tok                           # type: ignore[attr-defined]
        w.quoted = any(a < m.start() < b for a, b in quotes)   # type: ignore[attr-defined]
        _classify(w, pair_ne=len(re.findall(r"(?<![а-яё])не(?![а-яё])", text.lower())) > 1)
        if t.lower() == "кес" and words and words[-1].text.lower() == "эр":
            w.pos, w.form, w.person = "PRON", "", None      # эр кес — «каждый», не повелительное «режь»
        words.append(w)
    _fix_words(words)
    _fix_clause_end(words)
    clauses = _split(words)
    for c in clauses:
        _fix_predicative(c)
        _fix_imperative(c, text.strip().endswith("!"))
        c.predicate = _predicate_of(c.words)
        for cp in s.compounds:          # алып кетти, бармакъ керек, яза биле — одно сказуемое
            if cp.end in c.predicate and cp.start not in c.predicate and cp.start in {w.i for w in c.words}:
                c.predicate.insert(0, cp.start)
    for k, c in enumerate(clauses):
        _sub_type(c, clauses[k + 1] if k + 1 < len(clauses) else None)
    for k, c in enumerate(clauses):            # …шунда ки, [пока работал,] [словари перебрал] — ки-вид у этой части
        saved = getattr(c, "ki_saved", None)
        if saved and c.sub_type != saved[0]:
            nx = next((x for x in clauses[k + 1:] if x.kind == "баш"), None)
            if nx is not None:
                nx.kind, (nx.sub_type, nx.link) = "таби", saved
    for c in clauses:
        _roles(c)
    by_w = {w.i: w for w in words}
    for cp in s.compounds:                     # тюше башладылар, джайдыра берип — первая часть в роли второй (27.11)
        a, b = by_w.get(cp.start), by_w.get(cp.end)
        if a is not None and b is not None and a.role is None and b.role is not None:
            a.role, a.detail, a.head = b.role, "къошма фииль", b.i
    for c in clauses:                          # «козьде тута да, …»: личный глагол перед да/де — однородное сказуемое
        for k, w in enumerate(c.words[:-1]):
            if w.role is None and w.pos == "VERB" and w.form == "finite" and                     c.words[k + 1].text.lower() in ("да", "де"):
                w.role, w.detail = "хабер", "сойдаш хабер (однородное)"
                if w.i not in c.predicate:
                    c.predicate.insert(0, w.i)
    for k, c in enumerate(clauses[1:], 1):     # ойле … ки: «ойле» — обстоятельство образа действия главного (§ 48)
        if c.link == "ойле … ки":
            pv = clauses[k - 1]
            for w in pv.words:
                if w.text.lower() in ("ойле", "шойле", "бойле"):
                    w.role, w.detail, w.unsure = "ал", "тарз (насыл? — коррелят «ойле … ки»)", False
                    w.head = pv.predicate[-1] if pv.predicate else None
    _fix_shared_subject(clauses)
    _fix_dep_subject(clauses)
    _fix_oborot_pronoun(clauses)
    # обращение в конце: «Бар кет энди, масхара!» — одно имя после запятой за повелительной/восклицательной частью
    if len(clauses) > 1:
        last, prv = clauses[-1], clauses[-2]
        cw = [w for w in last.words if w.pos not in ("PRCL", "CONJ")]
        pv = next((w for w in prv.words if prv.predicate and w.i == prv.predicate[-1]), None)
        imper = pv is not None and (any(g.startswith(("IMP", "HORT")) for g in pv.glosses) or
                                    pv.pos == "VERB" and pv.form == "finite" and not pv.glosses)
        if len(cw) == 1 and cw[0].pos == "NOUN" and cw[0].case is None and                 (imper or text.rstrip().endswith(("!", "?")) or cw[0].text[:1].isupper() and pv is not None
                 and pv.person in ("1SG", "2SG", "1PL", "2PL")) and prv.words and prv.words[-1].comma:
            cw[0].role, cw[0].detail = "хитап", "сонъунда (в конце)"
            prv.words += last.words
            clauses = clauses[:-1]
    clauses = _merge_homogeneous(clauses)
    p = Parse(text, words, clauses)
    _describe(p)
    return p


def _describe(p: Parse) -> None:
    t = p.text.strip()
    preds = [w for c in p.clauses for w in c.words if w.i in c.predicate]
    if t.endswith("?") or any("Q" in w.glosses for w in p.words) or any(w.text.lower() in ("ми", "мы") for w in p.words):
        p.purpose = "суаль (вопросительное)"
    elif any(w.form == "finite" and any(g.startswith(("IMP", "HORT")) for g in w.glosses) for w in preds) or \
            (preds and preds[-1].form == "finite" and preds[-1].person == "2SG" and not preds[-1].glosses):
        p.purpose = "эмир (побудительное)"
    else:
        p.purpose = "икяе (повествовательное)"
    if t.endswith("!"):
        p.purpose += ", нида (восклицательное)"
    if len(p.clauses) == 1:
        c = p.clauses[0]
        p.structure = "адий джумле (простое): " + _simple_kind(c)
        notes = [n for n in c.notes]
        if any(w.role == "хитап" for w in c.words):
            notes.append("хитап (обращение)")
        if any(w.role == "кириш сёз" for w in c.words):
            notes.append("кириш сёз (вводное слово)")
        if notes:
            p.structure += "; муреккеплешкен (осложнённое): " + "; ".join(notes)
    else:
        subs = [c for c in p.clauses if c.kind == "таби"]
        mains = [c for c in p.clauses if c.kind == "баш"]
        if subs and len(mains) <= 1 and len(subs) == 1:
            s = subs[0]
            p.structure = f"табили муреккеп джумле (сложноподчинённое): {s.sub_type} табили, связь — {s.link}"
        elif subs:
            p.structure = (f"чокъ джумлеси олгъан муреккеп джумле (многочленное): таби — " +
                           ", ".join(f"{c.sub_type} ({c.link})" for c in subs) +
                           (f"; баш — {len(mains)}" if len(mains) > 1 else ""))
        else:
            coords = [c.coord for c in p.clauses[1:]]
            if all(coords):
                p.structure = "багълайыджылы тизме муреккеп джумле (союзное сложносочинённое): " + \
                    ", ".join(sorted(set(coords)))
            elif not any(coords):
                p.structure = "багълайыджысыз тизме муреккеп джумле (бессоюзное сложносочинённое)"
            else:
                p.structure = "тизме муреккеп джумле: часть союзная (" + \
                    ", ".join(sorted({x for x in coords if x})) + "), часть бессоюзная"
    parts = []
    for c in p.clauses:
        mark = c.link.split(" (")[0] if c.kind == "таби" else ""
        parts.append(f"[{c.kind}" + (f" ({mark})" if mark else "") + "]")
    seps = []
    for k, c in enumerate(p.clauses[1:], 1):
        seps.append(" → " if p.clauses[k - 1].kind == "таби" and c.kind == "баш" else
                    " ← " if p.clauses[k - 1].kind == "баш" and c.kind == "таби" else ", ")
    p.schema = parts[0] + "".join(s + q for s, q in zip(seps, parts[1:]))


def _simple_kind(c: Clause) -> str:
    pred = next((w for w in c.words if w.i in c.predicate), None)
    secondary = any(w.role in ("айырыджы", "тамамлайыджы", "ал") for w in c.words)
    spread = "кениш (распространённое)" if secondary else "кениш олмагъан (нераспространённое)"
    if c.subject is not None:
        return "эки составлы (двусоставное), " + spread
    if pred is None:
        return "бир составлы: адлав (назывное), " + spread
    if pred.pos != "VERB" and not pred.person:
        return "бир составлы: адлав (назывное), " + spread
    modal = any(w.lemma in ("керек", "лязим", "мумкюн", "мумкин") for w in c.words if w.i in c.predicate)
    if modal or "IMPOS" in pred.glosses or "PASS" in pred.glosses and not pred.person:
        kind = "шахыссыз (безличное)"
    elif pred.person in ("1SG", "2SG", "1PL", "2PL"):
        kind = "белли шахыслы (определённо-личное)"
    elif pred.person == "3PL":
        kind = "бельгисиз шахыслы (неопределённо-личное)"
    else:
        kind = "шахыслы, муптеда опущено (неполное?)"
    return f"бир составлы: {kind}, " + spread


def format_parse(p: Parse) -> str:
    out = [p.text, f"  Цель высказывания: {p.purpose}", f"  Строение: {p.structure}"]
    if len(p.clauses) > 1:
        out.append(f"  Схема: {p.schema}")
    for n, c in enumerate(p.clauses, 1):
        head = f"  [{n}] {c.kind} джумле"
        if c.kind == "таби":
            head += f" — {c.sub_type}, связь: {c.link}"
        elif c.coord:
            head += f" — тизме ({c.coord})"
        if len(p.clauses) > 1:
            head += ": " + _simple_kind(c)
        out.append(head + f": «{c.text}»")
        for w in c.words:
            hd = f" → {p.words[w.head].text}" if w.head is not None else ""
            out.append(f"      {w.text:<18} {w.role_text()}{hd}")
        for note in c.notes if len(p.clauses) > 1 else []:
            out.append(f"      · {note}")
    return "\n".join(out)


def parse_text(text: str) -> list[Parse]:
    return [parse(x) for x in split_sentences(text)]


def main():
    sys.stdout.reconfigure(encoding="utf-8")       # type: ignore[attr-defined]
    text = " ".join(sys.argv[1:]) or "Эгер ягъмур ягъса, биз эвде отурырмыз."
    for p in parse_text(text):
        print(format_parse(p))
        print()


if __name__ == "__main__":
    main()
