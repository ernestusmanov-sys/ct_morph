"""
Морфотактика крымскотатарского: какие аффиксы, в каком порядке, с какими вариантами.

Аффикс задан шаблоном с архифонемами — из него разворачиваются все варианты:
  A  а / е                    (задний / передний ряд)
  I  ы, у / и, ю              (узкая гласная; огублённые варианты тоже допускаются — их выберет обучение)
  D  д / т                    (т — после глухой)
  G  гъ, къ / г, к            (къ, к — после глухой)
  K  къ / к                   (без чередования по звонкости)
  J  дж / ч                   (ч — после глухой)
Префиксы шаблона: «V:» — только после гласной, «C:» — только после согласной.

Состояния — позиции в слове. Разбор идёт слева направо от основы: из состояния можно взять аффикс, у
которого оно в списке `frm`, и перейти в `to`. Любое состояние может быть концом слова.
Вес аффикса (`w`) — априорная правдоподобность до обучения: 1 — обычный, меньше — редкий или спорный.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from .orth import BACK, FRONT

N_STEM = ["N0"]
N_ANY = ["N0", "NPL", "NPOSS", "NPOSS3", "NCASE"]


@dataclass(frozen=True)
class Morph:
    id: str
    gloss: str          # краткая глосса: PL, POSS.1SG, PST, …
    ru: str             # по-русски, для вывода
    templates: tuple[str, ...]
    frm: tuple[str, ...]
    to: str
    w: float = 1.0


@dataclass(frozen=True)
class Allomorph:
    text: str
    morph: Morph
    back: bool | None          # ряд гласных варианта (None — не важен)
    voiceless: bool | None     # True — вариант после глухой, False — после звонкой/гласной, None — не важен
    after: str | None          # "V" / "C" / None


def M(id, gloss, ru, templates, frm, to, w=1.0) -> Morph:
    return Morph(id, gloss, ru, tuple(templates.split()), tuple(frm), to, w)


MORPHS: list[Morph] = [
    # ---------------------------------------------------------------- имя: словообразование (N → N)
    M("der.lyq", "ABST", "отвлечённое сущ. (-лыкъ)", "lIK", N_STEM, "N0"),
    M("der.ly", "ADJ.HAVING", "имеющий (-лы)", "lI", N_STEM, "N0"),
    M("der.syz", "ADJ.WITHOUT", "не имеющий (-сыз)", "sIz", N_STEM, "N0"),
    M("der.dzhy", "AGENT", "деятель (-джы)", "JI", N_STEM, "N0"),
    # орфографический словарь Меметова, § 24 д, е: у -даш только звонкая форма (аякъдаш, курсдаш, койдеш),
    # у -чыкъ/-чик только глухая (сапчыкъ, мектепчик, азбарчыкъ, огъланчыкъ)
    M("der.dash", "COMIT", "со-, товарищ (-даш)", "дAш", N_STEM, "N0", 0.4),
    M("der.chyq", "DIM", "уменьшительное (-чыкъ)", "чIK", N_STEM, "N0", 0.4),
    M("der.ki", "KI", "относительное (-ки)", "ки", ["NCASE", "N0"], "N0", 0.6),
    # -ки с местоименным н перед падежом, как после -сы: сенинъки-нден, озюнъки-ни, оларнынъки-нден (Меметов)
    M("der.ki.n", "KI", "относительное (-ки)", "ки", ["NCASE"], "NPOSS3", 0.1),   # только после падежа: «воробей-ки-н» (фамилии) не брать
    M("der.iy", "ADJ.REL", "относительное прил. (-ий)", "C:ий V:вий", N_STEM, "N0", 0.3),
    M("der.raq", "COMPAR", "сравнительная степень (-ракъ)", "V:рAK C:IрAK C:рAK", N_STEM, "N0", 0.3),
    # имя → глагол
    M("der.la", "VBZ", "глагол от имени (-ла)", "lA", N_STEM, "V0"),
    M("der.ay", "VBZ.BECOME", "становиться (-ай)", "Aй", N_STEM, "V0", 0.3),
    # ---------------------------------------------------------------- имя: словоизменение
    M("pl", "PL", "мн. число", "lAр", N_STEM, "NPL"),
    M("poss.1sg", "POSS.1SG", "мой", "C:Iм V:м", ["N0", "NPL"], "NPOSS"),
    M("poss.2sg", "POSS.2SG", "твой", "C:Iнъ V:нъ", ["N0", "NPL"], "NPOSS"),
    M("poss.3", "POSS.3", "его/их", "C:I V:сI", ["N0", "NPL"], "NPOSS3"),
    M("poss.1pl", "POSS.1PL", "наш", "C:ImIz V:mIz", ["N0", "NPL"], "NPOSS"),
    M("poss.2pl", "POSS.2PL", "ваш", "C:IнъIz V:нъIz", ["N0", "NPL"], "NPOSS"),
    M("gen", "GEN", "род. падеж", "нIнъ", ["N0", "NPL", "NPOSS", "NPOSS3"], "NCASE"),
    M("acc", "ACC", "вин. падеж", "нI", ["N0", "NPL", "NPOSS", "NPOSS3"], "NCASE"),
    M("acc.short", "ACC", "вин. падеж (краткий -н)", "н", ["NPOSS3"], "NCASE", 0.3),
    M("dat", "DAT", "дат. падеж", "GA", ["N0", "NPL", "NPOSS"], "NCASE"),
    M("dat.poss", "DAT", "дат. падеж", "A", ["NPOSS"], "NCASE", 0.7),
    M("dat.poss3", "DAT", "дат. падеж", "нA", ["NPOSS3"], "NCASE"),
    M("loc", "LOC", "мест. падеж", "DA", ["N0", "NPL", "NPOSS"], "NCASE"),
    # разделительные числительные -ар/-ер, -шар/-шер (бинъер, юзер, бешер; учебник 6 кл., урок 72) — только у
    # числительных: у прочих имён разбор штрафуется в analyzer.py (NUMERALS). 24.11.
    M("distr", "DISTR", "по (-ар/-шар)", "C:Aр V:шAр", ["N0"], "END", 0.001),
    M("loc.poss3", "LOC", "мест. падеж", "ндA", ["NPOSS3"], "NCASE"),
    M("abl", "ABL", "исх. падеж", "DAн", ["N0", "NPL", "NPOSS"], "NCASE"),
    M("abl.poss3", "ABL", "исх. падеж", "ндAн", ["NPOSS3"], "NCASE"),
    M("instr", "INS", "с, вместе с (-нен)", "нен V:йнен", N_ANY, "NCASE", 0.3),
    # «-ле/-йле» — «иле» (с, вместе с) с выпавшей гласной, без гармонии: къуванчле, бабасыйле, эмджесийле. По «Правопису»
    # 2025 §65.1 после согласной слитно допустимо (къаламле, тренле), после гласной — только раздельно (бабасы иле);
    # §12.4: бабасыйле, онынъле — поэтические. Разбираем, т. к. в корпусе есть. Вес маленький: на -ле кончаются глагольные основы (сёйле, ишле) — пусть решает корпус.
    M("instr.le", "INS", "с, вместе с (-ле, из иле)", "C:ле V:йле", N_ANY, "NCASE", 0.02),
    # «-чюн» — «ичюн» (для, ради) с выпавшей гласной: айтмакъчюн, олмакъчюн; норма — раздельно (§12.4), слитно — поэт.
    M("postp.chun", "FOR", "для, ради (-чюн, из ичюн)", "чюн", ["N0", "NPOSS", "NPOSS3"], "END", 0.02),
    # «до» (-гъадже/-гедже: вакъыткъадже, акъшамгъадже, сонъунадже) — вторая гласная всегда «е»
    M("term", "TERM", "до (-гъадже)", "GAдже", ["N0", "NPL"], "NCASE", 0.5),
    M("term.poss", "TERM", "до (-адже)", "нAдже Aдже", ["NPOSS", "NPOSS3"], "NCASE", 0.4),
    M("equ", "EQU", "как, подобно (-дай)", "DAй", ["N0", "NPL", "NPOSS", "NPOSS3"], "NCASE", 0.4),
    M("manner", "MANNER", "по-, как (-джа)", "JA", ["N0", "NPL", "NPOSS", "NPOSS3"], "NCASE", 0.6),
    # сказуемость при имени (я — …, ты — …)
    # «-ым» у имени почти всегда «мой» (эвим, къартбабам) — сказуемость 1 л. ед. ч. только «-ман»
    M("pred.1sg", "COP.1SG", "я (есть)", "мAн", N_ANY, "NPRED", 0.5),
    # краткая сказуемость 1 л. ед.: мен оджам, достым, сойым, эдипим — всегда негубная, без озвончения и йотации
    # (учебник 6 кл., урок 36); совпадает по виду с принадлежностью 1 л., поэтому вес малый — выбор по контексту. 24.11.
    M("pred.1sg.short", "COP.1SG", "я (есть) (-ым)", "C:Iм V:м", N_ANY, "NPRED", 0.001),
    M("pred.2sg", "COP.2SG", "ты (есть)", "sIнъ", N_ANY, "NPRED"),
    M("pred.1pl", "COP.1PL", "мы (есть)", "mIz", N_ANY, "NPRED"),
    M("pred.2pl", "COP.2PL", "вы (есть)", "sIнъIz", N_ANY, "NPRED"),
    M("pred.3", "COP.3", "есть (-дыр)", "DIр", N_ANY, "NPRED", 0.7),
    # после гласной — стяжение с «эди»: кунеши эди → кунешийди, бала эди → балайды
    M("cop.pst", "COP.PST", "был (-ды)", "DI V:йдI", N_ANY, "VPAST", 0.6),
    # ---------------------------------------------------------------- глагол: залоги (повторяются)
    M("refl", "REFL", "возвратный", "C:Iн V:н", ["V0", "VVOICE"], "VVOICE"),
    M("recip", "RECP", "взаимный", "C:Iш V:ш", ["V0", "VVOICE"], "VVOICE"),
    M("caus", "CAUS", "понудительный", "DIр V:т C:Iр GIz C:Aр", ["V0", "VVOICE"], "VVOICE"),
    M("pass", "PASS", "страдательный", "C:Iл C:Iль V:л", ["V0", "VVOICE"], "VVOICE"),
    M("abil", "ABIL", "мочь (-ал)", "C:Aл V:йAл", ["V0", "VVOICE"], "VVOICE", 0.3),
    M("neg", "NEG", "отрицание", "mA", ["V0", "VVOICE"], "VNEG"),
    # невозможность (-ама-/-йама-): чыкъар-ама-ды-м «не смог вынуть», окъу-яма-й-ым «не могу прочесть»
    M("impos", "IMPOS", "не мочь (-ама)", "C:AmA V:йAmA", ["V0", "VVOICE"], "VNEG", 0.5),
    # ---------------------------------------------------------------- глагол: неличные формы
    M("inf", "INF", "инфинитив", "mAK", ["V0", "VVOICE", "VNEG"], "END"),
    M("inf.chun", "INF.FOR", "чтобы (-макъчюн)", "mAKчюн", ["V0", "VVOICE", "VNEG"], "END", 0.05),
    # инфинитив склоняется как имя: этмекни, окъумакътан, язмакънынъ
    M("inf.n", "INF", "инфинитив (склоняемый)", "mAK", ["V0", "VVOICE", "VNEG"], "NPL", 0.3),
    M("inf.dat", "INF.DAT", "чтобы (-магъа)", "mAGA", ["V0", "VVOICE", "VNEG"], "END", 0.7),
    M("vn.ma", "VN", "действие (-ма)", "mA", ["V0", "VVOICE", "VNEG"], "N0", 0.6),
    M("vn.uv", "VN", "действие (-ув)", "C:Iв V:в", ["V0", "VVOICE"], "N0", 0.6),
    M("vn.ysh", "VN", "действие (-ыш)", "C:Iш V:ш", ["V0", "VVOICE"], "N0", 0.4),
    # деятель от глагола (-ыджы/-йыджы): окъу-йыджы, огъраш-ыджы, чыкъар-ыджы, эт-иджи
    M("agent.v", "AGENT.V", "делающий (-ыджы)", "C:IджI V:йIджI", ["V0", "VVOICE", "VNEG"], "N0", 0.5),
    M("ptcp.pst", "PTCP.PST", "причастие прош. (-гъан)", "GAн", ["V0", "VVOICE", "VNEG", "VPROG"], "N0"),  # кете-ят-къан
    M("ptcp.fut", "FUT", "будущее (-аджакъ)", "C:AджAK V:йджAK", ["V0", "VVOICE", "VNEG"], "N0"),
    M("fut.1sg", "FUT.1SG", "буду (-аджам)", "C:AджAм V:йджAм", ["V0", "VVOICE", "VNEG"], "END"),
    M("fut.2sg", "FUT.2SG", "будешь (-аджанъ)", "C:AджAнъ V:йджAнъ", ["V0", "VVOICE", "VNEG"], "END", 0.6),
    M("aor", "AOR", "обычное (-ыр)", "C:Iр C:Aр V:р", ["V0", "VVOICE"], "N0"),
    # обычное время, 1 л. ед.: барыр-ым, къайтар-ым, кетирир-им «вернусь, принесу» — не «мой» (-ым принадлежности)
    M("aor.1sg", "AOR.1SG", "(с)делаю (-ырым)", "C:IрIм C:AрIм V:рIм", ["V0", "VVOICE"], "END", 0.05),
    M("aor.neg", "AOR.NEG", "не (бывает) (-маз)", "mAз", ["V0", "VVOICE"], "N0"),
    M("aor.neg.1sg", "AOR.NEG.1SG", "не буду (-мам)", "mAм", ["V0", "VVOICE"], "END", 0.6),
    M("aor.neg.1pl", "AOR.NEG.1PL", "не будем (-мамыз)", "mAmIz", ["V0", "VVOICE"], "END", 0.6),  # аямамыз, бармамыз
    # «не мочь» в отрицательном аористе: тап-ама-з, айт-ама-м, отур-ама-мыз, бар-ама-мыз (Меметов, морфология
    # глагола; в корпусе ~380 форм не разбиралось, «тапамады» получало лемму «тапамамакъ»)
    M("impos.aor", "IMPOS.AOR.NEG", "не может (-амаз)", "C:AmAз V:йAmAз", ["V0", "VVOICE"], "N0", 0.1),
    M("impos.aor.1sg", "IMPOS.AOR.NEG.1SG", "не могу (-амам)", "C:AmAм V:йAmAм", ["V0", "VVOICE"], "END", 0.1),
    M("impos.aor.1pl", "IMPOS.AOR.NEG.1PL", "не можем (-амамыз)", "C:AmAmIz V:йAmAmIz", ["V0", "VVOICE"], "END", 0.1),
    M("evid", "EVID", "оказывается (-мыш)", "mIш", ["V0", "VVOICE", "VNEG"], "N0", 0.4),
    M("necess", "NECESS", "должен (-малы)", "mAlI", ["V0", "VVOICE", "VNEG"], "N0"),
    M("cvb.ip", "CVB", "деепр. (-ып)", "C:Iп V:п", ["V0", "VVOICE", "VNEG"], "END"),
    M("cvb.arak", "CVB.ARAK", "деепр. (-аракъ)", "C:AрAK V:йAрAK", ["V0", "VVOICE", "VNEG"], "END", 0.4),
    # отрицательное деепричастие: -майып/-мейип (токътамайып, индемейип); после основы на гласную без отрицания — «-п»
    M("cvb.neg", "CVB", "деепр. (-майып)", "йIп", ["VNEG"], "END", 0.6),
    # «пока не, до тех пор как» (-гъандже/-гендже: тургъандже, олгъандже, чыкъкъандже) — вторая гласная всегда «е»
    M("cvb.irken", "CVB.WHILE", "когда, в то время как (-ыркен)", "C:Iркен C:Aркен V:ркен", ["V0", "VVOICE"],
      "END", 1.0),   # барыркен, динълеркен, язаркен — обычное время + неизменяемое -кен
    M("cvb.gandzhe", "CVB.UNTIL", "пока, до тех пор как (-гъандже)", "GAндже", ["V0", "VVOICE", "VNEG"], "END", 0.5),
    M("cvb.madan", "CVB.WITHOUT", "не (с)делав (-мадан)", "mADAн", ["V0", "VVOICE"], "END", 0.6),
    # «пока не (сделает)» -майынджа/-мейиндже: алмайынджа, корьмейиндже — учебник 7 кл. (Меметов, Алиева, урок 51:
    # алфииль япыджы ялгъамалар -май, -майынджа, -маздан); в корпусе алмайынджа, бармайынджа и др. 24.11.
    M("cvb.mayindzha", "CVB.UNTIL.NEG", "пока не (-майынджа)", "mAйIнджA", ["V0", "VVOICE"], "END", 0.001),
    # ---------------------------------------------------------------- глагол: личные формы
    M("prs", "PRS", "настоящее (-а)", "C:A V:й", ["V0", "VVOICE", "VNEG", "VPROG"], "VPRES"),
    M("prog", "PROG", "длительное (-ят)", "йат", ["VPRES"], "VPROG", 0.5),  # «-ят» без гармонии: келеят, кетеят
    M("prog.makta", "PROG", "длительное (-макъта)", "mAKтA", ["V0", "VVOICE", "VNEG"], "VPRES", 0.5),
    M("pst", "PST", "прошедшее (-ды)", "DI", ["V0", "VVOICE", "VNEG", "VPROG"], "VPAST"),
    M("cond", "COND", "условное (-са)", "sA", ["V0", "VVOICE", "VNEG", "N0", "NPL", "NPOSS3"], "VPAST"),
    M("opt", "OPT", "пусть бы (-гъай)", "GAй", ["V0", "VVOICE", "VNEG"], "END", 0.4),
    # условное + эди слитно (э → й): корьсейди, кельсейди, олсайды «если бы» — Меметов, практикум 1984, § 90;
    # учебник 7 кл. (истек мейили: олсайды баарь). Дальше — окончания прошедшего: корьсейдим, олсайдыкъ. 24.11.
    M("cond.idi", "COND.PST", "если бы (-сайды)", "sAйDI", ["V0", "VVOICE", "VNEG"], "VPAST", 0.001),
    M("hort.1sg", "HORT.1SG", "давай я (-айым)", "C:AйIм V:йIм", ["V0", "VVOICE", "VNEG"], "END"),
    M("hort.1pl", "HORT.1PL", "давайте (-айыкъ)", "C:AйIK V:йIK", ["V0", "VVOICE", "VNEG"], "END"),
    M("imp.3", "IMP.3", "пусть (-сын)", "sIн", ["V0", "VVOICE", "VNEG"], "VIMP3"),
    M("imp.2pl", "IMP.2PL", "(сделайте) (-ынъыз)", "C:IнъIz V:нъIz", ["V0", "VVOICE", "VNEG"], "END"),
    # краткая форма 2 л. мн. «-ынъ» (без -ыз): в заданиях учебников — анълатынъ, ольчештиринъ, корьсетинъ
    # (Акъмоллаев, «Амелият»: анълатынъ 74, ольчештиринъ 34); в корпусе анълатынъ 55, айтынъ 62, бакъынъ 26
    # (полная чаще: айтынъыз 296). Вес низкий: у имён «-ынъ» — принадлежность 2 л. ед. (язынъ «твоё лето»). 23.11.
    M("imp.2pl.short", "IMP.2PL", "(сделайте) (-ынъ)", "C:Iнъ V:нъ", ["V0", "VVOICE", "VNEG"], "END", 0.05),
    # «-сана/-сене» — 2 л. ед. повелит. с оттенком просьбы/побуждения: айтсана, бакъсана, кельсене; вариант с нъ
    # (берсенъе, отурсанъа) тоже встречается. В корпусе айтсана 3, бакъсана 2, берсенъе 1 — раньше разбирались
    # как «айтсан» + PRS или UNK. Пункт «-сана/-сене» плана 19.11.
    M("imp.2sg.sana", "IMP.2SG.EMPH", "(сделай)-ка (-сана)", "sAнA", ["V0", "VVOICE", "VNEG"], "END", 0.01),
    M("imp.2sg.sanha", "IMP.2SG.EMPH", "(сделай)-ка (-санъа)", "sAнъA", ["V0", "VVOICE", "VNEG"], "END", 0.005),
    # окончания лица: после настоящего (-а)
    M("prs.1sg", "1SG", "я", "V:м C:Iм", ["VPRES"], "END"),   # бара-м, окъу-й-ым
    M("prs.2sg", "2SG", "ты", "sIнъ", ["VPRES"], "END"),
    M("prs.1pl", "1PL", "мы", "mIz", ["VPRES"], "END"),
    M("prs.2pl", "2PL", "вы", "sIнъIz", ["VPRES"], "END"),
    M("prs.2pl.short", "2PL", "вы (разг. -сыз)", "sIz", ["VPRES"], "END", 0.5),   # билесиз, истемейсиз
    M("prs.3pl", "3PL", "они", "lAр", ["VPRES"], "END"),
    # после прошедшего (-ды) и условного (-са)
    M("pst.1sg", "1SG", "я", "м", ["VPAST"], "END"),
    M("pst.2sg", "2SG", "ты", "нъ", ["VPAST"], "END"),
    M("pst.1pl", "1PL", "мы", "K", ["VPAST"], "END"),
    M("pst.2pl", "2PL", "вы", "нъIz", ["VPAST"], "END"),
    M("pst.3pl", "3PL", "они", "lAр", ["VPAST", "VIMP3"], "END"),
    # ---------------------------------------------------------------- вопрос — после чего угодно
    M("q", "Q", "вопрос (-мы)", "mI", ["N0", "NPL", "NPOSS", "NPOSS3", "NCASE", "NPRED", "VPAST", "VPRES", "END",
                                       "V0", "VNEG"], "Q", 0.5),
    # Частицы-аффиксы (ялгъама дереджеликлер), учебник 7 кл., урок 64: -мы, -чы, -дыр пишутся слитно.
    # -дыр после настоящего — предположение/уверенность: юкълайдыр «наверно, спит», биледир, келедир.
    M("prs.dir", "PTCL.DIR", "(наверное) (-дыр после наст.)", "DIр", ["VPRES"], "END", 0.3),
    # -чы/-чи — смягчённое побуждение после повелительного: айтчы, бакъайымчы, келинъизчи, айтынъызчы.
    M("imp.chi", "IMP.2SG.EMPH", "(сделай)-ка (-чы)", "чI", ["V0", "VVOICE", "VNEG"], "END", 0.001),
    M("hort.1sg.chi", "HORT.1SG.EMPH", "давай-ка я (-айымчы)", "C:AйIмчI V:йIмчI", ["V0", "VVOICE", "VNEG"], "END", 0.001),
    M("imp.2pl.chi", "IMP.2PL.EMPH", "(сделайте)-ка (-ынъызчы)", "C:IнъIzчI V:нъIzчI", ["V0", "VVOICE", "VNEG"],
      "END", 0.001),
]

STATES = sorted({s for m in MORPHS for s in m.frm} | {m.to for m in MORPHS})


def _expand(template: str) -> list[tuple[str, bool | None, bool | None, str | None]]:
    after = None
    if template[:2] in ("V:", "C:"):
        after, template = template[0], template[2:]
    # латиница в шаблоне — для удобства набора (l, s, m, z, n)
    template = template.translate(str.maketrans({"l": "л", "s": "с", "m": "м", "z": "з", "n": "н"}))
    out = []
    for back in (True, False):
        for voiceless0 in (False, True):
            choices = []
            for i, ch in enumerate(template):
                # от конца основы зависит только первый звук аффикса; внутренний д/гъ/дж — по соседнему звуку
                # внутри аффикса (-магъа, -мадан: после гласной звонкий)
                voiceless = voiceless0 if i == 0 else template[i - 1] in "пткфсшчхцщ"
                if ch == "A":
                    choices.append(["а"] if back else ["е"])
                elif ch == "I":
                    choices.append(["ы", "у"] if back else ["и", "ю"])
                elif ch == "D":
                    choices.append(["т" if voiceless else "д"])
                elif ch == "G":
                    choices.append([("къ" if voiceless else "гъ") if back else ("к" if voiceless else "г")])
                elif ch == "K":
                    choices.append(["къ" if back else "к"])
                elif ch == "J":
                    choices.append(["ч" if voiceless else "дж"])
                else:
                    choices.append([ch])
            for combo in product(*choices):
                out.append(("".join(combo), back, voiceless0, after))
    # Убрать признаки, которые у варианта не проявились (нет гармонии / нет звонкости).
    res = {}
    for text, back, voiceless, aft in out:
        has_harm = any(ch in template for ch in "AIGK")
        has_voice = template[:1] in ("D", "G", "J")
        key = (text, aft)
        b = back if has_harm else None
        v = voiceless if has_voice else None
        if key in res and res[key] != (b, v):
            prev = res[key]
            b = b if prev[0] == b else None
            v = v if prev[1] == v else None
        res[key] = (b, v)
    return [(t, b, v, a) for (t, a), (b, v) in res.items()]


def allomorphs() -> dict[str, list[Allomorph]]:
    """Варианты аффиксов по состояниям-источникам."""
    by_state: dict[str, list[Allomorph]] = {s: [] for s in STATES}
    for m in MORPHS:
        variants = []
        for t in m.templates:
            for text, back, voiceless, after in _expand(t):
                variants.append(Allomorph(text, m, back, voiceless, after))
        for s in m.frm:
            by_state[s].extend(variants)
    for s in by_state:
        by_state[s].sort(key=lambda a: -len(a.text))
    return by_state


assert BACK and FRONT
