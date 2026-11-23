"""Крымскотатарская латиница → кириллица.

Перенос правил конвертера MediaWiki (CrhConverter + CrhExceptions, направление crh-cyrl),
которым пользуется крымскотатарская Википедия. Источник: wikimedia/mediawiki,
includes/Language/Converters/CrhConverter.php и includes/Languages/Data/CrhExceptions.php
(GPL-2.0-or-later; правила восходят к crh.wikipedia.org/wiki/Qullanıcı:Don_Alessandro/Translit).

Порядок как в MediaWiki: исключения целыми строками (strtr: самое длинное совпадение) →
шаблоны начала/конца слова → однонаправленные регулярные правила → побуквенная таблица →
кавычки → чистка. Римские цифры не трогаем.

    from ct_morph.latcyr import lat2cyr
    lat2cyr("Men köyge kettim.")  # 'Мен койге кеттим.'
"""
import re

# --- алфавиты (CrhConverter) ---
C_UC = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
C_LC = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
L_UC = "AÂBCÇDEFGĞHIİJKLMNÑOÖPQRSŞTUÜVYZ"
L_LC = "aâbcçdefgğhıijklmnñoöpqrsştuüvyz"
L_N_CONS_UC = "ÇNRSTZ"
L_N_CONS_LC = "çnrstz"
L_N_CONS = "çnrstzÇNRSTZ"
L_M_CONS = "bcgkmpşBCGKMPŞ"
L_CONS_LC = "bcçdfgğhjklmnñpqrsştvz"
L_CONS = "bcçdfgğhjklmnñpqrsştvzBCÇDFGĞHJKLMNÑPQRSŞTVZ"
L_VOW_UC = "AÂEIİOÖUÜ"
L_VOW = "aâeıioöuüAÂEIİOÖUÜ"
L_F_UC = "EİÖÜ"
L_F = "eiöüEİÖÜ"
WB = r"\b"

LATIN_TO_CYRILLIC = {
    "Â": "Я", "â": "я", "B": "Б", "b": "б", "Ç": "Ч", "ç": "ч", "D": "Д", "d": "д",
    "F": "Ф", "f": "ф", "G": "Г", "g": "г", "H": "Х", "h": "х", "I": "Ы", "ı": "ы",
    "İ": "И", "i": "и", "J": "Ж", "j": "ж", "K": "К", "k": "к", "L": "Л", "l": "л",
    "M": "М", "m": "м", "N": "Н", "n": "н", "O": "О", "o": "о", "P": "П", "p": "п",
    "R": "Р", "r": "р", "S": "С", "s": "с", "Ş": "Ш", "ş": "ш", "T": "Т", "t": "т",
    "V": "В", "v": "в", "Z": "З", "z": "з",
    "ya": "я", "Ya": "Я", "YA": "Я", "ye": "е", "YE": "Е", "Ye": "Е",
    "A": "А", "a": "а", "E": "Е", "e": "е", "Ö": "Ё", "ö": "ё", "U": "У", "u": "у",
    "Ü": "Ю", "ü": "ю", "Y": "Й", "y": "й", "C": "Дж", "c": "дж", "Ğ": "Гъ", "ğ": "гъ",
    "Ñ": "Нъ", "ñ": "нъ", "Q": "Къ", "q": "къ",
}

# --- таблицы исключений (CrhExceptions); сторона A → сторона B как в исходнике ---
MANY_TO_ONE_C2L = {  # A — латиница, B — кириллица
    "fevqülade": "февкъульаде", "fevqulade": "февкъульаде", "beyude": "бейуде", "beyüde": "бейуде",
    "curat": "джурьат", "cürat": "джурьат", "mesul": "месуль", "mesül": "месуль",
}

MULTI_CASE = {  # A — кириллица, B — латиница
    "аджыумер": "acıümer", "аджыусеин": "acıüsein", "алейкум": "aleyküm", "бозтюс": "boztüs",
    "боливия": "boliviya", "большевик": "bolşevik", "борис": "boris", "борнен": "bornen",
    "бублик": "bublik", "буддизм": "buddizm", "буддист": "buddist", "буженина": "bujenina",
    "бузкесен": "buzkesen", "букинист": "bukinist", "буксир": "buksir", "бульбул": "bülbül",
    "бульвар": "bulvar", "бульдог": "buldog", "бульдозер": "buldozer", "бульон": "bulyon",
    "бумеранг": "bumerang", "бунен": "bunen", "буннен": "bunnen", "бус-бутюн": "büs-bütün",
    "бутерброд": "buterbrod", "бутилен": "butilen", "бутилир": "butilir", "буфер": "bufer",
    "буфет": "bufet", "гобелен": "gobelen", "гомео": "gomeo", "горизонт": "gorizont",
    "госпитал": "gospital", "готтентот": "gottentot", "гофрир": "gofrir", "губерн": "gubern",
    "гуверн": "guvern", "гугенот": "gugenot", "гуливер": "guliver", "гуна": "güna",
    "гунях": "günâh", "гургуль": "gürgül", "гуя": "güya", "дёрткуль": "dörtkül",
    "джуньджу": "cüncü", "ёлнен": "yolnen", "зумбуль": "zümbül", "ильи": "ilyi", "ишунь": "işün",
    "ковер": "kover", "код": "kod", "койлю": "köylü", "кокагъач": "kökağaç",
    "кокбаштанкъара": "kökbaştanqara", "кокгогерджин": "kökgögercin", "кокдогъан": "kökdoğan",
    "коккозю": "kökközü", "коккъузгъун": "kökquzğun", "коклюш": "koklüş", "кокташ": "köktaş",
    "коктогъан": "köktoğan", "коктотай": "köktotay", "коллег": "kolleg", "коллект": "kollekt",
    "коллекц": "kollekts", "колье": "kolye", "кольраби": "kolrabi", "кольцов": "koltsov",
    "комби": "kombi", "комеди": "komedi", "коменда": "komenda", "комета": "kometa",
    "комив": "komiv", "комис": "komis", "комит": "komit", "комм": "komm", "коммент": "komment",
    "коммерс": "kommers", "коммерц": "kommerts", "комп": "komp", "конве": "konve",
    "конгени": "kongeni", "конденс": "kondens", "кондил": "kondil", "кондитер": "konditer",
    "кондиц": "kondits", "коник": "konik", "конкис": "konkis", "консерв": "konserv",
    "конси": "konsi", "контейнер": "konteyner", "конти": "konti", "конфе": "konfe",
    "конфи": "konfi", "конце": "kontse", "конъю": "konyu", "коньки": "konki", "коньяк": "konyak",
    "копирле": "kopirle", "копия": "kopiya", "корде": "korde", "кореиз": "koreiz",
    "коренн": "korenn", "корея": "koreya", "кориа": "koria", "коридор": "koridor",
    "корне": "korne", "корнеев": "korneyev", "корни": "korni", "корре": "korre", "косме": "kosme",
    "космик": "kosmik", "костюм": "kostüm", "котельн": "koteln", "котир": "kotir",
    "котлет": "kotlet", "кочерг": "koçerg", "коше": "köşe", "куби": "kubi", "кудрин": "kudrin",
    "кузнец": "kuznets", "кулинар": "kulinar", "кулич": "kuliç", "кульмин": "kulmin",
    "культаш": "kültaş", "культе": "külte", "культ": "kult", "куркулет": "kürkület",
    "курсив": "kursiv", "кушет": "kuşet", "кушку": "küşkü", "куюк": "küyük",
    "къолязма": "qolyazma", "къуртумер": "qurtümer", "къуртусеин": "qurtüsein",
    "медьюн": "medyun", "месули": "mesüli", "мефкуре": "mefküre", "могедек": "mögedek",
    "мумиё": "mumiyo", "мумиф": "mumif", "муче": "müçe", "муюз": "müyüz", "нумюне": "nümüne",
    "обел": "obel", "обер": "ober", "обли": "obli", "обсе": "obse", "обт": "obt", "огне": "ogne",
    "одеколон": "odekolon", "одеса": "odesa", "одесса": "odessa", "озерки": "ozerki",
    "озерн": "ozern", "озёрн": "ozörn", "озюя": "özüya", "океан": "okean", "окси": "oksi",
    "октет": "oktet", "олеа": "olea", "олеи": "olei", "оленев": "olenev", "олив": "oliv",
    "олиг": "olig", "олимп": "olimp", "олиф": "olif", "ольчер": "ölçer", "омле": "omle",
    "онен": "onen", "оннен": "onnen", "опера": "opera", "опере": "opere", "оптим": "optim",
    "опци": "optsi", "орби": "orbi", "орден": "orden", "ордер": "order", "ордин": "ordin",
    "ореа": "orea", "орех": "oreh", "ориент": "oriyent", "оркестр": "orkestr", "орлин": "orlin",
    "орни": "orni", "орхи": "orhi", "осци": "ostsi", "офис": "ofis", "офиц": "ofits",
    "офсет": "ofset", "очерк": "oçerk", "оюннен": "oyunnen", "побед": "pobed",
    "полево": "polevo", "поли": "poli", "полюшко": "polüşko", "помидор": "pomidor",
    "пониз": "poniz", "порфир": "porfir", "потелов": "potelov", "потюк": "pötük",
    "почетн": "poçetn", "почётн": "poçötn", "пукле": "pükle", "пуркю": "pürkü",
    "пурумют": "purümüt", "пускул": "püskül", "пускур": "püskür", "пусюр": "püsür",
    "пуфле": "püfle", "сейитумер": "seyitümer", "сейитусеин": "seyitüsein",
    "сейитягъя": "seyityağya", "сейитягья": "seyityagya", "сейитяхья": "seyityahya",
    "сейитяя": "seyityaya", "сеитумер": "seitümer", "сеитусеин": "seitüsein",
    "сеитягъя": "seityağya", "сеитягья": "seityagya", "сеитяхья": "seityahya",
    "сеитяя": "seityaya", "сурет": "süret", "увертюра": "uvertüra", "угле": "ugle",
    "узвий": "uzviy", "улица": "ulitsa", "ультимат": "ultimat", "ультра": "ultra",
    "ульянов": "ulyanov", "универ": "univer", "уник": "unik", "унис": "unis", "унит": "unit",
    "униф": "unif", "унтер": "unter", "урьян": "uryan", "утил": "util", "уткин": "utkin",
    "учебн": "uçebn", "шовини": "şovini", "шоссе": "şosse", "шубин": "şubin", "шунен": "şunen",
    "шуннен": "şunnen", "шунчюн": "şunçün", "щёлкино": "şçolkino", "эмирусеин": "emirüsein",
    "юзбашы": "yüzbaşı", "юзйыл": "yüzyıl", "юртер": "yurter", "ющенко": "yuşçenko",
    "шофер": "şoför", "шофёр": "şoför", "бугун": "bugün", "бугунь": "bugün",
    "демирёл": "demiryol", "демиръёл": "demiryol", "гонъюл": "göñül", "гонъюль": "göñül",
    "коккоз": "kökköz", "коккозь": "kökköz", "корбекул": "körbekül", "корьбекул": "körbekül",
    "корьбекуль": "körbekül", "муур": "müür", "муурь": "müür", "оригинал": "original",
    "оригиналь": "original", "пускю": "püskü", "пуськю": "püskü", "къарагоз": "qaragöz",
    "къарагозь": "qaragöz",
    "актуаль": "aktual", "диагональ": "diagonal", "документаль": "dokumental", "эмсаль": "emsal",
    "фааль": "faal", "феодаль": "feodal", "фестиваль": "festival", "горизонталь": "gorizontal",
    "хроникаль": "hronikal", "идеаль": "ideal", "инструменталь": "instrumental",
    "икъмаль": "iqmal", "икъбаль": "iqbal", "истикъбаль": "istiqbal", "истикъляль": "istiqlâl",
    "италия": "italiya", "италья": "italya", "ишгъаль": "işğal", "кафедраль": "kafedral",
    "казуаль": "kazual", "коллегиаль": "kollegial", "колоссаль": "kolossal",
    "коммуналь": "kommunal", "кординаль": "kordinal", "криминаль": "kriminal", "легаль": "legal",
    "леталь": "letal", "либераль": "liberal", "локаль": "lokal", "магистраль": "magistral",
    "материаль": "material", "машиналь": "maşinal", "меаль": "meal", "медальон": "medalyon",
    "медаль": "medal", "меридиональ": "meridional", "мешъаль": "meşal", "минераль": "mineral",
    "минималь": "minimal", "мисаль": "misal", "модаль": "modal", "музыкаль": "muzıkal",
    "номиналь": "nominal", "нормаль": "normal", "оптималь": "optimal", "орбиталь": "orbital",
    "педаль": "pedal", "пропорциональ": "proportsional", "профессиональ": "professional",
    "радикаль": "radikal", "рациональ": "ratsional", "реаль": "real", "региональ": "regional",
    "суаль": "sual", "шималь": "şimal", "территориаль": "territorial", "тимсаль": "timsal",
    "тоталь": "total", "уникаль": "unikal", "универсаль": "universal", "вертикаль": "vertikal",
    "виртуаль": "virtual", "визуаль": "vizual", "вуаль": "vual", "зональ": "zonal",
    "зуаль": "zual", "италь": "ital",
    "бильакис": "bilakis", "маальэсеф": "maalesef", "мельун": "melun", "озьара": "özara",
    "вельасыл": "velasıl", "ельаякъ": "yelayaq",
    "альбатрос": "albatros", "альбинос": "albinos", "альбом": "albom", "альбумин": "albumin",
    "алфавит": "alfavit", "альфа": "alfa", "альманах": "almanah", "альпинист": "alpinist",
    "альтерн": "altern", "альтру": "altru", "альвеола": "alveola", "ансамбль": "ansambl",
    "аньане": "anane", "асфальт": "asfalt", "бальнео": "balneo", "баарь": "baar",
    "базальт": "bazalt", "бинокль": "binokl", "девальв": "devalv", "факульт": "fakult",
    "фальсиф": "falsif", "фольклор": "folklor", "гальван": "galvan", "геральд": "gerald",
    "женьшень": "jenşen", "инвентарь": "inventar", "кальк": "kalk", "кальмар": "kalmar",
    "консульт": "konsult", "контроль": "kontrol", "культур": "kultur", "лагерь": "lager",
    "макъбуль": "maqbul", "макъуль": "maqul", "мальт": "malt", "мальземе": "malzeme",
    "меджуль": "mecul", "мешгуль": "meşgül", "мешгъуль": "meşğul", "мульти": "multi",
    "мусульман": "musulman", "нефть": "neft", "пальто": "palto", "пароль": "parol",
    "патруль": "patrul", "пенальти": "penalti", "къальби": "qalbi", "къальпке": "qalpke",
    "къальплер": "qalpler", "къальпни": "qalpni", "къальпте": "qalpte", "къаарь": "qaar",
    "ресуль": "resul", "рыцарь": "rıtsar", "рояль": "royal", "саарь": "saar", "спираль": "spiral",
    "сульх": "sulh", "сумбуль": "sumbul", "суньий": "suniy", "темаюль": "temayul",
    "шампунь": "şampun", "вальс": "vals", "вальц": "valts", "ведомость": "vedomost",
    "зулькъарнейн": "zulqarneyn", "январь": "yanvar", "февраль": "fevral", "июнь": "iyün",
    "сентябрь": "sentâbr", "октябрь": "oktâbr", "ноябрь": "noyabr", "декабрь": "dekabr",
    "бидъат": "bidat", "бузъюрек": "buzyürek", "атешъюрек": "ateşyürek", "алъянакъ": "alyanaq",
    "инъекц": "inyekts", "мефъум": "mefum", "мешъум": "meşum", "объект": "obyekt",
    "разъезд": "razyezd", "субъект": "subyekt", "хавъяр": "havyar", "ямъям": "yamyam",
    "ящик": "yaşçik", "мещан": "meşçan",
    "акциз": "aktsiz", "ацет": "atset", "блиц": "blits", "бруцеллёз": "brutsellöz",
    "доцент": "dotsent", "фармацевт": "farmatsevt", "глицер": "glitser", "люцерна": "lütserna",
    "лицей": "litsey", "меццо": "metstso", "наци": "natsi", "проце": "protse", "рецеп": "retsep",
    "реценз": "retsenz", "теплица": "teplitsa", "вице": "vitse", "швейцар": "şveytsar",
    "богородиц": "bogorodits", "бруцел": "brutsel", "дацюк": "datsük", "доницетти": "donitsetti",
    "драцена": "dratsena", "контрацеп": "kontratsep", "коцюб": "kotsüb", "меценат": "metsenat",
    "мицел": "mitsel", "моцарт": "motsart", "плац": "plats", "плацен": "platsen",
    "прецедент": "pretsedent", "прецес": "pretses", "прицеп": "pritsep", "спец": "spets",
    "троиц": "troits", "шприц": "şprits", "эпицентр": "epitsentr", "яценюк": "yatsenük",
    "агъартс": "ağarts", "агъыртс": "ağırts", "бильдиртс": "bildirts", "битсин": "bitsin",
    "буюльтс": "büyülts", "буютс": "büyüts", "гебертс": "geberts", "делиртс": "delirts",
    "эгрильтс": "egrilts", "эксильтс": "eksilts", "эшитс": "eşits", "иритс": "irits",
    "иситс": "isits", "ичиртс": "içirts", "кертсин": "kertsin", "кенишлетс": "kenişlets",
    "кийсетс": "kiysets", "копюртс": "köpürts", "косьтертс": "kösterts", "кучертс": "küçerts",
    "кучюльтс": "küçülts", "пертсин": "pertsin", "къайтс": "qayts", "къутсуз": "qutsuz",
    "орьтс": "örts", "отьс": "öts", "тартс": "tarts", "тутсун": "tutsun", "тюнъюльтс": "tüñülts",
    "тюртс": "türts", "янъартс": "yañarts", "ебертс": "yeberts", "ешертс": "yeşerts",
    "йиритс": "yirits",
    "бюджет": "bücet", "бюллет": "büllet", "бюро": "büro", "бюст": "büst", "диалог": "dialog",
    "ханымэфенди": "hanımefendi", "каньон": "kanyon", "кирил": "kiril", "кирилл": "kirill",
    "кёрджа": "körca", "коy": "köy", "кулеръюзь": "küleryüz", "маалле": "маальle",
    "майор": "mayor", "маниал": "manиаль", "нормала": "нормальa", "проект": "proekt",
    "район": "rayon", "сойады": "soyadı", "спортсмен": "sportsmen", "услюп": "üslüp",
    "услюб": "üslüb", "вакъиал": "vaqиаль", "юзйыллыкъ": "yüzyıllıq", "койот": "koyot",
    "адольф": "adolf", "альберт": "albert", "бешуй": "beşüy", "флотск": "flotsk",
    "гайана": "gayana", "грэсовский": "gresovskiy", "гриц": "grits", "гурджи": "gürci",
    "игорь": "igor", "ильич": "ilyiç", "ильин": "ilyin", "исмаил": "ismail", "киттс": "kitts",
    "комсомольск": "komsomolsk", "корьбекулю": "körbekülü", "куницын": "kunitsın",
    "львив": "lviv", "львов": "lvov", "марьино": "maryino", "махульдюр": "mahuldür",
    "павел": "pavel", "пантикапейон": "pantikapeyon", "къуртсейит": "qurtseyit",
    "къуртсеит": "qurtseit", "смаил": "smail", "советск": "sovetsk", "шемьи-заде": "şemi-zade",
    "тсвана": "tsvana", "учьэвли": "üçevli", "йохан": "yohan", "йорк": "york",
    "винныця": "vinnıtsâ", "винница": "vinnitsa", "хмельницк": "hmelnitsk",
    "хмельныцк": "hmelnıtsk", "зайце": "zaytse", "чистеньк": "çistenk", "кольчуг": "kolçug",
    "ручьи": "ruçyi", "ботсвана": "botsvana", "большой": "bolşoy", "большое": "bolşoye",
    "большая": "bolşaya", "ущелье": "uşçelye", "ущельное": "uşçelnoye",
    "предущельное": "preduşçelnoye", "новенькое": "novenkoye", "новосельц": "novoselts",
    "мелко": "melko", "овощ": "ovoşç", "перепёлк": "perepölk", "рощин": "roşçin",
    "братск": "bratsk", "краснофлотск": "krasnoflotsk", "синицин": "sinitsin",
    "синицын": "sinitsın", "льгов": "lgov", "желто": "jelto", "жёлт": "jölt", "пермь": "perm",
    "солдатск": "soldatsk", "кольцо": "koltso", "шелко": "şelko", "охотск": "ohotsk",
    "марий эл": "mariy el", "мариуполь": "mariupol", "белгород": "belgorod",
    "иркутск": "irkutsk", "Иркутск": "İrkutsk", "орёл": "oröl", "рязанск": "râzansk",
    "рязань": "râzan", "тверск": "tversk", "тверь": "tver", "ярославль": "yaroslavl",
    "благовеще": "blagoveşçe", "мальдив": "maldiv", "бальбек": "balbek", "альчик": "alçik",
    "харьков": "harkov", "волынск": "volınsk", "волынь": "volın",
}

EXACT_CASE = {
    "ОБСЕ": "OBSE", "КъМДж": "QMC", "КъДж": "QC", "КъАЭ": "QAE", "ГъСМК": "ĞSMK", "ШСДжБ": "ŞSCB",
    "КъМШСДж": "QMŞSC", "КъАССР": "QASSR", "КъДМПУ": "QDMPU", "КъМПУ": "QMPU",
}

SUFFIX = {
    "иаль": "ial", "нуль": "nul", "кой": "köy", "койнинъ": "köyniñ", "койни": "köyni",
    "койге": "köyge", "койде": "köyde", "койдеки": "köydeki", "койден": "köyden", "козь": "köz",
    "-юнджи": "-ünci", "-юнджиде": "-üncide", "-юнджиден": "-ünciden",
    "льная": "lnaya", "льное": "lnoye", "льный": "lnıy", "льний": "lniy", "льская": "lskaya",
    "льский": "lskiy", "льское": "lskoye", "ополь": "opol", "щее": "şçeye", "щий": "şçiy",
    "щая": "şçaya", "цепс": "tseps",
}

PREFIX = {
    "буюк([^ъ])": "büyük$1", "бую([гдйлмнпрстчшc])(и)": "büyü$1$2", "буют([^ыа])": "büyüt$1",
    "джонк([^ъ])": "cönk$1", "коюм": "köyüm", "коюнъ": "köyüñ", "коюн([ди])": "köyün$1",
    "куе": "küye", "куркке": "kürkke", "куркни": "kürkni", "куркте": "kürkte",
    "куркчю": "kürkçü", "кою": "köyü", "жизнь": "jizn", "му([иэИЭ])": "mü$1",
    "роль$1": "rol([^ü]|" + WB + ")", "усть$1": "üst([^ü]|" + WB + ")",
    # üstü- (верх-): литературно устю-, «усьтю-» — диалектное (владелец 19.11; в корпусе устюнде 2712, усьтюнде 0)
    "устю": "üstü", "ком-кок": "köm-kök",
}


_LC = L_LC + C_LC
_UC = L_UC + C_UC
_TO_UC = str.maketrans(_LC, _UC)
_TO_LC = str.maketrans(_UC, _LC)


def _uc(s: str) -> str:
    # \b внутри шаблонов не поднимаем в \B
    return s.translate(_TO_UC).replace("\\B", "\\b")


def _ucword(s: str) -> str:
    return _uc(s[:1]) + s[1:].translate(_TO_LC).replace("\\B", "\\b")


_HAS_REF = re.compile(r"\$[1-9]")


def _add(mapping: dict, a2b: dict, b2a: dict, exact=False, pre="", post=""):
    """addMappings из CrhExceptions: нам нужно только направление в кириллицу, но
    логика та же, что в исходнике (ключ со ссылкой $N не добавляется)."""
    for a, b in mapping.items():
        if not _HAS_REF.search(a):
            a2b[pre + a + post] = b
            if not exact:
                a2b[pre + _ucword(a) + post] = _ucword(b)
                a2b[pre + _uc(a) + post] = _uc(b)
        if not _HAS_REF.search(b):
            b2a[pre + b + post] = a
            if not exact:
                b2a[pre + _ucword(b) + post] = _ucword(a)
                b2a[pre + _uc(b) + post] = _uc(a)


_c2l_ex: dict = {}
_l2c_ex: dict = {}
_add(MANY_TO_ONE_C2L, _l2c_ex, _c2l_ex)
_add(MULTI_CASE, _c2l_ex, _l2c_ex)
_add(EXACT_CASE, _c2l_ex, _l2c_ex, exact=True)
_c2l_pat: dict = {}
_l2c_pat: dict = {}
_add(PREFIX, _c2l_pat, _l2c_pat, pre=WB)
_add(SUFFIX, _c2l_pat, _l2c_pat, post=WB)

LATN_TO_CYRL_REGEXES = [
    (WB + "an" + WB, "ань"), (WB + "An" + WB, "Ань"), (WB + "AN" + WB, "АНЬ"),
    (WB + "ange" + WB, "аньге"), (WB + "Ange" + WB, "Аньге"), (WB + "ANGE" + WB, "АНЬГЕ"),
    (WB + "ande" + WB, "аньде"), (WB + "Ande" + WB, "Аньде"), (WB + "ANDE" + WB, "АНЬДЕ"),
    (WB + "anki" + WB, "аньки"), (WB + "Anki" + WB, "Аньки"), (WB + "ANKİ" + WB, "АНЬКИ"),
    (WB + "deral" + WB, "деръал"), (WB + "Deral" + WB, "Деръал"), (WB + "DERAL" + WB, "ДЕРЪАЛ"),
    (WB + "kör" + WB, "кёр"), (WB + "Kör" + WB, "Кёр"), (WB + "KÖR" + WB, "КЁР"),
    (WB + "mer" + WB, "мэр"), (WB + "Mer" + WB, "Мэр"), (WB + "MER" + WB, "МЭР"),
    (WB + "cönk", "джонк"), (WB + "Cönk", "Джонк"), (WB + "CÖNK", "ДЖОНК"),
    ("yetsin", "етсин"), ("Yetsin", "Етсин"), ("YETSİN", "ЕТСИН"),
    ("etsin", "eтсин"), ("Etsin", "Eтсин"), ("ETSİN", "EТСИН"),
    (WB + "([yY])ö([" + L_N_CONS + "])([aAuU" + L_CONS + "]|" + WB + ")", r"\1ö\2ь\3"),
    (WB + "([yY])Ö([" + L_N_CONS + "])([aAuU" + L_CONS + "]|" + WB + ")", r"\1Ö\2Ь\3"),
    (WB + "AQŞ([^AEI]|" + WB + ")", r"АКъШ\1"),
    (WB + "([yY])ü([" + L_N_CONS + "])([aAuU" + L_CONS + "]|" + WB + ")", r"\1ü\2ь\3"),
    (WB + "([yY])Ü([" + L_N_CONS + "])([aAuU" + L_CONS + "]|" + WB + ")", r"\1Ü\2Ь\3"),
    (WB + "([bcgkpşBCGKPŞ])ö([" + L_N_CONS + "])([" + L_CONS + "]|" + WB + ")", r"\1ö\2ь\3"),
    (WB + "([bcgkpşBCGKPŞ])Ö([" + L_N_CONS + "])([" + L_CONS + "]|" + WB + ")", r"\1Ö\2Ь\3"),
    (WB + "([bcgkpşBCGKPŞ])ü([" + L_N_CONS + "])([" + L_CONS + "]|" + WB + ")", r"\1ü\2ь\3"),
    (WB + "([bcgkpşBCGKPŞ])Ü([" + L_N_CONS + "])([" + L_CONS + "]|" + WB + ")", r"\1Ü\2Ь\3"),
    (WB + "ö([" + L_N_CONS + "pP])([" + L_CONS + "]|" + WB + ")", r"ö\1ь\2"),
    (WB + "Ö([" + L_N_CONS_LC + "p])([" + L_CONS + "]|" + WB + ")", r"Ö\1ь\2"),
    (WB + "Ö([" + L_N_CONS_UC + "P])([" + L_CONS + "]|" + WB + ")", r"Ö\1Ь\2"),
    (WB + "ü([" + L_N_CONS + "])([" + L_CONS + "]|" + WB + ")", r"ü\1ь\2"),
    (WB + "Ü([" + L_N_CONS_LC + "])([" + L_CONS + "]|" + WB + ")", r"Ü\1ь\2"),
    (WB + "Ü([" + L_N_CONS_UC + "])([" + L_CONS + "]|" + WB + ")", r"Ü\1Ь\2"),
    ("ts" + WB, "ц"), ("şç" + WB, "щ"), ("Ş[çÇ]" + WB, "Щ"), ("T[sS]" + WB, "Ц"),
    ("([" + L_F + "])l([" + L_CONS_LC + "]|" + WB + ")", r"\1ль\2"),
    ("([" + L_F_UC + "])L([" + L_CONS + "]|" + WB + ")", r"\1ЛЬ\2"),
    (WB + "ts", "ц"), (WB + "T[sS]", "Ц"), (WB + "şç", "щ"), (WB + "Ş[çÇ]", "Щ"),
    ("(" + WB + "|[" + L_VOW + "аеэяАЕЭЯ])e", r"\1э"),
    ("(" + WB + "|[" + L_VOW_UC + "АЕЭЯ])E", r"\1Э"),
    (WB + "([" + L_M_CONS + "])ö", r"\1о"), (WB + "([" + L_M_CONS + "])Ö", r"\1О"),
    (WB + "([" + L_M_CONS + "])ü", r"\1у"), (WB + "([" + L_M_CONS + "])Ü", r"\1У"),
    (WB + "ö", "о"), (WB + "Ö", "О"), (WB + "ü", "у"), (WB + "Ü", "У"),
    ("maal([^e])", r"мааль\1"), ("Maal([^e])", r"Мааль\1"), ("MAAL([^E])", r"МААЛЬ\1"),
    ("küf([^eü])", r"куфь\1"), ("Küf([^eü])", r"Куфь\1"), ("KÜF([^EÜ])", r"КУФЬ\1"),
    ("köz([^eü])", r"козь\1"), ("Köz([^eü])", r"Козь\1"), ("KÖZ([^EÜ])", r"КОЗЬ\1"),
    ("#|No\\.", "№"),
    ("tsi([^zñ])", r"ци\1"), ("T[sS][iİ]([^zZñÑ])", r"ЦИ\1"), ("ts([ou])", r"ц\1"),
    ("T[sS]([oOuU])", r"Ц\1"), ("ts([" + L_CONS + "])", r"ц\1"), ("T[sS]([" + L_CONS + "])", r"Ц\1"),
    ("([" + L_CONS + "])ts", r"\1ц"), ("([" + L_CONS + "])T[sS]", r"\1Ц"),
    ("tsиал", "циал"), ("TSИАЛ", "ЦИАЛ"),
    ("[ьЬ]([iİ])", r"\1"),
    ("([" + L_CONS + "])ya", r"\1ья"), ("([" + L_CONS + "])Y[aA]", r"\1ЬЯ"),
    ("([" + L_CONS + "])ye", r"\1ье"), ("([" + L_CONS + "])Y[eE]", r"\1ЬЕ"),
    ("([" + L_CONS + "])y[oö]", r"\1ьё"), ("([" + L_CONS + "])Y[oOöÖ]", r"\1ЬЁ"),
    ("y[oö]", "ё"), ("[yY][oOöÖ]", "Ё"),
    ("([" + L_CONS + "])y[uü]", r"\1ью"), ("([" + L_CONS + "])Y[uUüÜ]", r"\1ЬЮ"),
    ("y[uü]", "ю"), ("[yY][uUüÜ]", "Ю"),
    ("[ьЬ]([aA])", r"\1"),
    ("C([" + L_UC + C_UC + "АЕЁЙОУЭЮЯ])", r"ДЖ\1"), ("([" + L_UC + C_UC + "АЕЁЙОУЭЮЯ])C", r"\1ДЖ"),
    ("Ğ([" + L_UC + C_UC + "])", r"ГЪ\1"), ("([" + L_UC + C_UC + "Ъ])Ğ", r"\1ГЪ"),
    ("Q([" + L_UC + C_UC + "])", r"КЪ\1"), ("([" + L_UC + C_UC + "Ъ])Q", r"\1КЪ"),
    ("Ñ([" + L_UC + C_UC + "])", r"НЪ\1"), ("([" + L_UC + C_UC + "Ъ])Ñ", r"\1НЪ"),
]

CYRL_CLEAN_UP = [
    (r"([клнрст])ь\1", r"\1\1"), (r"([КЛНРСТ])Ь\1", r"\1\1"),
    ("К[ьЬ]к", "Кк"), ("Л[ьЬ]л", "Лл"), ("Н[ьЬ]н", "Нн"), ("Р[ьЬ]р", "Рр"), ("С[ьЬ]с", "Сс"),
    ("Т[ьЬ]т", "Тт"),
    ("[ьЬ]ы", "ы"), ("ЬЫ", "Ы"), ("[ьЬ]([гдклмнпрстчшГДКЛМНПРСТЧШ])ы", r"\1ы"),
    ("Ь([гдклмнпрстчшГДКЛМНПРСТЧШ])Ы", r"\1Ы"), ("[ьЬ]([гкнГКН])([ъЪ])ы", r"\1\2ы"),
    ("Ь([ГКН])ЪЫ", r"\1ЪЫ"), ("йь", "й"), ("ЙЬ", "Й"),
]
for _n in ("эки", "учь", "дёрт", "беш", "алты", "еди", "секиз", "докъуз"):
    for _f in (lambda s: s, lambda s: s[:1].upper() + s[1:], str.upper):
        CYRL_CLEAN_UP.append((_f(_n + " юзь"), _f(_n + " юз")))


def _php_rep(rep: str) -> str:
    return re.sub(r"\$([1-9])", r"\\g<\1>", rep)


def _strtr(table: dict):
    keys = sorted(table, key=len, reverse=True)
    rx = re.compile("|".join(map(re.escape, keys)))
    return lambda s: rx.sub(lambda m: table[m.group(0)], s)


_EXC = _strtr(_l2c_ex)
_PATTERNS = [(re.compile(k), _php_rep(v)) for k, v in _l2c_pat.items()]
_PATTERNS += [(re.compile(k), v) for k, v in LATN_TO_CYRL_REGEXES if k not in _l2c_pat]
_BASE = _strtr(LATIN_TO_CYRILLIC)
_CLEAN = [(re.compile(k), v) for k, v in CYRL_CLEAN_UP]

_ROMAN = r"(?=[MDCLXVI](?:[^.]|$))M{0,4}(?:C[DM]|D?C{0,3})(?:X[LC]|L?X{0,3})(?:I[VX]|V?I{0,3})"
_ROMAN_WORD = re.compile(r"(?<![\w])" + _ROMAN + r"(?![\w])")


def _convert(text: str) -> str:
    if not text:
        return text
    text = _EXC(text)
    for rx, rep in _PATTERNS:
        text = rx.sub(rep, text)
    text = _BASE(text)
    text = text.replace("“", "«").replace("”", "»")
    for rx, rep in _CLEAN:
        text = rx.sub(rep, text)
    return text


# Аффикс, записанный отдельно (-üm, -üñ, -ümiz, -ö…): начальное ü/ö по правилам слова даёт у/о (-ум), а аффикс
# стоит после согласной основы — козюм, не «коз-ум». Переводим его, как будто перед ним согласная «z», и её снимаем.
_AFFIX = re.compile(r"(?<![\w-])-([üÜöÖ][\wçğıñöşüâ]*)")


def _affix(m: re.Match) -> str:
    return "-" + _convert("z" + m.group(1))[1:]


def lat2cyr(text: str) -> str:
    """Крымскотатарская латиница → кириллица (правила MediaWiki crh-cyrl); римские цифры как есть."""
    text = _AFFIX.sub(_affix, text) if "-" in text else text
    out, pos = [], 0
    for m in _ROMAN_WORD.finditer(text):
        if m.end() == m.start():
            continue
        out.append(_convert(text[pos:m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.append(_convert(text[pos:]))
    return "".join(out)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        sys.stdout.write(lat2cyr(line))
