"""Латиница → кириллица по правилам MediaWiki crh-cyrl (ct_morph.latcyr)."""
import pytest

from ct_morph.latcyr import lat2cyr

CASES = [
    ("Men köyge kettim.", "Мен койге кеттим."),
    ("Qırım Muhtar Cumhuriyeti", "Къырым Мухтар Джумхуриети"),
    ("Qırımnıñ paytahtı", "Къырымнынъ пайтахты"),
    ("Salğır özeni boyunda bulunğan", "Салгъыр озени боюнда булунгъан"),
    ("yañı yıl", "янъы йыл"),
    ("eki yüz", "эки юз"),          # «сто» без ь после числительного
    ("göñül", "гонъюль"),
    ("üç", "учь"),
    ("yol", "ёл"),
    ("yürek", "юрек"),
    ("XIX asır", "XIX асыр"),        # римские цифры не трогаем
    ("Aqmescit", "Акъмесджит"),
    ("üstünde", "устюнде"),          # лит. устю-, не диал. усьтю- (23.11)
    ("Üstüne", "Устюне"),
    ("-üm, -üñ, -ümiz", "-юм, -юнъ, -юмиз"),   # отдельный аффикс — как после согласной
    ("köz-üm", "козь-ум"),
]


@pytest.mark.parametrize("lat,cyr", CASES)
def test_lat2cyr(lat, cyr):
    assert lat2cyr(lat) == cyr
