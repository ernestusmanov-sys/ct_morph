"""Кириллица → латиница (ct_morph/cyrlat.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ct_morph.cyrlat import cyr2lat  # noqa: E402


@pytest.mark.parametrize("cyr,lat", [
    ("Мен койге кеттим.", "Men köyge kettim."),
    ("Бугунь ава гузель, денъизге бардыкъ.", "Bugün ava güzel, deñizge bardıq."),
    ("Къырымтатар тили", "Qırımtatar tili"),
    ("Китабымны окъудым, козьлерим ёрулды.", "Kitabımnı oqudım, közlerim yoruldı."),
    ("Эр кунь мектепке кетем.", "Er kün mektepke ketem."),
    ("Онынъ сёзю догъру эди.", "Onıñ sözü doğru edi."),
    ("огълу", "oğlu"),
    ("джевап", "cevap"),
    ("кягъыт", "kâğıt"),
])
def test_cyr2lat(cyr, lat):
    assert cyr2lat(cyr) == lat
