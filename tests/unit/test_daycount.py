"""Reference values from the ISDA ACT/ACT memo and the ISDA 2006 definitions."""
from datetime import date
from fractions import Fraction as F

import pytest

from bondengine.conventions.calendar import get_calendar
from bondengine.conventions.daycount import DayCount as DC, year_fraction
from bondengine.errors import ConventionError


def test_isda_memo_regular_period():
    d1, d2 = date(2003, 11, 1), date(2004, 5, 1)
    assert year_fraction(d1, d2, DC.ACT_ACT_ISDA) == F(61, 365) + F(121, 366)
    assert year_fraction(d1, d2, DC.ACT_ACT_ICMA, ref_start=d1, ref_end=d2, freq=2) == F(1, 2)


def test_isda_memo_short_first_stub():
    v = year_fraction(date(1999, 2, 1), date(1999, 7, 1), DC.ACT_ACT_ICMA,
                      ref_start=date(1998, 7, 1), ref_end=date(1999, 7, 1), freq=1)
    assert v == F(150, 365)


def test_isda_memo_long_first_stub():
    v = year_fraction(date(2002, 8, 15), date(2003, 7, 15), DC.ACT_ACT_ICMA,
                      ref_start=date(2003, 1, 15), ref_end=date(2003, 7, 15), freq=2)
    assert v == F(153, 184 * 2) + F(1, 2)


@pytest.mark.parametrize("conv,d1,d2,expected", [
    (DC.THIRTY_360, date(2007, 1, 15), date(2007, 1, 31), F(16, 360)),
    (DC.THIRTY_360, date(2007, 1, 31), date(2007, 3, 31), F(60, 360)),
    (DC.THIRTY_360, date(2007, 2, 28), date(2007, 3, 31), F(33, 360)),
    (DC.THIRTY_E_360, date(2007, 2, 28), date(2007, 3, 31), F(32, 360)),
    (DC.THIRTY_E_360_ISDA, date(2007, 2, 28), date(2007, 3, 31), F(30, 360)),
    (DC.ACT_360, date(2024, 1, 1), date(2024, 12, 31), F(365, 360)),
    (DC.ACT_365F, date(2024, 1, 1), date(2025, 1, 1), F(366, 365)),
    (DC.ACT_364, date(2024, 1, 4), date(2025, 1, 2), F(1)),
    (DC.ACT_365L, date(2024, 1, 1), date(2025, 1, 1), F(1)),
])
def test_reference_values(conv, d1, d2, expected):
    assert year_fraction(d1, d2, conv, freq=1) == expected


def test_thirty_e_isda_february_maturity_is_not_rolled():
    d1, d2 = date(2007, 8, 31), date(2008, 2, 29)
    assert year_fraction(d1, d2, DC.THIRTY_E_360_ISDA) == F(180, 360)
    assert year_fraction(d1, d2, DC.THIRTY_E_360_ISDA, termination=d2) == F(179, 360)


def test_bus_252():
    cal = get_calendar("WEEKEND")
    assert year_fraction(date(2024, 1, 1), date(2024, 1, 8), DC.BUS_252, calendar=cal) == F(5, 252)


def test_icma_without_reference_period_is_rejected():
    with pytest.raises(ConventionError):
        year_fraction(date(2024, 1, 1), date(2024, 2, 1), DC.ACT_ACT_ICMA)


def test_reversed_dates_negate():
    a, b = date(2024, 1, 1), date(2024, 7, 1)
    assert year_fraction(b, a, DC.ACT_360) == -year_fraction(a, b, DC.ACT_360)
