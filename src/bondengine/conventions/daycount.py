"""Day-count conventions (ISDA 2006 s.4.16 / ICMA Rule 251).

Year fractions are returned as exact ``Fraction`` values so that the Decimal
and float pricing paths both start from the same error-free quantity.
"""
from datetime import date, timedelta
from enum import Enum
from fractions import Fraction

from ..errors import ConventionError
from .calendar import Calendar
from .dates import add_months, is_last_day_of_month


class DayCount(str, Enum):
    THIRTY_360 = "30/360"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360-ISDA"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_364 = "ACT/364"
    ACT_365L = "ACT/365L"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"
    BUS_252 = "BUS/252"


THIRTY_FAMILY = (DayCount.THIRTY_360, DayCount.THIRTY_E_360, DayCount.THIRTY_E_360_ISDA)


def _thirty(d1: date, d2: date, day1: int, day2: int) -> Fraction:
    days = 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (day2 - day1)
    return Fraction(days, 360)


def _act_act_isda(d1: date, d2: date) -> Fraction:
    total = Fraction(0)
    cursor = d1
    while cursor < d2:
        next_year = date(cursor.year + 1, 1, 1)
        stop = min(next_year, d2)
        total += Fraction((stop - cursor).days, (next_year - date(cursor.year, 1, 1)).days)
        cursor = stop
    return total


def _has_feb29(d1: date, d2: date) -> bool:
    """True if a 29 February lies in (d1, d2]."""
    for year in range(d1.year, d2.year + 1):
        try:
            leap = date(year, 2, 29)
        except ValueError:
            continue
        if d1 < leap <= d2:
            return True
    return False


def icma_fraction(
    d1: date, d2: date, ref_start: date, ref_end: date, freq: int, eom: bool = False
) -> Fraction:
    """ACT/ACT ICMA, splitting long or irregular spans into quasi-coupon periods.

    ``ref_start``/``ref_end`` is a regular coupon period of the bond.
    """
    if freq not in (1, 2, 4, 12) or ref_end <= ref_start:
        raise ConventionError("ACT/ACT-ICMA needs a valid reference period and frequency")
    months = 12 // freq

    def boundary(k: int) -> date:
        # k=0 is ref_start, k=1 is ref_end; others step from ref_end to avoid drift.
        if k == 0:
            return ref_start
        return add_months(ref_end, (k - 1) * months, eom)

    k = 0
    while boundary(k) > d1:
        k -= 1
    while boundary(k + 1) <= d1:
        k += 1
    total = Fraction(0)
    while boundary(k) < d2:
        lo, hi = boundary(k), boundary(k + 1)
        overlap = (min(hi, d2) - max(lo, d1)).days
        if overlap > 0:
            total += Fraction(overlap, (hi - lo).days * freq)
        k += 1
    return total


def year_fraction(
    d1: date,
    d2: date,
    convention: DayCount,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: int | None = None,
    eom: bool = False,
    termination: date | None = None,
    calendar: Calendar | None = None,
) -> Fraction:
    if d2 < d1:
        return -year_fraction(
            d2, d1, convention, ref_start=ref_start, ref_end=ref_end, freq=freq,
            eom=eom, termination=termination, calendar=calendar,
        )
    if d1 == d2:
        return Fraction(0)
    actual = (d2 - d1).days
    if convention == DayCount.THIRTY_360:
        a = min(d1.day, 30)
        b = 30 if d2.day == 31 and a == 30 else d2.day
        return _thirty(d1, d2, a, b)
    if convention == DayCount.THIRTY_E_360:
        return _thirty(d1, d2, min(d1.day, 30), min(d2.day, 30))
    if convention == DayCount.THIRTY_E_360_ISDA:
        a = 30 if is_last_day_of_month(d1) else d1.day
        b = d2.day
        if is_last_day_of_month(d2) and not (d2 == termination and d2.month == 2):
            b = 30
        return _thirty(d1, d2, a, b)
    if convention == DayCount.ACT_360:
        return Fraction(actual, 360)
    if convention == DayCount.ACT_365F:
        return Fraction(actual, 365)
    if convention == DayCount.ACT_364:
        return Fraction(actual, 364)
    if convention == DayCount.ACT_365L:
        if freq == 1:
            return Fraction(actual, 366 if _has_feb29(d1, d2) else 365)
        return Fraction(actual, (date(d2.year + 1, 1, 1) - date(d2.year, 1, 1)).days)
    if convention == DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if convention == DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or freq is None:
            raise ConventionError("ACT/ACT-ICMA requires ref_start, ref_end and freq")
        return icma_fraction(d1, d2, ref_start, ref_end, freq, eom)
    if convention == DayCount.BUS_252:
        if calendar is None:
            raise ConventionError("BUS/252 requires a calendar")
        days = sum(calendar.is_business_day(d1 + timedelta(days=i)) for i in range(actual))
        return Fraction(days, 252)
    raise ConventionError(f"unsupported day count {convention}")
