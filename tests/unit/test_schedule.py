from datetime import date
from fractions import Fraction as F

import pytest

from bondengine.cashflows import build_legs, full_schedule
from bondengine.conventions.calendar import BusinessDayRule as R, get_calendar
from bondengine.errors import ConventionError, SettlementError
from bondengine.instruments.isin import is_valid_isin
from bondengine.instruments.schedule import build_schedule
from helpers import bond


def test_isin_check_digit():
    assert is_valid_isin("US0378331005")
    assert not is_valid_isin("US0378331006")


def test_modified_following_does_not_cross_month():
    cal = get_calendar("WEEKEND")
    assert cal.adjust(date(2024, 3, 30), R.FOLLOWING) == date(2024, 4, 1)
    assert cal.adjust(date(2024, 3, 30), R.MODIFIED_FOLLOWING) == date(2024, 3, 29)


def test_holidays_and_joint_calendar():
    assert not get_calendar("IN").is_business_day(date(2024, 1, 26))
    joint = get_calendar("IN+US")
    assert not joint.is_business_day(date(2024, 1, 26))
    assert not joint.is_business_day(date(2024, 7, 4))
    with pytest.raises(ConventionError):
        get_calendar("../etc")


def test_end_of_month_rule_with_leap_year():
    ts = bond(issue_date=date(2023, 8, 31), maturity_date=date(2025, 8, 31), eom=True)
    assert [p.end for p in build_schedule(ts)] == [
        date(2024, 2, 29), date(2024, 8, 31), date(2025, 2, 28), date(2025, 8, 31)]


@pytest.mark.parametrize("stub,count,first_end,last_start", [
    ("short_first", 5, date(2024, 4, 15), date(2025, 10, 15)),
    ("long_first", 4, date(2024, 10, 15), date(2025, 10, 15)),
    ("short_last", 5, date(2024, 8, 1), date(2026, 2, 1)),
    ("long_last", 4, date(2024, 8, 1), date(2025, 8, 1)),
])
def test_stubs(stub, count, first_end, last_start):
    ts = bond(issue_date=date(2024, 2, 1), maturity_date=date(2026, 4, 15), stub=stub)
    periods = build_schedule(ts)
    assert (len(periods), periods[0].end, periods[-1].start) == (count, first_end, last_start)
    assert periods[0].start == ts.issue_date and periods[-1].end == ts.maturity_date
    assert all(a.end == b.start for a, b in zip(periods, periods[1:]))


def test_maturity_on_holiday_pays_next_business_day_but_accrues_unadjusted():
    ts = bond(issue_date=date(2023, 8, 15), maturity_date=date(2025, 8, 15), calendar="IN")
    last = build_schedule(ts)[-1]
    assert last.end == date(2025, 8, 15) and last.payment == date(2025, 8, 18)


def test_amortization_and_step_up():
    ts = bond(amortization=[{"on": "2028-01-15", "percent": "25"}],
              coupon_steps=[{"on": "2025-01-15", "rate": "0.09"}])
    flows = full_schedule(ts)
    assert sum(f.principal for f in flows) == 100
    assert flows[0].coupon == 4 and flows[10].coupon == F(9, 2)
    assert flows[-1].coupon == F(75 * 9, 200)


def test_amortization_off_coupon_date_rejected():
    with pytest.raises(ConventionError):
        build_schedule(bond(amortization=[{"on": "2028-02-15", "percent": "25"}]))


@pytest.mark.parametrize("settle", [date(2020, 1, 14), date(2030, 1, 15), date(2031, 1, 1)])
def test_settlement_outside_life_rejected(settle):
    with pytest.raises(SettlementError):
        build_legs(bond(), settle)


def test_settlement_on_coupon_date_has_zero_accrued():
    legs = build_legs(bond(), date(2025, 1, 15))
    assert legs.accrued == 0 and legs.periods[0] == 1 and len(legs.flows) == 10


def test_ex_coupon_gives_negative_accrued_and_drops_coupon():
    ts = bond(ex_coupon_days=5)
    legs = build_legs(ts, date(2025, 1, 10))
    assert legs.accrued == -8 * F(5, 360)
    assert legs.flows[0].coupon == 0
