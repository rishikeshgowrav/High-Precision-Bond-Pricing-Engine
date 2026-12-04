"""Coupon schedule generation with front or back stubs and the end-of-month rule."""
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

from ..conventions.calendar import get_calendar
from ..conventions.dates import add_months
from ..errors import ConventionError
from .termsheet import Stub, TermSheet


@dataclass(frozen=True, slots=True)
class Period:
    start: date  # unadjusted accrual start
    end: date  # unadjusted accrual end
    payment: date  # business-day adjusted
    ex_date: date  # settlement on/after this date does not receive the coupon
    ref_start: date  # regular (quasi) period used by ICMA fractions
    ref_end: date


def _unadjusted_boundaries(ts: TermSheet) -> list[date]:
    months = 12 // ts.frequency
    backward = ts.stub in (Stub.SHORT_FIRST, Stub.LONG_FIRST)
    anchor, limit, sign = (
        (ts.maturity_date, ts.issue_date, -1) if backward else (ts.issue_date, ts.maturity_date, 1)
    )
    inner: list[date] = []
    k = 1
    while True:
        d = add_months(anchor, sign * k * months, ts.eom)  # step from the anchor: no drift
        if (d - limit).days * sign >= 0:
            exact = d == limit
            break
        inner.append(d)
        k += 1
    if not exact and ts.stub in (Stub.LONG_FIRST, Stub.LONG_LAST) and inner:
        inner.pop()
    if backward:
        return [ts.issue_date, *reversed(inner), ts.maturity_date]
    return [ts.issue_date, *inner, ts.maturity_date]


@lru_cache(maxsize=100_000)
def build_schedule(ts: TermSheet) -> tuple[Period, ...]:
    """Cached per term sheet (term sheets are immutable and hashable)."""
    calendar = get_calendar(ts.calendar)
    bounds = _unadjusted_boundaries(ts)
    months = 12 // ts.frequency
    backward = ts.stub in (Stub.SHORT_FIRST, Stub.LONG_FIRST)
    periods = []
    for i, (start, end) in enumerate(zip(bounds, bounds[1:])):
        ref_start, ref_end = start, end
        if backward and i == 0:
            ref_start = add_months(end, -months, ts.eom)
        elif not backward and i == len(bounds) - 2:
            ref_end = add_months(start, months, ts.eom)
        payment = calendar.adjust(end, ts.business_day_rule)
        ex_date = calendar.add_business_days(payment, -ts.ex_coupon_days) if ts.ex_coupon_days else payment
        periods.append(Period(start, end, payment, ex_date, ref_start, ref_end))
    coupon_dates = {p.end for p in periods[:-1]}
    for label, items in (("amortization", ts.amortization), ("call", ts.calls)):
        for item in items:
            if item.on not in coupon_dates:
                raise ConventionError(f"{label} date {item.on} is not a coupon date")
    return tuple(periods)
