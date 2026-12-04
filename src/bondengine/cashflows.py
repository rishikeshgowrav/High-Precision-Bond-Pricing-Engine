"""Projects a term sheet at a settlement date into exact pricing legs.

All convention logic lives here. Pricing engines only see ``Legs``: exact cash
flows, their discounting offsets, and accrued interest. All amounts are per 100
of original face.
"""
from dataclasses import dataclass
from datetime import date
from fractions import Fraction

from .conventions.calendar import get_calendar
from .conventions.daycount import THIRTY_FAMILY, DayCount, icma_fraction, year_fraction
from .errors import SettlementError
from .instruments.schedule import Period, build_schedule
from .instruments.termsheet import CallDate, Kind, TermSheet


@dataclass(frozen=True, slots=True)
class CashFlow:
    period_start: date
    period_end: date
    payment_date: date
    rate: Fraction
    outstanding: Fraction  # percent of original face outstanding during the period
    coupon: Fraction
    principal: Fraction

    @property
    def total(self) -> Fraction:
        return self.coupon + self.principal


@dataclass(frozen=True, slots=True)
class Legs:
    settlement: date
    flows: tuple[CashFlow, ...]  # flows still owed to a buyer settling on ``settlement``
    amounts: tuple[Fraction, ...]
    periods: tuple[Fraction, ...]  # discounting offsets, in compounding periods
    frequency: int
    simple: bool  # money-market discounting 1/(1+y*t)
    accrued: Fraction


def settlement_date(ts: TermSheet, trade_date: date) -> date:
    return get_calendar(ts.calendar).add_business_days(trade_date, ts.settlement_days)


def _fraction(ts: TermSheet, p: Period, start: date, end: date) -> Fraction:
    """Accrual year fraction inside coupon period ``p``."""
    return year_fraction(
        start, end, ts.day_count, ref_start=p.ref_start, ref_end=p.ref_end,
        freq=ts.frequency, eom=ts.eom, termination=ts.maturity_date,
        calendar=get_calendar(ts.calendar) if ts.day_count == DayCount.BUS_252 else None,
    )


def _compounding_periods(ts: TermSheet, p: Period, start: date, end: date) -> Fraction:
    """Compounding periods between two dates of period ``p``.

    A regular coupon period counts as exactly one (street convention).
    """
    if ts.day_count in THIRTY_FAMILY:
        return _fraction(ts, p, start, end) * ts.frequency
    return icma_fraction(start, end, p.ref_start, p.ref_end, ts.frequency, ts.eom) * ts.frequency


def full_schedule(ts: TermSheet) -> tuple[CashFlow, ...]:
    """Every contractual cash flow from issue to maturity."""
    outstanding = Fraction(100)
    repay = {a.on: Fraction(a.percent) for a in ts.amortization}
    periods = build_schedule(ts)
    flows = []
    for i, p in enumerate(periods):
        rate = Fraction(ts.coupon_rate)
        for step in ts.coupon_steps:
            if step.on <= p.start:
                rate = Fraction(step.rate)
        coupon = outstanding * rate * _fraction(ts, p, p.start, p.end) if rate else Fraction(0)
        if i == len(periods) - 1:
            principal = outstanding * Fraction(ts.redemption) / 100
        else:
            principal = repay.get(p.end, Fraction(0))
        flows.append(CashFlow(p.start, p.end, p.payment, rate, outstanding, coupon, principal))
        outstanding -= repay.get(p.end, Fraction(0))
    return tuple(flows)


def _check_settlement(ts: TermSheet, settlement: date) -> None:
    if settlement < ts.issue_date:
        raise SettlementError(f"settlement {settlement} precedes issue date {ts.issue_date}")
    if settlement >= ts.maturity_date:
        raise SettlementError(f"settlement {settlement} is on or after maturity {ts.maturity_date}")


def _tbill_legs(ts: TermSheet, settlement: date) -> Legs:
    cal = get_calendar(ts.calendar)
    t = year_fraction(settlement, ts.maturity_date, ts.day_count, calendar=cal, freq=1)
    if t <= 0:
        raise SettlementError("no accrual time remains before maturity")
    amount = Fraction(ts.redemption)
    pay = cal.adjust(ts.maturity_date, ts.business_day_rule)
    flow = CashFlow(ts.issue_date, ts.maturity_date, pay, Fraction(0), Fraction(100), Fraction(0), amount)
    return Legs(settlement, (flow,), (amount,), (t,), 1, True, Fraction(0))


def build_legs(ts: TermSheet, settlement: date, call: CallDate | None = None) -> Legs:
    """Legs to maturity, or to ``call`` if given."""
    _check_settlement(ts, settlement)
    if ts.kind == Kind.TBILL:
        return _tbill_legs(ts, settlement)
    if call is not None and call.on <= settlement:
        raise SettlementError(f"call date {call.on} is not after settlement")

    periods = build_schedule(ts)
    flows = full_schedule(ts)
    first = next(i for i, p in enumerate(periods) if p.end > settlement)
    current = periods[first]
    ex_coupon = ts.ex_coupon_days > 0 and settlement >= current.ex_date
    live = flows[first]

    if ex_coupon:
        accrued = -live.outstanding * live.rate * _fraction(ts, current, settlement, current.end)
    else:
        accrued = live.outstanding * live.rate * _fraction(ts, current, current.start, settlement)

    offset = (_compounding_periods(ts, current, current.start, current.end)
              - _compounding_periods(ts, current, current.start, settlement))

    used: list[CashFlow] = []
    offsets: list[Fraction] = []
    for i in range(first, len(periods)):
        p, f = periods[i], flows[i]
        if i > first:
            offset += _compounding_periods(ts, p, p.start, p.end)
        coupon = Fraction(0) if (ex_coupon and i == first) else f.coupon
        called = call is not None and p.end == call.on
        principal = f.outstanding * Fraction(call.price) / 100 if called else f.principal
        used.append(CashFlow(f.period_start, f.period_end, f.payment_date, f.rate,
                             f.outstanding, coupon, principal))
        offsets.append(offset)
        if called:
            break
    simple = ts.final_period_simple and len(used) == 1
    return Legs(settlement, tuple(used), tuple(f.total for f in used), tuple(offsets),
                ts.frequency, simple, accrued)
