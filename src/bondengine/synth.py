"""Seeded random instrument universe for stress, parity and out-of-sample runs."""
import random
from datetime import date, timedelta
from decimal import Decimal

from .conventions.daycount import DayCount
from .conventions.dates import add_months
from .instruments.isin import check_digit
from .instruments.schedule import build_schedule
from .instruments.termsheet import TermSheet

SECTORS = ("SOVEREIGN", "BANK", "NBFC", "INFRA", "CORPORATE")
RATINGS = ("AAA", "AA+", "AA", "A")


def make_isin(n: int, prefix: str = "INX") -> str:
    body = f"{prefix}{n:0{11 - len(prefix)}d}"
    return body + str(check_digit(body))


def random_bond(rng: random.Random, n: int, as_of: date) -> TermSheet:
    """A valid instrument that is alive at ``as_of``."""
    if rng.random() < 0.08:
        maturity = as_of + timedelta(days=rng.randint(10, 300))
        return TermSheet(isin=make_isin(n), kind="tbill", issue_date=maturity - timedelta(days=364),
                         maturity_date=maturity, day_count=DayCount.ACT_365F, frequency=1,
                         calendar="IN", sector="SOVEREIGN", rating="AAA")
    frequency = rng.choice((1, 2, 2, 2, 4, 12))
    day_count = rng.choice([d for d in DayCount if d != DayCount.BUS_252])
    tenor = rng.randint(1, 30)
    issue = as_of - timedelta(days=rng.randint(30, 3000))
    maturity = as_of + timedelta(days=rng.randint(40, tenor * 365 + 40))
    zero = rng.random() < 0.08
    fields = dict(
        isin=make_isin(n), issue_date=issue, maturity_date=maturity, frequency=frequency,
        coupon_rate=Decimal(0) if zero else Decimal(rng.randint(100, 1400)) / 10000,
        day_count=day_count, calendar=rng.choice(("IN", "US", "TARGET", "WEEKEND")),
        business_day_rule=rng.choice(("following", "modified_following", "unadjusted")),
        eom=rng.random() < 0.2,
        stub=rng.choice(("short_first", "long_first", "short_last", "long_last")),
        ex_coupon_days=rng.choice((0, 0, 0, 5)),
        sector=rng.choice(SECTORS), rating=rng.choice(RATINGS),
    )
    ts = TermSheet(**fields)
    coupon_dates = [p.end for p in build_schedule(ts)[:-1] if p.end > issue + timedelta(days=1)]
    if coupon_dates and not zero:
        roll = rng.random()
        future = [d for d in coupon_dates if d > add_months(as_of, 3)]
        if roll < 0.08 and future:
            picks = sorted(rng.sample(future, min(3, len(future))))
            fields["amortization"] = [{"on": d, "percent": 20} for d in picks]
        elif roll < 0.16 and future:
            fields["calls"] = [{"on": d, "price": 101} for d in sorted(rng.sample(future, min(3, len(future))))]
        elif roll < 0.22:
            fields["coupon_steps"] = [{"on": rng.choice(coupon_dates), "rate": "0.1"}]
        ts = TermSheet(**fields)
    return ts


def universe(count: int, seed: int, as_of: date) -> list[TermSheet]:
    rng = random.Random(seed)
    return [random_bond(rng, i, as_of) for i in range(count)]
