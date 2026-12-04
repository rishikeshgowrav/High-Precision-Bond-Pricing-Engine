from datetime import date

from bondengine.instruments.isin import check_digit
from bondengine.instruments.termsheet import TermSheet


def isin(n: int) -> str:
    body = f"IN{n:09d}"
    return body + str(check_digit(body))


def bond(**overrides) -> TermSheet:
    base = dict(isin=isin(1), issue_date=date(2020, 1, 15), maturity_date=date(2030, 1, 15),
                coupon_rate="0.08", frequency=2, day_count="30/360", calendar="WEEKEND")
    base.update(overrides)
    return TermSheet(**base)
