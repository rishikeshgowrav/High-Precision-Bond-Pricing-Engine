"""Small date helpers shared by the convention modules."""
from calendar import monthrange
from datetime import date


def is_last_day_of_month(d: date) -> bool:
    return d.day == monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift by whole months, clamping to month length.

    With ``eom=True`` a month-end anchor always maps to a month end.
    """
    year, month = divmod(d.year * 12 + d.month - 1 + months, 12)
    month += 1
    last = monthrange(year, month)[1]
    if eom and is_last_day_of_month(d):
        return date(year, month, last)
    return date(year, month, min(d.day, last))
