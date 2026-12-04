"""Holiday calendars and business-day adjustment.

Holidays are data (CSV files), never code. Calendars can be joined with "+".
"""
import csv
import os
from datetime import date, timedelta
from enum import Enum
from functools import lru_cache
from pathlib import Path

from ..errors import ConventionError


class BusinessDayRule(str, Enum):
    UNADJUSTED = "unadjusted"
    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified_following"
    PRECEDING = "preceding"
    MODIFIED_PRECEDING = "modified_preceding"


def data_dir() -> Path:
    env = os.environ.get("BONDENGINE_DATA_DIR")
    return Path(env) if env else Path(__file__).resolve().parents[3] / "data"


class Calendar:
    def __init__(self, name: str, holidays: frozenset[date], weekend: frozenset[int] = frozenset({5, 6})):
        if len(weekend) >= 7:
            raise ConventionError("a calendar needs at least one working weekday")
        self.name = name
        self.holidays = holidays
        self.weekend = weekend

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def _roll(self, d: date, step: int) -> date:
        while not self.is_business_day(d):
            d += timedelta(days=step)
        return d

    def adjust(self, d: date, rule: BusinessDayRule) -> date:
        if rule == BusinessDayRule.UNADJUSTED:
            return d
        if rule == BusinessDayRule.FOLLOWING:
            return self._roll(d, 1)
        if rule == BusinessDayRule.PRECEDING:
            return self._roll(d, -1)
        if rule == BusinessDayRule.MODIFIED_FOLLOWING:
            out = self._roll(d, 1)
            return out if out.month == d.month else self._roll(d, -1)
        out = self._roll(d, -1)
        return out if out.month == d.month else self._roll(d, 1)

    def add_business_days(self, d: date, n: int) -> date:
        step = 1 if n >= 0 else -1
        remaining = abs(n)
        while remaining:
            d += timedelta(days=step)
            if self.is_business_day(d):
                remaining -= 1
        return d


def _load_holidays(name: str) -> frozenset[date]:
    path = data_dir() / "calendars" / f"{name}.csv"
    if not path.is_file():
        raise ConventionError(f"unknown calendar {name!r} (no file {path})")
    with path.open(newline="", encoding="utf-8") as fh:
        rows = csv.DictReader(line for line in fh if not line.startswith("#"))
        return frozenset(date.fromisoformat(r["date"]) for r in rows)


@lru_cache(maxsize=64)
def get_calendar(name: str) -> Calendar:
    """``"WEEKEND"`` has no holidays; ``"IN+US"`` is the union of two calendars."""
    holidays: frozenset[date] = frozenset()
    for part in name.split("+"):
        if not part.replace("_", "").isalnum():
            raise ConventionError(f"invalid calendar name {part!r}")
        if part != "WEEKEND":
            holidays |= _load_holidays(part)
    return Calendar(name, holidays)
