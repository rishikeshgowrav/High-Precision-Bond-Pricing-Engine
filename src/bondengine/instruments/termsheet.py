"""Validated, immutable term sheets. Invalid input fails here, at the edge."""
import hashlib
import json
from datetime import date
from decimal import Decimal
from enum import Enum
from functools import cached_property

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..conventions.calendar import BusinessDayRule
from ..conventions.daycount import DayCount
from .isin import is_valid_isin


class Kind(str, Enum):
    BOND = "bond"  # fixed, zero (rate 0), step-up, amortizing, callable
    TBILL = "tbill"  # discount instrument quoted on a simple money-market yield


class Stub(str, Enum):
    SHORT_FIRST = "short_first"
    LONG_FIRST = "long_first"
    SHORT_LAST = "short_last"
    LONG_LAST = "long_last"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AmortStep(_Frozen):
    on: date
    percent: Decimal = Field(gt=0, lt=100)  # share of original face repaid


class RateStep(_Frozen):
    on: date  # applies to coupon periods starting on or after this date
    rate: Decimal = Field(ge=0, le=1)


class CallDate(_Frozen):
    on: date
    price: Decimal = Field(gt=0, le=200)  # per 100 of outstanding face


class TermSheet(_Frozen):
    isin: str
    kind: Kind = Kind.BOND
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal = Field(default=Decimal(0), ge=0, le=1)  # 0.0718 means 7.18%
    frequency: int = 2  # coupons (and yield compounding periods) per year
    day_count: DayCount = DayCount.THIRTY_360
    calendar: str = "WEEKEND"
    business_day_rule: BusinessDayRule = BusinessDayRule.FOLLOWING
    eom: bool = False
    stub: Stub = Stub.SHORT_FIRST
    settlement_days: int = Field(default=1, ge=0, le=10)
    ex_coupon_days: int = Field(default=0, ge=0, le=30)  # business days before payment
    redemption: Decimal = Field(default=Decimal(100), gt=0, le=200)
    final_period_simple: bool = True
    amortization: tuple[AmortStep, ...] = ()
    coupon_steps: tuple[RateStep, ...] = ()
    calls: tuple[CallDate, ...] = ()
    sector: str = "UNSPECIFIED"
    rating: str = "NR"

    @field_validator("isin")
    @classmethod
    def _isin(cls, value: str) -> str:
        if not is_valid_isin(value):
            raise ValueError(f"invalid ISIN {value!r}")
        return value

    @model_validator(mode="after")
    def _consistency(self) -> "TermSheet":
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be after issue_date")
        if not 1900 <= self.issue_date.year <= 2150 or self.maturity_date.year - self.issue_date.year > 110:
            raise ValueError("instrument life is outside the supported range")
        if self.frequency not in (1, 2, 4, 12):
            raise ValueError("frequency must be 1, 2, 4 or 12")
        if self.kind == Kind.TBILL:
            if self.coupon_rate or self.amortization or self.coupon_steps or self.calls:
                raise ValueError("a T-bill has no coupons, amortization or calls")
            if (self.maturity_date - self.issue_date).days > 400:
                raise ValueError("a T-bill matures within about one year")
            if self.day_count == DayCount.ACT_ACT_ICMA:
                raise ValueError("T-bills need a day count that works without coupon periods")
        if sum((a.percent for a in self.amortization), Decimal(0)) >= 100:
            raise ValueError("amortization before maturity must total below 100%")
        for name in ("amortization", "coupon_steps", "calls"):
            dates = [item.on for item in getattr(self, name)]
            if dates != sorted(set(dates)):
                raise ValueError(f"{name} dates must be strictly increasing")
            if any(not self.issue_date < d < self.maturity_date for d in dates):
                raise ValueError(f"{name} dates must lie inside the bond's life")
        return self

    @cached_property
    def fingerprint(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()
