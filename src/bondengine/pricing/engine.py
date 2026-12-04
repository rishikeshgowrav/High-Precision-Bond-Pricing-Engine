"""Single-instrument pricing facade (production float path)."""
from dataclasses import dataclass
from datetime import date

import numpy as np

from ..cashflows import Legs, build_legs
from ..errors import NoSolutionError
from ..instruments.termsheet import CallDate, TermSheet
from . import kernel
from .matrix import to_matrix


@dataclass(frozen=True)
class Valuation:
    settlement: date
    yield_: float
    dirty: float
    clean: float
    accrued: float
    macaulay: float
    modified: float
    convexity: float
    dv01: float


@dataclass(frozen=True)
class Exercise:
    call: CallDate | None  # None means held to maturity
    yield_: float
    dirty: float


def _valuation(legs: Legs, y: float) -> Valuation:
    m = to_matrix([legs])
    r = kernel.risk(m, np.array([y]))
    accrued = float(legs.accrued)
    dirty = float(r["dirty"][0])
    if not np.isfinite(dirty):
        raise NoSolutionError(f"no finite price at yield {y}")
    return Valuation(legs.settlement, y, dirty, dirty - accrued, accrued,
                     *(float(r[k][0]) for k in ("macaulay", "modified", "convexity", "dv01")))


def solve_legs(legs: Legs, dirty: float) -> float:
    y, status, _ = kernel.solve_yield(to_matrix([legs]), np.array([dirty]))
    if status[0] != kernel.OK:
        raise NoSolutionError(f"no yield reproduces dirty price {dirty}")
    return float(y[0])


def _check_quote(clean: float) -> None:
    """Accrued interest can make ``clean + accrued`` positive for a nonsense quote."""
    if not (np.isfinite(clean) and clean > 0):
        raise NoSolutionError(f"clean price must be positive and finite, got {clean}")


def from_yield(ts: TermSheet, settlement: date, y: float) -> Valuation:
    legs = build_legs(ts, settlement)
    if not np.isfinite(y) or not y > kernel.lower_bound(to_matrix([legs]), 1.0)[0]:
        raise NoSolutionError(f"yield {y} is outside the valid domain")
    return _valuation(legs, float(y))


def from_clean_price(ts: TermSheet, settlement: date, clean: float) -> Valuation:
    """Yield to maturity (and risk) implied by a quoted clean price."""
    legs = build_legs(ts, settlement)
    _check_quote(clean)
    return _valuation(legs, solve_legs(legs, clean + float(legs.accrued)))


def exercises(ts: TermSheet, settlement: date, clean: float) -> list[Exercise]:
    """Yield to maturity and to every remaining call date."""
    _check_quote(clean)
    out = []
    for call in (None, *(c for c in ts.calls if c.on > settlement)):
        legs = build_legs(ts, settlement, call)
        dirty = clean + float(legs.accrued)
        out.append(Exercise(call, solve_legs(legs, dirty), dirty))
    return out


def yield_to_worst(ts: TermSheet, settlement: date, clean: float) -> Exercise:
    return min(exercises(ts, settlement, clean), key=lambda e: e.yield_)


def price_to_worst(ts: TermSheet, settlement: date, y: float) -> float:
    """Lowest clean price at yield ``y`` across maturity and all call dates."""
    prices = []
    for call in (None, *(c for c in ts.calls if c.on > settlement)):
        legs = build_legs(ts, settlement, call)
        prices.append(_valuation(legs, y).clean)
    return min(prices)
