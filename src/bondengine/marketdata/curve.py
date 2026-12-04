"""Zero curve: log-linear discount factors (piecewise-flat forwards), bootstrapped
sequentially from instruments so that every input reprices exactly."""
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from ..cashflows import Legs, build_legs
from ..errors import MarketDataError
from ..instruments.termsheet import TermSheet


def year_time(start: date, end: date) -> float:
    """Curve time axis: ACT/365F."""
    return (end - start).days / 365.0


def flow_times(legs: Legs, reference: date) -> np.ndarray:
    return np.array([year_time(reference, f.payment_date) for f in legs.flows])


@dataclass(frozen=True)
class ZeroCurve:
    reference: date
    times: tuple[float, ...]  # strictly increasing, > 0
    log_dfs: tuple[float, ...]

    def log_df(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        xs = np.array((0.0, *self.times))
        ys = np.array((0.0, *self.log_dfs))
        inside = np.interp(t, xs, ys)
        slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])  # flat forward beyond the last pillar
        return np.where(t > xs[-1], ys[-1] + slope * (t - xs[-1]), inside)

    def df(self, t) -> np.ndarray:
        return np.exp(self.log_df(t))

    def zero_rate(self, t) -> np.ndarray:
        """Continuously compounded."""
        t = np.maximum(np.asarray(t, dtype=np.float64), 1e-8)
        return -self.log_df(t) / t

    def forward_rates(self) -> np.ndarray:
        xs = np.array((0.0, *self.times))
        ys = np.array((0.0, *self.log_dfs))
        return -np.diff(ys) / np.diff(xs)

    def negative_forwards(self) -> list[float]:
        """Pillar end times whose segment implies a negative forward rate."""
        return [t for t, f in zip(self.times, self.forward_rates()) if f < 0]


def bootstrap(reference: date, instruments: Sequence[tuple[TermSheet, float]]) -> ZeroCurve:
    """``instruments`` are (term sheet, clean price) settling on ``reference``."""
    if not instruments:
        raise MarketDataError("no curve instruments")
    prepared = []
    for ts, clean in instruments:
        if not np.isfinite(clean) or clean <= 0:
            raise MarketDataError(f"{ts.isin}: bad curve price {clean}")
        legs = build_legs(ts, reference)
        amounts = np.array([float(a) for a in legs.amounts])
        prepared.append((flow_times(legs, reference), amounts, clean + float(legs.accrued), ts.isin))
    prepared.sort(key=lambda p: (p[0][-1], p[3]))
    times: list[float] = []
    log_dfs: list[float] = []
    for t, amounts, dirty, isin in prepared:
        node = float(t[-1])
        if times and node <= times[-1]:
            raise MarketDataError(f"{isin}: two curve instruments end at the same time")

        def pv(value: float) -> float:
            trial = ZeroCurve(reference, (*times, node), (*log_dfs, value))
            return float(np.dot(amounts, trial.df(t)))

        lo, hi = -60.0, 5.0
        if not pv(lo) <= dirty <= pv(hi):
            raise MarketDataError(f"{isin}: price {dirty:.4f} cannot be fitted on the curve")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if mid <= lo or mid >= hi:
                break
            if pv(mid) > dirty:
                hi = mid
            else:
                lo = mid
        times.append(node)
        log_dfs.append(0.5 * (lo + hi))
    return ZeroCurve(reference, tuple(times), tuple(log_dfs))
