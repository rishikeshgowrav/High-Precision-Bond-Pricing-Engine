"""Vectorized float64 pricing kernel.

A batch is two ``(n_bonds, width)`` arrays (cash flows and discounting offsets in
compounding periods) padded with zeros. All work is done in log-price space with
log-sum-exp, so extreme yields and 100-year bonds cannot overflow, and Newton's
method sees a nearly linear function.

Every row is computed and frozen independently, so a bond's result does not
depend on what else is in the batch.
"""
from dataclasses import dataclass

import numpy as np

YIELD_CEILING = 100.0  # 10,000%
TOLERANCE = 1e-13  # on log price
MAX_ITERATIONS = 200

OK, NO_SOLUTION = 0, 1


@dataclass(frozen=True)
class Matrix:
    amounts: np.ndarray  # (n, w)
    periods: np.ndarray  # (n, w)
    freq: np.ndarray  # (n,)
    simple: np.ndarray  # (n,) bool

    def __len__(self) -> int:
        return len(self.freq)

    def take(self, idx) -> "Matrix":
        return Matrix(self.amounts[idx], self.periods[idx], self.freq[idx], self.simple[idx])


def _log_amounts(amounts: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(amounts)


def _evaluate(m: Matrix, log_cf: np.ndarray, y: np.ndarray):
    """Returns (log dirty price, d log P / dy, flow weights)."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        base = np.where(m.simple, 0.0, y / m.freq)
        x = log_cf - m.periods * np.log1p(base)[:, None]
        top = x.max(axis=1)
        e = np.exp(x - top[:, None])
        total = e.sum(axis=1)
        log_p = top + np.log(total)
        weights = e / total[:, None]
        slope = -(weights * m.periods).sum(axis=1) / (m.freq + y)
        if m.simple.any():
            tau = m.periods[:, 0] / m.freq
            log_p = np.where(m.simple, log_p - np.log1p(y * tau), log_p)
            slope = np.where(m.simple, -tau / (1.0 + y * tau), slope)
    return log_p, slope, weights


def dirty_price(m: Matrix, y: np.ndarray) -> np.ndarray:
    """NaN where the yield is at or below the pole of the discount factor."""
    y = np.asarray(y, dtype=np.float64)
    log_p, _, _ = _evaluate(m, _log_amounts(m.amounts), y)
    with np.errstate(over="ignore"):
        price = np.exp(log_p)
    return np.where(y > lower_bound(m, 1.0), price, np.nan)


def lower_bound(m: Matrix, shrink: float = 0.99) -> np.ndarray:
    tau = m.periods[:, 0] / m.freq
    with np.errstate(divide="ignore"):
        return np.where(m.simple, -shrink / tau, -shrink * m.freq)


def solve_yield(m: Matrix, dirty: np.ndarray, guess: float = 0.07):
    """Safeguarded Newton (bisection whenever a step leaves the bracket).

    Returns ``(yield, status, iterations)``; unsolvable rows are NaN.
    """
    dirty = np.asarray(dirty, dtype=np.float64)
    n = len(m)
    log_cf = _log_amounts(m.amounts)
    with np.errstate(divide="ignore", invalid="ignore"):
        target = np.log(dirty)
    lo = lower_bound(m)
    hi = np.full(n, YIELD_CEILING)
    solvable = np.isfinite(target)
    solvable &= _evaluate(m, log_cf, lo)[0] >= target
    solvable &= _evaluate(m, log_cf, hi)[0] <= target

    y = np.where(solvable, np.clip(guess, lo, hi), np.nan)
    iterations = np.zeros(n, dtype=np.int32)
    active = np.flatnonzero(solvable)
    for _ in range(MAX_ITERATIONS):
        if not active.size:
            break
        iterations[active] += 1
        ya = y[active]
        log_p, slope, _ = _evaluate(m.take(active), log_cf[active], ya)
        gap = log_p - target[active]
        above = gap > 0  # price too high -> yield too low
        lo[active] = np.where(above, ya, lo[active])
        hi[active] = np.where(above, hi[active], ya)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = ya - gap / slope
        inside = np.isfinite(step) & (step >= lo[active]) & (step <= hi[active])
        mid = 0.5 * (lo[active] + hi[active])
        done = (np.abs(gap) < TOLERANCE) | (hi[active] - lo[active] <= 2e-16 * np.maximum(1.0, np.abs(ya)))
        y[active] = np.where(inside, step, np.where(done, ya, mid))
        active = active[~done]
    status = np.where(solvable, OK, NO_SOLUTION).astype(np.int8)
    status[active] = NO_SOLUTION
    y[active] = np.nan
    return y, status, iterations


def risk(m: Matrix, y: np.ndarray) -> dict[str, np.ndarray]:
    y = np.asarray(y, dtype=np.float64)
    log_p, _, w = _evaluate(m, _log_amounts(m.amounts), y)
    with np.errstate(over="ignore", invalid="ignore"):
        dirty = np.exp(log_p)
        tau = m.periods[:, 0] / m.freq
        growth = 1.0 + y / m.freq
        macaulay = np.where(m.simple, tau, (w * m.periods).sum(axis=1) / m.freq)
        modified = np.where(m.simple, tau / (1.0 + y * tau), macaulay / growth)
        convexity = np.where(
            m.simple, 2.0 * modified**2,
            (w * m.periods * (m.periods + 1.0)).sum(axis=1) / m.freq**2 / growth**2,
        )
    return {"dirty": dirty, "macaulay": macaulay, "modified": modified,
            "convexity": convexity, "dv01": modified * dirty * 1e-4}
