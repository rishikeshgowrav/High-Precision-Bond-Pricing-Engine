"""Curve-based valuation: model price, Z-spread, G-spread, key-rate durations."""
from collections.abc import Sequence

import numpy as np

from ..cashflows import Legs
from ..errors import NoSolutionError
from ..marketdata.curve import ZeroCurve, flow_times, year_time

KEY_TENORS = (0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0)


def _discounted(curve: ZeroCurve, legs: Legs):
    """Flow times from settlement and log present values (curve only, no spread)."""
    times = flow_times(legs, legs.settlement)
    start = year_time(curve.reference, legs.settlement)
    amounts = np.array([float(a) for a in legs.amounts])
    live = amounts > 0
    absolute = times[live] + start
    log_pv = np.log(amounts[live]) + curve.log_df(absolute) - curve.log_df(start)
    return times[live], log_pv, absolute


def _log_sum(x: np.ndarray):
    top = x.max()
    e = np.exp(x - top)
    return top + np.log(e.sum()), e / e.sum()


def model_dirty(curve: ZeroCurve, legs: Legs, spread: float = 0.0) -> float:
    t, log_pv, _ = _discounted(curve, legs)
    return float(np.exp(_log_sum(log_pv - spread * t)[0]))


def z_spread(curve: ZeroCurve, legs: Legs, dirty: float) -> float:
    """Constant continuously-compounded spread over the zero curve."""
    if not np.isfinite(dirty) or dirty <= 0:
        raise NoSolutionError("dirty price must be positive and finite")
    t, log_pv, _ = _discounted(curve, legs)
    if (t <= 0).all():
        raise NoSolutionError("no future cash flows to spread over")
    target = np.log(dirty)

    def gap(z: float):
        value, w = _log_sum(log_pv - z * t)
        return value - target, -float(np.dot(w, t))

    lo, hi = -5.0, 50.0
    if gap(lo)[0] < 0 or gap(hi)[0] > 0:
        raise NoSolutionError(f"no spread reproduces dirty price {dirty}")
    z = 0.0
    for _ in range(200):
        g, slope = gap(z)
        if g > 0:
            lo = z
        else:
            hi = z
        step = z - g / slope if slope else np.nan
        if abs(g) < 1e-13:
            return float(step if np.isfinite(step) else z)
        z = step if lo <= step <= hi else 0.5 * (lo + hi)
    raise NoSolutionError("spread solver did not converge")


def g_spread(ytm: float, years: float, government: Sequence[tuple[float, float]]) -> float:
    """Bond yield minus the government yield interpolated at its maturity."""
    points = sorted(government)
    xs, ys = zip(*points)
    return float(ytm - np.interp(years, xs, ys))


def key_rate_durations(
    curve: ZeroCurve, legs: Legs, spread: float = 0.0, bump: float = 1e-5,
    tenors: Sequence[float] = KEY_TENORS,
) -> dict[float, float]:
    """Triangular zero-rate bumps that sum to one, so KRDs add up to the
    effective (parallel-shift) duration."""
    t, log_pv, absolute = _discounted(curve, legs)
    base = log_pv - spread * t
    price = np.exp(_log_sum(base)[0])
    out = {}
    for k, tenor in enumerate(tenors):
        unit = np.zeros(len(tenors))
        unit[k] = 1.0
        weight = np.interp(absolute, tenors, unit)
        up = np.exp(_log_sum(base - bump * weight * t)[0])
        down = np.exp(_log_sum(base + bump * weight * t)[0])
        out[tenor] = float((down - up) / (2 * bump * price))
    return out


def effective_duration(curve: ZeroCurve, legs: Legs, spread: float = 0.0, bump: float = 1e-5) -> float:
    price = model_dirty(curve, legs, spread)
    up, down = model_dirty(curve, legs, spread + bump), model_dirty(curve, legs, spread - bump)
    return (down - up) / (2 * bump * price)
