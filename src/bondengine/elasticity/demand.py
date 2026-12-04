"""Empirical price elasticity of demand from executed requests-for-quote.

    ln Q = a(isin, side) + e * x + u,   x = +ln(P/mid) if the client buys,
                                         x = -ln(P/mid) if the client sells

so ``e < 0`` is a normal demand curve on both sides. The per-(ISIN, side) fixed
effect is removed by demeaning; standard errors are heteroskedasticity-robust
(HC1). Sparse bonds are shrunk toward their sector (empirical Bayes).

Limitation: this assumes the offered price offset is not itself chosen in
response to unobserved demand. With live data that needs an instrument (for
example dealer inventory).
"""
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..errors import MarketDataError
from ..marketdata.loader import Rfq

Z95 = 1.959963984540054


@dataclass(frozen=True)
class Elasticity:
    value: float
    std_error: float
    n_obs: int
    source: str  # "bond", "shrunk" or "sector"

    @property
    def ci95(self) -> tuple[float, float]:
        return self.value - Z95 * self.std_error, self.value + Z95 * self.std_error


def _within(rows: Sequence[Rfq]):
    groups: dict[tuple[str, str], list[Rfq]] = {}
    for r in rows:
        groups.setdefault((r.isin, r.side), []).append(r)
    xs, ys = [], []
    for key in sorted(groups):
        members = sorted(groups[key], key=lambda r: (r.price, r.mid, r.quantity))
        sign = 1.0 if key[1] == "buy" else -1.0
        x = np.array([sign * math.log(r.price / r.mid) for r in members])
        y = np.array([math.log(r.quantity) for r in members])
        xs.append(x - x.mean())
        ys.append(y - y.mean())
    return np.concatenate(xs), np.concatenate(ys), len(groups)


def estimate(rows: Sequence[Rfq]) -> Elasticity:
    if not rows:
        raise MarketDataError("no observations")
    x, y, n_groups = _within(rows)
    dof = len(x) - n_groups - 1
    sxx = float(x @ x)
    if dof < 3 or sxx <= 1e-14:
        raise MarketDataError("not enough price variation to identify an elasticity")
    slope = float(x @ y) / sxx
    residual = y - slope * x
    variance = float((x * x) @ (residual * residual)) / sxx**2 * len(x) / dof
    return Elasticity(slope, math.sqrt(variance), len(x), "bond")


def estimate_universe(rows: Sequence[Rfq], min_obs: int = 15) -> dict[str, Elasticity]:
    """One estimate per ISIN, shrunk toward the sector estimate."""
    by_sector: dict[str, list[Rfq]] = {}
    by_isin: dict[str, list[Rfq]] = {}
    for r in rows:
        by_sector.setdefault(r.sector, []).append(r)
        by_isin.setdefault(r.isin, []).append(r)
    sectors = {}
    for name in sorted(by_sector):
        try:
            sectors[name] = estimate(by_sector[name])
        except MarketDataError:
            continue

    own: dict[str, Elasticity] = {}
    for isin in sorted(by_isin):
        if len(by_isin[isin]) >= min_obs:
            try:
                own[isin] = estimate(by_isin[isin])
            except MarketDataError:
                pass

    out: dict[str, Elasticity] = {}
    for isin in sorted(by_isin):
        sector_name = by_isin[isin][0].sector
        prior = sectors.get(sector_name)
        if prior is None:
            if isin in own:
                out[isin] = own[isin]
            continue
        if isin not in own:
            out[isin] = Elasticity(prior.value, prior.std_error, len(by_isin[isin]), "sector")
            continue
        # Between-bond variance (method of moments) inside the sector.
        peers = [own[k] for k in own if by_isin[k][0].sector == sector_name]
        spread = float(np.var([p.value for p in peers])) if len(peers) > 1 else 0.0
        tau2 = max(spread - float(np.mean([p.std_error**2 for p in peers])), prior.std_error**2, 1e-12)
        e = own[isin]
        weight = tau2 / (tau2 + e.std_error**2)
        value = weight * e.value + (1 - weight) * prior.value
        out[isin] = Elasticity(value, math.sqrt(weight) * e.std_error, e.n_obs, "shrunk")
    return out
