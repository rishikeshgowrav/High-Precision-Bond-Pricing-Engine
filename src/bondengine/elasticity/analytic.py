"""Price elasticity with respect to yield, from duration and convexity."""
from ..pricing.engine import Valuation


def price_yield_elasticity(v: Valuation) -> float:
    """(dP/P) / (dy/y) = -ModDur * y."""
    return -v.modified * v.yield_


def price_change_estimate(v: Valuation, dy: float) -> float:
    """Second-order estimate of the relative dirty-price change for a yield shift."""
    return -v.modified * dy + 0.5 * v.convexity * dy * dy
