"""Size-adjusted quotes implied by constant-elasticity demand.

If Q = Q0 * (P/P0)^e, then clearing a size Q above the typical size Q0 needs a
price concession of (Q/Q0)^(1/|e|).
"""
import math

from ..errors import MarketDataError

MAX_FACTOR = 1.10


def execution_price(mid: float, quantity: float, typical: float, elasticity: float, client_side: str) -> float:
    if not (mid > 0 and quantity > 0 and typical > 0):
        raise MarketDataError("price and quantities must be positive")
    if client_side not in ("buy", "sell"):
        raise MarketDataError("client_side must be buy or sell")
    if not math.isfinite(elasticity) or elasticity >= 0:
        raise MarketDataError("a downward-sloping demand estimate (elasticity < 0) is required")
    if quantity <= typical:
        return mid
    log_factor = math.log(quantity / typical) / -elasticity
    factor = math.exp(min(log_factor, math.log(MAX_FACTOR)))
    return mid * factor if client_side == "buy" else mid / factor
