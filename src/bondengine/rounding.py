"""The single output-rounding policy: banker's rounding, applied only at the edge."""
from decimal import ROUND_HALF_EVEN, Decimal

PLACES = {
    "price": 8, "accrued": 8, "yield": 10, "spread": 10,
    "duration": 8, "convexity": 8, "dv01": 10, "elasticity": 8,
}


def fmt(value: float | None, kind: str) -> str:
    if value is None or value != value:  # None or NaN
        return ""
    quantum = Decimal(1).scaleb(-PLACES[kind])
    out = Decimal(repr(float(value))).quantize(quantum, rounding=ROUND_HALF_EVEN)
    return f"{out if out != 0 else abs(out):f}"
