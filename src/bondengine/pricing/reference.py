"""Reference engine: 40-digit Decimal arithmetic.

Slow and deliberately written differently from the vector kernel (direct price
sums, and a derivative-free Illinois solver) so that agreement is meaningful.
"""
from decimal import Context, Decimal, localcontext
from fractions import Fraction

from ..cashflows import Legs
from ..errors import NoSolutionError

CONTEXT = Context(prec=40)


def _dec(x: Fraction) -> Decimal:
    return Decimal(x.numerator) / Decimal(x.denominator)


def dirty_price(legs: Legs, y: Decimal) -> Decimal:
    with localcontext(CONTEXT):
        m = Decimal(legs.frequency)
        if legs.simple:
            growth = 1 + y * (_dec(legs.periods[0]) / m)
            if growth <= 0:
                raise NoSolutionError("yield is below the discount-factor pole")
            return +(_dec(legs.amounts[0]) / growth)
        base = 1 + y / m
        if base <= 0:
            raise NoSolutionError("yield is below the discount-factor pole")
        log_base = base.ln()
        total = Decimal(0)
        for amount, n in zip(legs.amounts, legs.periods):
            if amount:
                total += _dec(amount) * (-_dec(n) * log_base).exp()
        return +total


def accrued(legs: Legs) -> Decimal:
    with localcontext(CONTEXT):
        return _dec(legs.accrued)


def solve_yield(legs: Legs, dirty: Decimal, tolerance: Decimal = Decimal("1e-22")) -> Decimal:
    with localcontext(CONTEXT):
        if dirty <= 0:
            raise NoSolutionError("dirty price must be positive")
        target = dirty.ln()

        def gap(y: Decimal) -> Decimal:
            return dirty_price(legs, y).ln() - target

        lo, hi = Decimal(0), Decimal("0.1")
        pole = Decimal(-1) / _dec(legs.periods[0] / legs.frequency) if legs.simple else Decimal(-legs.frequency)
        step = Decimal("0.5")
        while gap(lo) < 0:
            lo = pole + (lo - pole) * step
            if lo - pole < Decimal("1e-12"):
                raise NoSolutionError("price is above anything a yield can produce")
        while gap(hi) > 0:
            hi *= 2
            if hi > 128:
                raise NoSolutionError("price is below anything a yield can produce")
        f_lo, f_hi = gap(lo), gap(hi)
        side = 0
        for _ in range(300):
            mid = (lo * f_hi - hi * f_lo) / (f_hi - f_lo)
            f_mid = gap(mid)
            if abs(f_mid) < tolerance:
                return mid
            if f_mid > 0:
                lo, f_lo = mid, f_mid
                if side == 1:
                    f_hi /= 2
                side = 1
            else:
                hi, f_hi = mid, f_mid
                if side == -1:
                    f_lo /= 2
                side = -1
        raise NoSolutionError("reference solver did not converge")
