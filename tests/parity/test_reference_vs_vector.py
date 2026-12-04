"""The float64 kernel must agree with the 40-digit Decimal engine."""
import random
from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from bondengine.cashflows import build_legs
from bondengine.pricing import kernel, reference
from bondengine.pricing.matrix import to_matrix
from bondengine.synth import universe

AS_OF = date(2026, 12, 4)


@pytest.fixture(scope="module")
def sample():
    legs = [build_legs(ts, AS_OF) for ts in universe(250, seed=2024, as_of=AS_OF)]
    rng = random.Random(7)
    ys = np.array([rng.uniform(-0.01, 0.25) for _ in legs])
    return legs, ys


def test_price_parity(sample):
    legs, ys = sample
    fast = kernel.dirty_price(to_matrix(legs), ys)
    for leg, y, price in zip(legs, ys, fast):
        exact = float(reference.dirty_price(leg, Decimal(repr(float(y)))))
        assert abs(price - exact) <= 1e-12 * max(1.0, exact)


def test_yield_parity(sample):
    legs, ys = sample
    matrix = to_matrix(legs)
    prices = kernel.dirty_price(matrix, ys)
    solved, status, iterations = kernel.solve_yield(matrix, prices)
    assert (status == kernel.OK).all()
    assert iterations.max() < 60
    for leg, price, y in list(zip(legs, prices, solved))[::5]:
        exact = float(reference.solve_yield(leg, Decimal(repr(float(price)))))
        assert abs(y - exact) < 1e-10
