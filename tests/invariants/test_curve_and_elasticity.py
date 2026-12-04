import math
import random
from datetime import date

import numpy as np
import pytest
from hypothesis import given, strategies as st

from bondengine.cashflows import build_legs
from bondengine.elasticity.analytic import price_change_estimate, price_yield_elasticity
from bondengine.elasticity.demand import estimate, estimate_universe
from bondengine.elasticity.impact import execution_price
from bondengine.errors import MarketDataError
from bondengine.marketdata.curve import bootstrap
from bondengine.marketdata.loader import Rfq
from bondengine.pricing import engine, spreads
from helpers import bond, isin

REF = date(2026, 12, 7)


def instruments(coupons):
    return [(bond(isin=isin(10 + i), maturity_date=date(2027 + 2 * i, 1, 15), coupon_rate=f"{c:.4f}"), 100.0)
            for i, c in enumerate(coupons)]


rates = st.lists(st.floats(0.04, 0.09), min_size=2, max_size=8)


@given(rates)
def test_bootstrap_reprices_every_input(coupons):
    # Monotone coupons keep the strip free of negative forwards.
    inst = instruments(sorted(coupons))
    curve = bootstrap(REF, inst)
    for ts, clean in inst:
        legs = build_legs(ts, REF)
        assert abs(spreads.model_dirty(curve, legs) - float(legs.accrued) - clean) < 1e-9
    dfs = curve.df(np.linspace(0.01, 40, 400))
    assert (dfs > 0).all() and (dfs <= 1).all() and (np.diff(dfs) < 0).all()
    assert curve.negative_forwards() == []


@given(st.floats(-0.02, 0.2))
def test_z_spread_round_trip(spread):
    curve = bootstrap(REF, instruments([0.05, 0.06, 0.065, 0.07]))
    legs = build_legs(bond(maturity_date=date(2033, 1, 15)), REF)
    dirty = spreads.model_dirty(curve, legs, spread)
    assert abs(spreads.z_spread(curve, legs, dirty) - spread) < 1e-10


@given(st.integers(1, 25), st.floats(0.0, 0.05))
def test_key_rate_durations_sum_to_effective_duration(years, spread):
    curve = bootstrap(REF, instruments([0.05, 0.06, 0.065, 0.07]))
    legs = build_legs(bond(maturity_date=date(2027 + years, 1, 15)), REF)
    krd = spreads.key_rate_durations(curve, legs, spread)
    assert abs(sum(krd.values()) - spreads.effective_duration(curve, legs, spread)) < 1e-6


def test_curve_rejects_unusable_inputs():
    inst = instruments([0.05, 0.06])
    with pytest.raises(MarketDataError):
        bootstrap(REF, [])
    with pytest.raises(MarketDataError):
        bootstrap(REF, [inst[0], (inst[0][0], 99.0)])
    with pytest.raises(MarketDataError):
        bootstrap(REF, [(inst[0][0], float("nan"))])


def test_analytic_elasticity_and_second_order_estimate():
    ts = bond()
    v = engine.from_yield(ts, REF, 0.08)
    assert price_yield_elasticity(v) == pytest.approx(-v.modified * 0.08)
    actual = engine.from_yield(ts, REF, 0.081).dirty / v.dirty - 1
    assert price_change_estimate(v, 0.001) == pytest.approx(actual, abs=1e-7)


def synthetic_rfqs(truth, n, seed, isins=("A",), noise=0.3):
    rng = random.Random(seed)
    rows = []
    for k, name in enumerate(isins):
        for _ in range(n):
            side = rng.choice(("buy", "sell"))
            x = rng.gauss(0, 0.003)
            q = math.exp(3 + 0.2 * k + truth * x + rng.gauss(0, noise))
            rows.append(Rfq(name, "BANK", side, 100 * math.exp(x if side == "buy" else -x), 100.0, q))
    return rows


def test_demand_elasticity_recovers_the_truth_within_its_interval():
    hits = 0
    for seed in range(100):
        low, high = estimate(synthetic_rfqs(-200.0, 200, seed)).ci95
        hits += low <= -200.0 <= high
    assert 88 <= hits <= 100  # nominal coverage is 95%


def test_sparse_bonds_borrow_the_sector_estimate_and_order_does_not_matter():
    rows = synthetic_rfqs(-150.0, 60, 1, isins=("A", "B", "C")) + synthetic_rfqs(-150.0, 4, 2, isins=("D",))
    out = estimate_universe(rows)
    assert out["D"].source == "sector" and out["A"].source == "shrunk"
    shuffled = rows[:]
    random.Random(0).shuffle(shuffled)
    assert estimate_universe(shuffled) == out


def test_no_price_variation_is_not_identified():
    with pytest.raises(MarketDataError):
        estimate([Rfq("A", "BANK", "buy", 100.0, 100.0, q) for q in range(1, 30)])


@given(st.floats(1, 1e6), st.floats(1, 1e6), st.floats(-500, -0.5))
def test_larger_orders_never_get_a_better_price(a, b, elasticity):
    small, large = sorted((a, b))
    buy = [execution_price(100, q, 50, elasticity, "buy") for q in (small, large)]
    sell = [execution_price(100, q, 50, elasticity, "sell") for q in (small, large)]
    assert 100 <= buy[0] <= buy[1] <= 110.0000001
    assert 100 >= sell[0] >= sell[1] >= 90


@pytest.mark.parametrize("elasticity", [0.0, 5.0, float("nan")])
def test_non_demand_curve_is_refused(elasticity):
    with pytest.raises(MarketDataError):
        execution_price(100, 100, 10, elasticity, "buy")
