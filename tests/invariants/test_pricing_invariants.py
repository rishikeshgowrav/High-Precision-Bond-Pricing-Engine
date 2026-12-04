"""Property-based invariants over randomly generated instruments."""
import random
from datetime import date, timedelta

from hypothesis import given, strategies as st

from bondengine.cashflows import build_legs, full_schedule
from bondengine.pricing import engine
from bondengine.synth import random_bond
from helpers import bond

AS_OF = date(2026, 12, 4)
bonds = st.integers(0, 10**9).map(lambda s: random_bond(random.Random(s), s % 10**6, AS_OF))
yields = st.floats(-0.01, 0.30)


@given(bonds, yields)
def test_dirty_equals_clean_plus_accrued(ts, y):
    v = engine.from_yield(ts, AS_OF, y)
    assert abs(v.dirty - (v.clean + v.accrued)) < 1e-12


@given(bonds, yields)
def test_price_yield_round_trip(ts, y):
    v = engine.from_yield(ts, AS_OF, y)
    back = engine.from_clean_price(ts, AS_OF, v.clean)
    assert abs(back.clean - v.clean) < 1e-9
    assert abs(back.yield_ - y) < 1e-8


@given(bonds, yields, st.floats(1e-4, 0.05))
def test_price_strictly_decreases_in_yield(ts, y, dy):
    assert engine.from_yield(ts, AS_OF, y + dy).dirty < engine.from_yield(ts, AS_OF, y).dirty


@given(bonds, st.floats(0.0, 0.25))
def test_convexity_and_duration_bounds(ts, y):
    v = engine.from_yield(ts, AS_OF, y)
    legs = build_legs(ts, AS_OF)
    last = float(legs.periods[-1] / legs.frequency)
    assert v.convexity >= 0 and v.modified > 0
    assert 0 < v.macaulay <= last + 1e-9


@given(bonds, st.floats(0.01, 0.2))
def test_analytic_dv01_matches_bump_and_reprice(ts, y):
    h = 1e-5
    up, down = engine.from_yield(ts, AS_OF, y + h), engine.from_yield(ts, AS_OF, y - h)
    v = engine.from_yield(ts, AS_OF, y)
    assert abs((down.dirty - up.dirty) / (2 * h) * 1e-4 - v.dv01) <= 1e-6 * v.dv01 + 1e-9
    second = (up.dirty - 2 * v.dirty + down.dirty) / h**2
    assert abs(second / v.dirty - v.convexity) <= 1e-3 * v.convexity + 1e-2


@given(bonds)
def test_accrued_is_bounded_by_the_period_coupon(ts):
    legs = build_legs(ts, AS_OF)
    current = legs.flows[0]
    if ts.kind.value == "tbill":
        assert legs.accrued == 0
        return
    coupon = next(f.coupon for f in full_schedule(ts) if f.period_start == current.period_start)
    if legs.accrued < 0:
        assert ts.ex_coupon_days > 0 and -legs.accrued <= coupon
    else:
        assert legs.accrued <= coupon


@given(st.sampled_from([1, 2, 4, 12]), st.integers(1, 40), st.integers(1, 2000),
       st.sampled_from(["30/360", "30E/360", "ACT/ACT-ICMA"]))
def test_par_bond_on_a_coupon_date_prices_at_100(freq, years, coupon_bp, day_count):
    ts = bond(frequency=freq, coupon_rate=f"{coupon_bp / 10000:.4f}", day_count=day_count,
              maturity_date=date(2020 + years, 1, 15))
    v = engine.from_yield(ts, date(2020, 1, 15), coupon_bp / 10000)
    assert abs(v.clean - 100) < 1e-9 and v.accrued == 0


@given(bonds, st.floats(0.0, 0.2))
def test_discounted_cashflows_sum_to_dirty_price(ts, y):
    legs = build_legs(ts, AS_OF)
    if legs.simple:
        pv = float(legs.amounts[0]) / (1 + y * float(legs.periods[0] / legs.frequency))
    else:
        pv = sum(float(a) * (1 + y / legs.frequency) ** -float(n) for a, n in zip(legs.amounts, legs.periods))
    assert abs(pv - engine.from_yield(ts, AS_OF, y).dirty) < 1e-9


@given(st.floats(0.0, 0.25))
def test_pull_to_par(y):
    ts = bond()
    v = engine.from_yield(ts, ts.maturity_date - timedelta(days=1), y)
    assert abs(v.dirty - 104) < 0.2


@given(st.sets(st.sampled_from([2027, 2028, 2029]), min_size=1), st.floats(80, 125))
def test_yield_to_worst_never_exceeds_yield_to_maturity(years, clean):
    ts = bond(calls=[{"on": f"{y}-01-15", "price": "101"} for y in sorted(years)])
    all_exercises = engine.exercises(ts, AS_OF, clean)
    assert engine.yield_to_worst(ts, AS_OF, clean).yield_ <= all_exercises[0].yield_


@given(st.floats(0.02, 0.2))
def test_price_to_worst_never_exceeds_price_to_maturity(y):
    ts = bond(calls=[{"on": "2028-01-15", "price": "101"}])
    assert engine.price_to_worst(ts, AS_OF, y) <= engine.from_yield(ts, AS_OF, y).clean
