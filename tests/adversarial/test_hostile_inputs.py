"""Hostile inputs must fail loudly and locally, never return a plausible number."""
import json
import math
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest
from hypothesis import given, strategies as st
from pydantic import ValidationError

from bondengine.batch.portfolio import Portfolio
from bondengine.errors import BondEngineError, NoSolutionError
from bondengine.marketdata.cleaning import clean_quotes, mad_outliers
from bondengine.marketdata.loader import Quote, load_quotes, load_term_sheets
from bondengine.pricing import engine
from helpers import bond, isin

AS_OF = date(2026, 12, 4)


@pytest.mark.parametrize("override", [
    {"isin": "NOTANISIN"}, {"maturity_date": date(2019, 1, 1)}, {"frequency": 3},
    {"coupon_rate": "NaN"}, {"coupon_rate": "-0.01"}, {"coupon_rate": "7.18"},
    {"day_count": "ACT/FOO"}, {"surprise_field": 1}, {"maturity_date": date(9999, 1, 1)},
    {"amortization": [{"on": "2025-01-15", "percent": "60"}, {"on": "2026-01-15", "percent": "60"}]},
    {"calls": [{"on": "2040-01-15", "price": "100"}]},
])
def test_invalid_term_sheets_are_rejected(override):
    with pytest.raises(ValidationError):
        bond(**override)


@pytest.mark.parametrize("price", [float("nan"), float("inf"), -500.0, -1.0, 0.0])
def test_impossible_prices_raise(price):
    with pytest.raises(NoSolutionError):
        engine.from_clean_price(bond(), AS_OF, price)


@pytest.mark.parametrize("y", [float("nan"), float("inf"), -2.0, -50.0])
def test_yields_outside_the_domain_raise(y):
    with pytest.raises(NoSolutionError):
        engine.from_yield(bond(), AS_OF, y)


@pytest.mark.parametrize("y", [-0.5, 0.0, 5.0])
def test_extreme_but_valid_yields(y):
    v = engine.from_yield(bond(), AS_OF, y)
    assert math.isfinite(v.dirty) and v.dirty > 0
    assert engine.from_clean_price(bond(), AS_OF, v.clean).yield_ == pytest.approx(y, abs=1e-8)


def test_hundred_year_monthly_bond_does_not_overflow():
    ts = bond(maturity_date=date(2120, 1, 15), frequency=12)
    v = engine.from_clean_price(ts, AS_OF, 1500.0)
    assert math.isfinite(v.yield_) and math.isfinite(v.convexity)


@given(st.floats(allow_nan=True, allow_infinity=True))
def test_any_float_price_either_solves_or_raises_a_typed_error(price):
    try:
        v = engine.from_clean_price(bond(), AS_OF, price)
    except BondEngineError:
        return
    assert math.isfinite(v.yield_) and v.clean == pytest.approx(price, rel=1e-8, abs=1e-8)


def test_one_poisoned_row_does_not_contaminate_a_batch():
    sheets = [bond(isin=isin(i)) for i in range(5)]
    sheets.append(bond(isin=isin(99), maturity_date=date(2022, 1, 15)))  # matured
    book = Portfolio.compile(sheets, AS_OF)
    clean = np.array([100.0, np.nan, -1000.0, 101.0, np.inf, 100.0])
    ys = book.yield_from_clean(clean)
    assert list(np.isnan(ys)) == [False, True, True, False, True, True]
    assert list(book.errors) == [5]


def test_empty_batch():
    book = Portfolio.compile([], AS_OF)
    assert book.yield_from_clean(np.array([])).size == 0


def test_quote_cleaning_reasons_and_order_independence():
    now = datetime(2026, 12, 4, 17, tzinfo=timezone.utc)
    quotes = [
        Quote("A", now - timedelta(minutes=5), 99.0, 99.2, 1),
        Quote("A", now - timedelta(minutes=1), 99.1, 99.3, 1),
        Quote("B", now - timedelta(days=2), 99.0, 99.2, 1),
        Quote("C", now, 101.0, 99.0, 1),
        Quote("D", now + timedelta(seconds=1), 99.0, 99.2, 1),
        Quote("E", now, 50.0, 90.0, 1),
    ]
    good, bad = clean_quotes(quotes, now)
    assert list(good) == ["A"] and good["A"].bid == 99.1
    assert {r.reason for r in bad} == {"stale", "crossed market", "timestamp is after the snapshot time",
                                       "bid/ask too wide"}
    assert clean_quotes(quotes[::-1], now) == (good, bad)


def test_fat_finger_spread_is_flagged_but_noise_is_not():
    values = {f"k{i}": 0.01 + i * 1e-4 for i in range(8)} | {"fat": 0.15}
    assert mad_outliers(values, dict.fromkeys(values, "AAA")) == {"fat"}


def test_malformed_files_reject_rows_not_runs(tmp_path):
    quotes = tmp_path / "q.csv"
    quotes.write_text("isin,timestamp,bid,ask,size\nA,2026-12-04T10:00:00,99,100,1\n"
                      "B,2026-12-04T10:00:00+05:30,inf,100,1\nC,2026-12-04T10:00:00+05:30\n"
                      "D,2026-12-04T10:00:00+05:30,99,100,1\n")
    good, bad = load_quotes(quotes)
    assert [q.isin for q in good] == ["D"] and len(bad) == 3
    sheets = tmp_path / "s.json"
    valid = bond().model_dump(mode="json")
    sheets.write_text(json.dumps([valid, valid, {"isin": "x"}, 7]))
    good, bad = load_term_sheets(sheets)
    assert len(good) == 1 and len(bad) == 3
