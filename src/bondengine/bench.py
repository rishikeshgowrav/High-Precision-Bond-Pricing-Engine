"""Reproducible throughput and latency benchmarks on a seeded synthetic book."""
import os
import platform
import time
from datetime import date
from decimal import Decimal

import numpy as np

from .batch.portfolio import Portfolio
from .cashflows import build_legs
from .pricing import engine, kernel, reference
from .pricing.matrix import to_matrix
from .synth import universe

AS_OF = date(2026, 12, 4)


def _timed(fn):
    start = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - start


def run(unique: int = 4000, tiles: int = 50, workers: int | None = None, seed: int = 99) -> dict:
    cores = os.cpu_count() or 1
    workers = workers or min(cores, 8)
    sheets = universe(unique, seed=seed, as_of=AS_OF)
    book, compile_s = _timed(lambda: Portfolio.compile(sheets, AS_OF, workers=workers))
    flows = sum(int((g.matrix.amounts > 0).sum()) for g in book.groups)
    big = book.tile(tiles)
    yields = np.random.default_rng(seed).uniform(0.03, 0.14, big.size)
    dirty, price_s = _timed(lambda: big.dirty_from_yield(yields, threads=workers))
    clean = dirty - big.accrued
    solved, solve_s = _timed(lambda: big.yield_from_clean(clean, threads=workers))
    _, risk_s = _timed(lambda: big.risk(yields, threads=workers))
    error = float(np.nanmax(np.abs(solved - yields)))

    sample = sheets[:300]
    latency = []
    for ts in sample:
        engine.from_clean_price(ts, AS_OF, 100.0)  # warm the schedule cache
    for _ in range(4):
        for ts in sample:
            _, seconds = _timed(lambda: engine.from_clean_price(ts, AS_OF, 100.0))
            latency.append(seconds * 1e3)

    legs = [build_legs(ts, AS_OF) for ts in sample]
    _, ref_s = _timed(lambda: [reference.dirty_price(leg, Decimal("0.08")) for leg in legs])
    matrix = to_matrix(legs)
    _, vec_s = _timed(lambda: kernel.dirty_price(matrix, np.full(len(legs), 0.08)))

    return {
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "machine": platform.machine(), "system": platform.system(), "cpus": cores,
                        "workers": workers, "seed": seed},
        "book": {"unique_bonds": unique, "repriced_bonds": big.size,
                 "mean_cash_flows": round(flows / unique, 1)},
        "compile_bonds_per_s": round(unique / compile_s),
        "price_bonds_per_s": round(big.size / price_s),
        "yield_solve_bonds_per_s": round(big.size / solve_s),
        "risk_bonds_per_s": round(big.size / risk_s),
        "seconds": {"compile": round(compile_s, 3), "price": round(price_s, 3),
                    "yield_solve": round(solve_s, 3), "risk": round(risk_s, 3)},
        "max_yield_round_trip_error": error,
        "single_bond_ms": {"p50": round(float(np.percentile(latency, 50)), 3),
                           "p99": round(float(np.percentile(latency, 99)), 3)},
        "vector_vs_decimal_price_speedup": round(ref_s / vec_s),
    }
