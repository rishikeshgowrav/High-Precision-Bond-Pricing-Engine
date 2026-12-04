"""High-throughput batch pricing: compile once, reprice many times.

Convention logic (schedules, day counts) is the expensive, rarely-changing part.
``Portfolio.compile`` runs it once per (term sheet, settlement), optionally
across processes. Market ticks then only touch the numpy kernel.
"""
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date

import numpy as np

from ..cashflows import build_legs
from ..errors import BondEngineError
from ..instruments.termsheet import TermSheet
from ..pricing import kernel
from ..pricing.matrix import bucket_width

CHUNK = 20_000


def _compact(args: tuple[Sequence[TermSheet], date]):
    """Worker: exact legs reduced to floats (cheap to pickle)."""
    sheets, settlement = args
    out = []
    for ts in sheets:
        try:
            leg = build_legs(ts, settlement)
        except BondEngineError as exc:
            out.append((None, str(exc)))
            continue
        out.append(((tuple(map(float, leg.amounts)), tuple(map(float, leg.periods)),
                     leg.frequency, leg.simple, float(leg.accrued)), None))
    return out


@dataclass(frozen=True)
class _Group:
    index: np.ndarray  # positions in the input order
    matrix: kernel.Matrix


class Portfolio:
    def __init__(self, size: int, groups: list[_Group], accrued: np.ndarray, errors: dict[int, str]):
        self.size = size
        self.groups = groups
        self.accrued = accrued
        self.errors = errors  # input position -> reason

    @classmethod
    def compile(cls, sheets: Sequence[TermSheet], settlement: date | Sequence[date], workers: int = 1) -> "Portfolio":
        n = len(sheets)
        dates = [settlement] * n if isinstance(settlement, date) else list(settlement)
        if len(dates) != n:
            raise ValueError("one settlement date per term sheet is required")
        by_date: dict[date, list[int]] = {}
        for i, d in enumerate(dates):
            by_date.setdefault(d, []).append(i)
        jobs, positions = [], []
        shard = max(1, n // (max(workers, 1) * 4))
        for d, members in by_date.items():
            for k in range(0, len(members), shard):
                part = members[k:k + shard]
                jobs.append(([sheets[i] for i in part], d))
                positions.append(part)
        if workers > 1 and n > 500:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_compact, jobs))
        else:
            results = [_compact(job) for job in jobs]
        rows: list = [None] * n
        errors: dict[int, str] = {}
        for part, result in zip(positions, results):
            for i, (row, error) in zip(part, result):
                rows[i] = row
                if error:
                    errors[i] = error
        return cls._assemble(rows, errors)

    @classmethod
    def _assemble(cls, rows: list, errors: dict[int, str]) -> "Portfolio":
        widths: dict[int, list[int]] = {}
        accrued = np.full(len(rows), np.nan)
        for i, row in enumerate(rows):
            if row is not None:
                widths.setdefault(bucket_width(len(row[0])), []).append(i)
                accrued[i] = row[4]
        groups = []
        for width in sorted(widths):
            members = widths[width]
            amounts = np.zeros((len(members), width))
            periods = np.zeros((len(members), width))
            for j, i in enumerate(members):
                a, p = rows[i][0], rows[i][1]
                amounts[j, :len(a)] = a
                periods[j, :len(p)] = p
            freq = np.array([rows[i][2] for i in members], dtype=np.float64)
            simple = np.array([rows[i][3] for i in members], dtype=bool)
            groups.append(_Group(np.array(members), kernel.Matrix(amounts, periods, freq, simple)))
        return cls(len(rows), groups, accrued, errors)

    def tile(self, times: int) -> "Portfolio":
        """Replicates the book (used to benchmark very large batches)."""
        groups = [
            _Group(
                np.concatenate([g.index + k * self.size for k in range(times)]),
                kernel.Matrix(np.tile(g.matrix.amounts, (times, 1)), np.tile(g.matrix.periods, (times, 1)),
                              np.tile(g.matrix.freq, times), np.tile(g.matrix.simple, times)),
            )
            for g in self.groups
        ]
        errors = {i + k * self.size: e for k in range(times) for i, e in self.errors.items()}
        return Portfolio(self.size * times, groups, np.tile(self.accrued, times), errors)

    def _map(self, values: np.ndarray, fn, n_out: int, threads: int) -> list[np.ndarray]:
        """Applies ``fn(matrix, values)`` chunk by chunk; numpy releases the GIL."""
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (self.size,):
            raise ValueError(f"expected {self.size} values")
        outputs = [np.full(self.size, np.nan) for _ in range(n_out)]

        def run(job):
            group, start = job
            part = slice(start, start + CHUNK)
            idx = group.index[part]
            for out, result in zip(outputs, fn(group.matrix.take(part), values[idx])):
                out[idx] = result

        jobs = [(g, s) for g in self.groups for s in range(0, len(g.index), CHUNK)]
        if threads > 1:
            with ThreadPoolExecutor(max_workers=threads) as pool:
                list(pool.map(run, jobs))
        else:
            for job in jobs:
                run(job)
        return outputs

    def dirty_from_yield(self, yields: np.ndarray, threads: int = 1) -> np.ndarray:
        return self._map(yields, lambda m, y: (kernel.dirty_price(m, y),), 1, threads)[0]

    def yield_from_clean(self, clean: np.ndarray, threads: int = 1) -> np.ndarray:
        """NaN marks rows with no solution; the rest of the batch is unaffected."""
        clean = np.asarray(clean, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            dirty = np.where(clean > 0, clean + self.accrued, np.nan)
        return self._map(dirty, lambda m, d: (kernel.solve_yield(m, d)[0],), 1, threads)[0]

    def risk(self, yields: np.ndarray, threads: int = 1) -> dict[str, np.ndarray]:
        keys = ("dirty", "macaulay", "modified", "convexity", "dv01")

        def run(m, y):
            r = kernel.risk(m, y)
            return tuple(r[k] for k in keys)

        return dict(zip(keys, self._map(yields, run, len(keys), threads)))
