"""Turns exact ``Legs`` into padded float arrays."""
from collections.abc import Sequence

import numpy as np

from ..cashflows import Legs
from .kernel import Matrix


def to_matrix(legs: Sequence[Legs], width: int | None = None) -> Matrix:
    n = len(legs)
    width = width or max((len(leg.amounts) for leg in legs), default=1)
    amounts = np.zeros((n, width))
    periods = np.zeros((n, width))
    for i, leg in enumerate(legs):
        k = len(leg.amounts)
        amounts[i, :k] = [float(a) for a in leg.amounts]
        periods[i, :k] = [float(p) for p in leg.periods]
    freq = np.array([leg.frequency for leg in legs], dtype=np.float64)
    simple = np.array([leg.simple for leg in legs], dtype=bool)
    return Matrix(amounts, periods, freq, simple)


def bucket_width(n_flows: int) -> int:
    """Next power of two (minimum 4): bounds padding waste below 2x."""
    return max(4, 1 << (n_flows - 1).bit_length())
