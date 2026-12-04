"""Quote hygiene: staleness, crossed markets, latest-wins, robust outlier removal."""
from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta

import numpy as np

from .loader import Quote, Rejection


def clean_quotes(
    quotes: Iterable[Quote],
    as_of: datetime,
    max_age: timedelta = timedelta(hours=8),
    max_width: float = 0.05,
) -> tuple[dict[str, Quote], list[Rejection]]:
    """Latest usable quote per ISIN. The result does not depend on input order."""
    best: dict[str, Quote] = {}
    rejected: list[Rejection] = []
    for q in sorted(quotes, key=lambda q: (q.isin, q.timestamp, q.bid, q.ask, q.size)):
        if q.timestamp > as_of:
            reason = "timestamp is after the snapshot time"
        elif as_of - q.timestamp > max_age:
            reason = "stale"
        elif q.bid > q.ask:
            reason = "crossed market"
        elif (q.ask - q.bid) / q.mid > max_width:
            reason = "bid/ask too wide"
        else:
            best[q.isin] = q
            continue
        rejected.append(Rejection("quotes", q.isin, reason))
    return best, rejected


def mad_outliers(
    values: Mapping[str, float],
    buckets: Mapping[str, str],
    threshold: float = 5.0,
    floor: float = 0.0010,
    min_group: int = 5,
) -> set[str]:
    """Keys further than ``threshold`` robust sigmas from their bucket median.

    ``floor`` (10bp for spreads) stops a very tight bucket from rejecting noise.
    """
    groups: dict[str, list[str]] = {}
    for key in sorted(values):
        groups.setdefault(buckets[key], []).append(key)
    flagged: set[str] = set()
    for members in groups.values():
        if len(members) < min_group:
            continue
        x = np.array([values[k] for k in members])
        median = np.median(x)
        sigma = max(1.4826 * np.median(np.abs(x - median)), floor)
        flagged.update(k for k, v in zip(members, x) if abs(v - median) > threshold * sigma)
    return flagged
