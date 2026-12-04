"""Immutable market snapshot with a content hash stamped on every output row."""
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType

from .curve import ZeroCurve


@dataclass(frozen=True)
class Snapshot:
    as_of: datetime
    curve: ZeroCurve
    mids: Mapping[str, float]
    digest: str

    @classmethod
    def build(cls, as_of: datetime, curve: ZeroCurve, mids: Mapping[str, float]) -> "Snapshot":
        frozen = dict(sorted(mids.items()))
        payload = json.dumps(
            {"as_of": as_of.isoformat(), "reference": curve.reference.isoformat(),
             "times": curve.times, "log_dfs": curve.log_dfs, "mids": frozen},
            sort_keys=True, separators=(",", ":"),
        )
        return cls(as_of, curve, MappingProxyType(frozen), hashlib.sha256(payload.encode()).hexdigest())
