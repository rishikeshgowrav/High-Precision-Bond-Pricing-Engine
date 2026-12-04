"""CSV / JSON ingestion. A malformed row is rejected with a reason; it never
aborts the file or reaches the pricer."""
import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from ..errors import MarketDataError
from ..instruments.termsheet import TermSheet


@dataclass(frozen=True)
class Rejection:
    source: str
    key: str
    reason: str


@dataclass(frozen=True)
class Quote:
    isin: str
    timestamp: datetime
    bid: float
    ask: float
    size: float

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)


@dataclass(frozen=True)
class Rfq:
    """One observed client request that traded: price offered vs. fair mid, size taken."""

    isin: str
    sector: str
    side: str  # client "buy" or "sell"
    price: float
    mid: float
    quantity: float


def load_term_sheets(path: Path) -> tuple[list[TermSheet], list[Rejection]]:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MarketDataError(f"cannot read {path}: {exc}") from exc
    if not isinstance(raw, list):
        raise MarketDataError(f"{path}: expected a JSON list of term sheets")
    sheets, rejected, seen = [], [], set()
    for i, item in enumerate(raw):
        key = str(item.get("isin", f"row {i}")) if isinstance(item, dict) else f"row {i}"
        try:
            ts = TermSheet.model_validate(item)
        except ValidationError as exc:
            rejected.append(Rejection("term_sheets", key, exc.errors()[0]["msg"]))
            continue
        if ts.isin in seen:
            rejected.append(Rejection("term_sheets", key, "duplicate ISIN"))
            continue
        seen.add(ts.isin)
        sheets.append(ts)
    return sheets, rejected


def _number(row: dict, name: str) -> float:
    value = float(row[name])
    if not math.isfinite(value):
        raise ValueError(f"{name} is not finite")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _rows(path: Path, source: str, parse):
    out, rejected = [], []
    with Path(path).open(newline="", encoding="utf-8") as fh:
        for line, row in enumerate(csv.DictReader(fh), start=2):
            try:
                out.append(parse(row))
            except (KeyError, TypeError, ValueError) as exc:
                rejected.append(Rejection(source, f"line {line} {row.get('isin', '')}".strip(), str(exc)))
    return out, rejected


def load_quotes(path: Path) -> tuple[list[Quote], list[Rejection]]:
    def parse(row):
        stamp = datetime.fromisoformat(row["timestamp"])
        if stamp.tzinfo is None:
            raise ValueError("timestamp has no timezone")
        return Quote(row["isin"], stamp, _number(row, "bid"), _number(row, "ask"), _number(row, "size"))

    return _rows(path, "quotes", parse)


def load_rfqs(path: Path) -> tuple[list[Rfq], list[Rejection]]:
    def parse(row):
        if row["side"] not in ("buy", "sell"):
            raise ValueError("side must be buy or sell")
        return Rfq(row["isin"], row["sector"], row["side"], _number(row, "price"),
                   _number(row, "mid"), _number(row, "quantity"))

    return _rows(path, "rfqs", parse)
