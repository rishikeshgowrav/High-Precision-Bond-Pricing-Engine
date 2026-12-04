"""End-to-end valuation run: ingest -> clean -> bootstrap -> price -> report."""
import csv
import hashlib
import io
import json
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np

from .batch.portfolio import Portfolio
from .cashflows import Legs, build_legs, settlement_date
from .elasticity.demand import Elasticity, estimate_universe
from .elasticity.impact import execution_price
from .errors import BondEngineError, MarketDataError
from .instruments.termsheet import TermSheet
from .marketdata.cleaning import clean_quotes, mad_outliers
from .marketdata.curve import ZeroCurve, bootstrap, year_time
from .marketdata.loader import Rejection, load_quotes, load_rfqs, load_term_sheets
from .marketdata.snapshot import Snapshot
from .pricing import engine, reference
from .pricing.spreads import g_spread, model_dirty, z_spread
from .rounding import fmt

COLUMNS = (
    "isin", "sector", "rating", "settlement", "price_source", "clean", "accrued", "dirty", "ytm",
    "ytw", "worst_call", "macaulay", "modified", "convexity", "dv01", "z_spread", "g_spread",
    "yield_elasticity", "demand_elasticity", "demand_ci_low", "demand_ci_high", "demand_source",
    "client_buy_10x", "client_sell_10x", "snapshot",
)


@dataclass
class Market:
    as_of: datetime
    curve: ZeroCurve
    government: list[tuple[float, float]]  # (years, yield)


@dataclass
class RunResult:
    rows: list[dict]
    rejections: list[Rejection]
    snapshot: Snapshot
    market: Market
    elasticities: dict[str, Elasticity]
    output_sha256: str
    parity_price: float


def load_market(data: Path) -> Market:
    as_of = datetime.fromisoformat(json.loads((data / "sample_meta.json").read_text())["as_of"])
    raw = json.loads((data / "curve_instruments.json").read_text())
    instruments = [(TermSheet.model_validate(r["term_sheet"]), float(r["clean_price"])) for r in raw]
    settlements = {settlement_date(ts, as_of.date()) for ts, _ in instruments}
    if len(settlements) != 1:
        raise MarketDataError("curve instruments must share one settlement date")
    reference_date = settlements.pop()
    curve = bootstrap(reference_date, instruments)
    government = []
    for ts, clean in instruments:
        v = engine.from_clean_price(ts, reference_date, clean)
        government.append((year_time(reference_date, ts.maturity_date), v.yield_))
    return Market(as_of, curve, government)


def run(data: Path, out: Path | None = None) -> RunResult:
    data = Path(data)
    market = load_market(data)
    sheets, rejections = load_term_sheets(data / "sample_bonds.json")
    quotes, bad = load_quotes(data / "sample_quotes.csv")
    rejections += bad
    rfqs, bad = load_rfqs(data / "sample_rfqs.csv")
    rejections += bad
    mids, bad = clean_quotes(quotes, market.as_of)
    rejections += bad

    sheets = sorted(sheets, key=lambda t: t.isin)
    legs: dict[str, Legs] = {}
    settle: dict[str, date] = {}
    live = []
    for ts in sheets:
        try:
            d = settlement_date(ts, market.as_of.date())
            legs[ts.isin], settle[ts.isin] = build_legs(ts, d), d
            live.append(ts)
        except BondEngineError as exc:
            rejections.append(Rejection("term_sheets", ts.isin, str(exc)))

    # Spreads of quoted bonds drive both outlier removal and model prices.
    spreads: dict[str, float] = {}
    for ts in live:
        quote = mids.get(ts.isin)
        if quote:
            try:
                spreads[ts.isin] = z_spread(market.curve, legs[ts.isin], quote.mid + float(legs[ts.isin].accrued))
            except BondEngineError as exc:
                rejections.append(Rejection("quotes", ts.isin, str(exc)))
    ratings = {ts.isin: ts.rating for ts in live}
    for isin in sorted(mad_outliers(spreads, ratings)):
        rejections.append(Rejection("quotes", isin, f"spread outlier ({spreads.pop(isin) * 1e4:.0f}bp)"))
    if not spreads:
        raise MarketDataError("no usable quotes")

    clean: dict[str, float] = {}
    source: dict[str, str] = {}
    for ts in live:
        leg = legs[ts.isin]
        if ts.isin in spreads:
            clean[ts.isin], source[ts.isin] = mids[ts.isin].mid, "market"
        else:
            peers = [z for k, z in spreads.items() if ratings[k] == ts.rating] or list(spreads.values())
            dirty = model_dirty(market.curve, leg, float(np.median(peers)))
            clean[ts.isin], source[ts.isin] = dirty - float(leg.accrued), "model"
    snapshot = Snapshot.build(market.as_of, market.curve, clean)

    book = Portfolio.compile(live, [settle[t.isin] for t in live])
    quoted = np.array([clean[t.isin] for t in live])
    yields = book.yield_from_clean(quoted)
    risk = book.risk(yields)
    elasticities = estimate_universe(rfqs)
    typical: dict[str, float] = {}
    for isin in elasticities:
        typical[isin] = float(np.median([r.quantity for r in rfqs if r.isin == isin]))

    rows = []
    parity = 0.0
    for i, ts in enumerate(live):
        leg, y, price = legs[ts.isin], float(yields[i]), clean[ts.isin]
        if not np.isfinite(y):
            rejections.append(Rejection("pricing", ts.isin, "no yield reproduces the price"))
            continue
        exact = float(reference.dirty_price(leg, Decimal(repr(y))))
        parity = max(parity, abs(exact - float(risk["dirty"][i])))
        worst = engine.yield_to_worst(ts, settle[ts.isin], price)
        years = year_time(settle[ts.isin], ts.maturity_date)
        z = spreads.get(ts.isin)
        if z is None:
            z = z_spread(market.curve, leg, price + float(leg.accrued))
        row = {
            "isin": ts.isin, "sector": ts.sector, "rating": ts.rating,
            "settlement": settle[ts.isin].isoformat(), "price_source": source[ts.isin],
            "clean": fmt(price, "price"), "accrued": fmt(float(leg.accrued), "accrued"),
            "dirty": fmt(price + float(leg.accrued), "price"), "ytm": fmt(y, "yield"),
            "ytw": fmt(worst.yield_, "yield"),
            "worst_call": worst.call.on.isoformat() if worst.call else "",
            "macaulay": fmt(risk["macaulay"][i], "duration"), "modified": fmt(risk["modified"][i], "duration"),
            "convexity": fmt(risk["convexity"][i], "convexity"), "dv01": fmt(risk["dv01"][i], "dv01"),
            "z_spread": fmt(z, "spread"), "g_spread": fmt(g_spread(y, years, market.government), "spread"),
            "yield_elasticity": fmt(-risk["modified"][i] * y, "elasticity"),
            "snapshot": snapshot.digest[:16],
        }
        e = elasticities.get(ts.isin)
        if e:
            low, high = e.ci95
            row |= {"demand_elasticity": fmt(e.value, "elasticity"), "demand_ci_low": fmt(low, "elasticity"),
                    "demand_ci_high": fmt(high, "elasticity"), "demand_source": e.source}
            if e.value < 0:
                for side in ("buy", "sell"):
                    quote = execution_price(price, 10 * typical[ts.isin], typical[ts.isin], e.value, side)
                    row[f"client_{side}_10x"] = fmt(quote, "price")
        rows.append(row)

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n", restval="")
    writer.writeheader()
    writer.writerows(rows)
    payload = buffer.getvalue()
    digest = hashlib.sha256(payload.encode()).hexdigest()
    rejections.sort(key=lambda r: (r.source, r.key, r.reason))
    result = RunResult(rows, rejections, snapshot, market, elasticities, digest, parity)
    if out is not None:
        write_outputs(result, payload, Path(out))
    return result


def write_outputs(result: RunResult, payload: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "prices.csv").write_text(payload, encoding="utf-8", newline="\n")
    with (out / "rejections.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(("source", "key", "reason"))
        writer.writerows((r.source, r.key, r.reason) for r in result.rejections)
    (out / "report.md").write_text(report(result), encoding="utf-8", newline="\n")


def report(r: RunResult) -> str:
    market = sum(row["price_source"] == "market" for row in r.rows)
    lines = [
        "# Valuation run",
        f"- As of: {r.market.as_of.isoformat()}",
        f"- Bonds priced: {len(r.rows)} ({market} from quotes, {len(r.rows) - market} from the curve)",
        f"- Rows rejected: {len(r.rejections)}",
        f"- Max |vector - Decimal reference| dirty price: {r.parity_price:.2e}",
        f"- Market snapshot: {r.snapshot.digest}",
        f"- prices.csv SHA-256: {r.output_sha256}",
        "", "## Government zero curve", "| Years | Zero (cont.) | Discount factor |", "|---|---|---|",
    ]
    lines += [f"| {t:.2f} | {float(r.market.curve.zero_rate(t)) * 100:.4f}% | {float(r.market.curve.df(t)):.6f} |"
              for t in r.market.curve.times]
    lines += ["", "## Rejections", "| Source | Key | Reason |", "|---|---|---|"]
    lines += [f"| {x.source} | {x.key} | {x.reason} |" for x in r.rejections]
    return "\n".join(lines) + "\n"
