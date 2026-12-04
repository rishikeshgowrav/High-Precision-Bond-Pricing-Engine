"""REST API and single-page UI. Typed engine errors become HTTP 422."""
import json
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .. import __version__, pipeline
from ..batch.portfolio import Portfolio
from ..cashflows import build_legs, settlement_date
from ..conventions.calendar import data_dir
from ..elasticity.analytic import price_yield_elasticity
from ..elasticity.impact import execution_price
from ..errors import BondEngineError
from ..instruments.termsheet import TermSheet
from ..pricing import engine, spreads

STATIC = Path(__file__).parent / "static"
MAX_BATCH = 5_000

app = FastAPI(title="Bond pricing engine", version=__version__)


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ValuationRequest(_Request):
    term_sheet: TermSheet
    trade_date: date | None = None
    settlement: date | None = None
    yield_: float | None = Field(default=None, alias="yield")
    clean_price: float | None = None

    @model_validator(mode="after")
    def _one_quote(self):
        if (self.yield_ is None) == (self.clean_price is None):
            raise ValueError("give exactly one of 'yield' or 'clean_price'")
        return self


class BatchItem(_Request):
    term_sheet: TermSheet
    clean_price: float


class BatchRequest(_Request):
    settlement: date
    items: list[BatchItem] = Field(max_length=MAX_BATCH)


class ImpactRequest(_Request):
    mid: float = Field(gt=0)
    quantity: float = Field(gt=0)
    typical_quantity: float = Field(gt=0)
    elasticity: float = Field(lt=0)
    client_side: str


@app.exception_handler(BondEngineError)
async def _engine_error(_: Request, exc: BondEngineError):
    return JSONResponse(status_code=422, content={"error": type(exc).__name__, "detail": str(exc)})


@lru_cache(maxsize=1)
def _sample():
    """Market snapshot and priced sample book, built on first use."""
    result = pipeline.run(data_dir())
    sheets = {s["isin"]: s for s in json.loads((data_dir() / "sample_bonds.json").read_text())}
    return result, sheets


def _settlement(req: ValuationRequest) -> date:
    if req.settlement:
        return req.settlement
    trade = req.trade_date or _sample()[0].market.as_of.date()
    return settlement_date(req.term_sheet, trade)


def _value(req: ValuationRequest) -> tuple[date, engine.Valuation]:
    settle = _settlement(req)
    if req.yield_ is not None:
        return settle, engine.from_yield(req.term_sheet, settle, req.yield_)
    return settle, engine.from_clean_price(req.term_sheet, settle, req.clean_price)


def _flows(ts: TermSheet, settle: date) -> list[dict]:
    return [{"payment_date": f.payment_date.isoformat(), "accrual_start": f.period_start.isoformat(),
             "accrual_end": f.period_end.isoformat(), "rate": float(f.rate), "coupon": float(f.coupon),
             "principal": float(f.principal), "total": float(f.total)}
            for f in build_legs(ts, settle).flows]


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/samples")
def samples():
    result, sheets = _sample()
    return {"as_of": result.market.as_of.isoformat(),
            "bonds": [{"term_sheet": sheets[r["isin"]], "clean_price": float(r["clean"]),
                       "price_source": r["price_source"], "settlement": r["settlement"]} for r in result.rows]}


@app.post("/schedule")
def schedule(req: ValuationRequest):
    return {"cash_flows": _flows(req.term_sheet, _settlement(req))}


@app.post("/price")
def price(req: ValuationRequest):
    """Full valuation from either a yield or a clean price."""
    ts = req.term_sheet
    settle, v = _value(req)
    exercises = engine.exercises(ts, settle, v.clean) if ts.calls else []
    worst = min(exercises, key=lambda e: e.yield_) if exercises else None
    grid = np.linspace(max(v.yield_ - 0.04, -0.005), v.yield_ + 0.04, 81)
    book = Portfolio.compile([ts] * len(grid), settle)
    curve_prices = book.dirty_from_yield(grid) - book.accrued
    response = {
        "settlement": settle.isoformat(), "yield": v.yield_, "clean": v.clean, "accrued": v.accrued,
        "dirty": v.dirty, "macaulay_duration": v.macaulay, "modified_duration": v.modified,
        "convexity": v.convexity, "dv01": v.dv01, "yield_elasticity": price_yield_elasticity(v),
        "yield_to_worst": worst.yield_ if worst else v.yield_,
        "exercises": [{"date": e.call.on.isoformat() if e.call else ts.maturity_date.isoformat(),
                       "type": "call" if e.call else "maturity", "yield": e.yield_} for e in exercises],
        "cash_flows": _flows(ts, settle),
        "price_yield": [[float(y), float(p)] for y, p in zip(grid, curve_prices) if np.isfinite(p)],
        "z_spread": None, "key_rate_durations": None,
    }
    market = _sample()[0].market
    if settle >= market.curve.reference:
        legs = build_legs(ts, settle)
        z = spreads.z_spread(market.curve, legs, v.dirty)
        response["z_spread"] = z
        response["key_rate_durations"] = [
            {"tenor": t, "duration": d} for t, d in spreads.key_rate_durations(market.curve, legs, z).items()]
    return response


@app.post("/yield")
def yield_(req: ValuationRequest):
    settle, v = _value(req)
    return {"settlement": settle.isoformat(), "yield": v.yield_, "clean": v.clean, "dirty": v.dirty}


@app.post("/risk")
def risk(req: ValuationRequest):
    settle, v = _value(req)
    return {"settlement": settle.isoformat(), "macaulay_duration": v.macaulay,
            "modified_duration": v.modified, "convexity": v.convexity, "dv01": v.dv01}


@app.post("/batch")
def batch(req: BatchRequest):
    book = Portfolio.compile([i.term_sheet for i in req.items], req.settlement)
    clean = np.array([i.clean_price for i in req.items], dtype=np.float64)
    yields = book.yield_from_clean(clean)
    r = book.risk(yields)

    def num(x):
        return float(x) if np.isfinite(x) else None

    return {"results": [
        {"isin": item.term_sheet.isin, "yield": num(yields[k]), "dirty": num(r["dirty"][k]),
         "modified_duration": num(r["modified"][k]), "dv01": num(r["dv01"][k]),
         "error": book.errors.get(k) or (None if np.isfinite(yields[k]) else "no yield reproduces the price")}
        for k, item in enumerate(req.items)]}


@app.get("/elasticity/{isin}")
def elasticity(isin: str):
    e = _sample()[0].elasticities.get(isin)
    if e is None:
        return JSONResponse(status_code=404, content={"error": "NotFound", "detail": "no demand data"})
    return {"isin": isin, "elasticity": e.value, "ci95": e.ci95, "observations": e.n_obs, "source": e.source}


@app.post("/elasticity/quote")
def quote(req: ImpactRequest):
    return {"price": execution_price(req.mid, req.quantity, req.typical_quantity, req.elasticity, req.client_side)}
