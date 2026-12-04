import pytest
from fastapi.testclient import TestClient

from bondengine.api.server import app
from helpers import bond, isin

client = TestClient(app)
SHEET = bond(calls=[{"on": "2028-01-15", "price": "101"}]).model_dump(mode="json")


def test_health_and_ui():
    assert client.get("/health").json()["status"] == "ok"
    assert "Bond pricing engine" in client.get("/").text


def test_price_from_clean_and_back_from_yield():
    body = {"term_sheet": SHEET, "settlement": "2026-12-07", "clean_price": 103.5}
    out = client.post("/price", json=body).json()
    assert out["yield_to_worst"] <= out["yield"] and len(out["exercises"]) == 2
    assert sum(k["duration"] for k in out["key_rate_durations"]) == pytest.approx(
        out["modified_duration"], rel=0.1)
    back = client.post("/yield", json={"term_sheet": SHEET, "settlement": "2026-12-07", "yield": out["yield"]})
    assert back.json()["clean"] == pytest.approx(103.5, abs=1e-9)


def test_trade_date_applies_settlement_lag():
    out = client.post("/risk", json={"term_sheet": SHEET, "trade_date": "2026-12-04", "yield": 0.07}).json()
    assert out["settlement"] == "2026-12-07"
    assert client.post("/schedule", json={"term_sheet": SHEET, "yield": 0.07}).json()["cash_flows"]


@pytest.mark.parametrize("body", [
    {"term_sheet": SHEET, "settlement": "2026-12-07"},
    {"term_sheet": SHEET, "settlement": "2026-12-07", "yield": 0.1, "clean_price": 99},
    {"term_sheet": SHEET, "settlement": "2040-01-01", "yield": 0.1},
    {"term_sheet": SHEET, "settlement": "2026-12-07", "clean_price": -1},
    {"term_sheet": {**SHEET, "calendar": "../../etc/passwd"}, "settlement": "2026-12-07", "yield": 0.1},
    {"term_sheet": {**SHEET, "isin": "BAD"}, "yield": 0.1},
])
def test_bad_requests_get_422(body):
    assert client.post("/price", json=body).status_code == 422


def test_batch_isolates_bad_rows():
    items = [{"term_sheet": SHEET, "clean_price": 100},
             {"term_sheet": bond(isin=isin(5)).model_dump(mode="json"), "clean_price": -3}]
    out = client.post("/batch", json={"settlement": "2026-12-07", "items": items}).json()["results"]
    assert out[0]["error"] is None and out[1]["yield"] is None and out[1]["error"]


def test_elasticity_endpoints():
    sample = client.get("/samples").json()["bonds"]
    codes = [client.get(f"/elasticity/{b['term_sheet']['isin']}").status_code for b in sample[:6]]
    assert 200 in codes and 404 in codes
    quote = client.post("/elasticity/quote", json={
        "mid": 100, "quantity": 500, "typical_quantity": 50, "elasticity": -200, "client_side": "buy"})
    assert quote.json()["price"] > 100
