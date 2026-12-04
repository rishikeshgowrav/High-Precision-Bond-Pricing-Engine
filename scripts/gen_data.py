"""Generates the seeded sample evaluation data in ``data/``. All of it is synthetic.

The engine never reads the "true" parameters used here.
"""
import json
import math
import random
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from bondengine.cashflows import build_legs, settlement_date
from bondengine.conventions.dates import add_months
from bondengine.instruments.schedule import build_schedule
from bondengine.instruments.termsheet import TermSheet
from bondengine.synth import make_isin

ROOT = Path(__file__).resolve().parents[1] / "data"
IST = timezone(timedelta(hours=5, minutes=30))
AS_OF = datetime(2026, 12, 4, 17, 0, tzinfo=IST)
SECTOR_SPREAD = {"BANK": 0.0070, "NBFC": 0.0105, "INFRA": 0.0090, "CORPORATE": 0.0085}
RATING_SPREAD = {"AAA": 0.0, "AA+": 0.0030, "AA": 0.0060, "A": 0.0130}
TRUE_ELASTICITY = {"SOVEREIGN": -400.0, "BANK": -260.0, "NBFC": -180.0, "INFRA": -150.0, "CORPORATE": -210.0}


def true_zero(t: float) -> float:
    return 0.0645 + 0.0070 * (1 - math.exp(-t / 5.0)) - 0.0012 * math.exp(-t / 0.4)


def true_clean(ts: TermSheet, settle: date, spread: float) -> float:
    legs = build_legs(ts, settle)
    dirty = 0.0
    for flow, amount in zip(legs.flows, legs.amounts):
        t = (flow.payment_date - settle).days / 365.0
        dirty += float(amount) * math.exp(-(true_zero(t) + spread) * t)
    return dirty - float(legs.accrued)


def government() -> list[TermSheet]:
    sheets = []
    for n, days in enumerate((91, 182, 364)):
        maturity = date(2026, 12, 7) + timedelta(days=days)
        sheets.append(TermSheet(isin=make_isin(n, "ING"), kind="tbill", issue_date=maturity - timedelta(days=days),
                                maturity_date=maturity, day_count="ACT/365F", frequency=1, calendar="IN",
                                sector="SOVEREIGN", rating="SOV"))
    gsecs = [(2028, 4, 0.0672), (2029, 9, 0.0688), (2031, 6, 0.0702), (2033, 8, 0.0718),
             (2036, 10, 0.0710), (2041, 3, 0.0724), (2056, 5, 0.0730)]
    for n, (year, month, coupon) in enumerate(gsecs, start=3):
        maturity = date(year, month, 14)
        sheets.append(TermSheet(isin=make_isin(n, "ING"), issue_date=date(2024, month, 14), maturity_date=maturity,
                                coupon_rate=f"{coupon:.4f}", frequency=2, day_count="30/360", calendar="IN",
                                sector="SOVEREIGN", rating="SOV"))
    return sheets


def corporates(rng: random.Random, count: int = 80) -> list[TermSheet]:
    out = []
    for n in range(count):
        years = rng.choice((2, 3, 3, 5, 5, 7, 10, 15))
        issue = date(2026, 12, 4) - timedelta(days=rng.randint(60, 700))
        maturity = add_months(issue, 12 * years)
        fields = dict(
            isin=make_isin(n, "INC"), issue_date=issue, maturity_date=maturity,
            coupon_rate=f"{rng.randint(720, 1050) / 10000:.4f}", frequency=rng.choice((1, 2, 2, 4)),
            day_count="ACT/ACT-ICMA", calendar="IN", business_day_rule="following",
            sector=rng.choice(tuple(SECTOR_SPREAD)), rating=rng.choice(("AAA", "AAA", "AA+", "AA", "A")),
        )
        ts = TermSheet(**fields)
        future = [p.end for p in build_schedule(ts)[:-1] if p.end > date(2027, 3, 1)]
        if n % 11 == 3 and future:
            fields["calls"] = [{"on": d, "price": "100.5"} for d in future[len(future) // 2:][:3]]
        elif n % 11 == 5 and len(future) >= 3:
            fields["amortization"] = [{"on": d, "percent": "25"} for d in future[-3:]]
        elif n % 11 == 7:
            fields["coupon_rate"] = "0"
            fields["frequency"] = 1
        elif n % 11 == 9 and future:
            fields["coupon_steps"] = [{"on": future[len(future) // 2], "rate": "0.1100"}]
        if n % 13 == 4:
            fields["ex_coupon_days"] = 7
        out.append(TermSheet(**fields))
    return out


def main() -> None:
    rng = random.Random(20261204)
    ROOT.mkdir(exist_ok=True)

    def write(name: str, text: str) -> None:
        (ROOT / name).write_text(text, encoding="utf-8", newline="\n")

    curve = []
    for ts in government():
        settle = settlement_date(ts, AS_OF.date())
        curve.append({"term_sheet": ts.model_dump(mode="json"), "clean_price": round(true_clean(ts, settle, 0.0), 6)})
    write("curve_instruments.json", json.dumps(curve, indent=1) + "\n")

    bonds = corporates(rng)
    write("sample_bonds.json", json.dumps([b.model_dump(mode="json") for b in bonds], indent=1) + "\n")

    quotes = ["isin,timestamp,bid,ask,size"]
    rfqs = ["isin,sector,side,price,mid,quantity"]
    for n, ts in enumerate(bonds):
        settle = settlement_date(ts, AS_OF.date())
        spread = SECTOR_SPREAD[ts.sector] + RATING_SPREAD[ts.rating] + rng.gauss(0, 0.0006)
        mid = true_clean(ts, settle, spread)
        if n % 9 != 8:  # every ninth bond is left unquoted (priced from the curve)
            for k in range(rng.randint(1, 3), 0, -1):
                stamp = (AS_OF - timedelta(minutes=17 * k)).isoformat()
                m = mid * (1 + rng.gauss(0, 0.0003))
                half = m * rng.uniform(0.0008, 0.0025)
                quotes.append(f"{ts.isin},{stamp},{m - half:.4f},{m + half:.4f},{rng.randint(1, 40) * 5}")
        if n % 2 == 0:
            typical = rng.uniform(20, 80)
            for _ in range(rng.randint(8, 90)):
                side = rng.choice(("buy", "sell"))
                x = rng.gauss(0, 0.003)
                price = mid * math.exp(x if side == "buy" else -x)
                quantity = typical * math.exp(TRUE_ELASTICITY[ts.sector] * x + rng.gauss(0, 0.35))
                rfqs.append(f"{ts.isin},{ts.sector},{side},{price:.6f},{mid:.6f},{quantity:.4f}")

    # Deliberately bad rows that the pipeline must reject.
    fresh = (AS_OF - timedelta(minutes=1)).isoformat()
    old = (AS_OF - timedelta(days=3)).isoformat()
    later = (AS_OF + timedelta(hours=1)).isoformat()
    quotes += [
        f"{bonds[0].isin},{fresh},105.0,101.0,10",
        f"{bonds[1].isin},{old},99.0,99.5,10",
        f"{bonds[2].isin},{fresh},nan,99.5,10",
        f"{bonds[4].isin},{later},99.0,99.5,10",
        f"{bonds[6].isin},not-a-date,99.0,99.5,10",
        f"{bonds[10].isin},{fresh},-1,99.5,10",
        f"{bonds[12].isin},{fresh},61.00,61.10,10",  # fat-finger: caught by the spread outlier filter
    ]
    write("sample_quotes.csv", "\n".join(quotes) + "\n")
    write("sample_rfqs.csv", "\n".join(rfqs) + "\n")
    write("sample_meta.json", json.dumps({"as_of": AS_OF.isoformat()}, indent=1) + "\n")


if __name__ == "__main__":
    main()
