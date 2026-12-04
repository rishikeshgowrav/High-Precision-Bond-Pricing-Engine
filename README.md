# Bond pricing engine

Deterministic, high-throughput pricing of fixed-income instruments: term-sheet conventions, day counts, cash-flow schedules, yield/price, risk, zero curve and spreads, and price elasticity of demand.

## Run it (one command)

Requires Docker.

```
docker compose run --rm --build engine
```

This builds the pinned image, runs the test suite, values the sample data, checks that repeated runs give identical output hashes, and benchmarks a 200,000-bond reprice. `make run` does the same.

Web UI and API (docs at `/docs`):

```
docker compose up --build ui        # http://localhost:8000
```

Without Docker (Python 3.12 and [uv](https://docs.astral.sh/uv/)):

```
uv run --frozen pytest
uv run --frozen bondengine run      # writes out/prices.csv, rejections.csv, report.md
uv run --frozen bondengine bench --tiles 250     # 1,000,000 bonds
uv run --frozen bondengine serve
```

![Pricing UI](docs/ui.png)

## Execution flow

```mermaid
flowchart LR
  A[Term sheets JSON] --> V[Validation]
  Q[Quotes CSV] --> C[Cleaning: stale, crossed, malformed]
  G[Government instruments] --> B[Bootstrap zero curve]
  V --> L[Conventions: schedule, day count, accrued -> exact Legs]
  L --> K[Vector kernel float64]
  L --> R[Reference engine Decimal]
  R -. parity .- K
  C --> O[Spread outlier filter]
  B --> O
  O --> S[Hashed market snapshot]
  S --> K
  K --> P[Price, yield, YTW, duration, convexity, DV01, Z/G spread]
  F[RFQ data] --> E[Demand elasticity and size-adjusted quotes]
  P --> OUT[prices.csv, rejections.csv, report.md, API, UI]
  E --> OUT
```

## Layout

| Path | Responsibility |
|---|---|
| `src/bondengine/conventions/` | day counts, calendars, business-day rules |
| `src/bondengine/instruments/` | validated term sheets, ISIN check, schedules |
| `src/bondengine/cashflows.py` | the only place conventions become exact cash flows |
| `src/bondengine/pricing/` | vector kernel, Decimal reference, yield-to-worst, spreads, key-rate durations |
| `src/bondengine/marketdata/` | ingestion, cleaning, curve bootstrap, snapshot |
| `src/bondengine/elasticity/` | yield elasticity, demand regression, size impact |
| `src/bondengine/batch/` | compile-once, reprice-many portfolio |
| `src/bondengine/api/` | REST service and single-page UI |
| `tests/` | unit, invariants, parity, determinism, adversarial |
| `data/` | seeded synthetic sample data and holiday files |

## Conventions supported

- Day counts: 30/360, 30E/360, 30E/360 ISDA, ACT/360, ACT/365F, ACT/364, ACT/365L, ACT/ACT ISDA, ACT/ACT ICMA, BUS/252.
- Business days: unadjusted, following, modified following, preceding, modified preceding; joint calendars such as `IN+US`.
- Schedules: annual to monthly, short or long stubs at either end, end-of-month rule, ex-coupon period.
- Instruments: fixed, zero, step-up, amortizing, callable, T-bill. Floating-rate notes are not supported.
- Yield: street convention (compounded at coupon frequency); simple interest in the final period (configurable); T-bills on a simple yield in the term sheet's day count (sample data uses ACT/365F).

## Data caveats

All sample bonds, quotes and RFQs are synthetic (`scripts/gen_data.py`, fixed seed). Holiday files contain fixed-date holidays only; append the exchange's published movable holidays before real use.

## API

| Endpoint | Purpose |
|---|---|
| `POST /price` | full valuation from `yield` or `clean_price` (yields are decimals) |
| `POST /yield`, `/risk`, `/schedule` | focused views |
| `POST /batch` | up to 5,000 bonds; bad rows fail individually |
| `GET /elasticity/{isin}`, `POST /elasticity/quote` | demand elasticity and size-adjusted price |
| `GET /samples`, `/health` | sample book, liveness |

The service has no authentication; the compose file binds it to localhost.
