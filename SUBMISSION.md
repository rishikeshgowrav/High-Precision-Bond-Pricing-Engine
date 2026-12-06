# Problem 1: High-Precision Bond Pricing Engine

**Candidate Name:** G RISHIKESH GOWRAV
**Institution & Roll Identifier:** VIT-AP UNIVERSITY, 23BCE7728
**GitHub Repository Link:** https://github.com/rishikeshgowrav/High-Precision-Bond-Pricing-Engine
**Target Commit Hash:** 3fb71d7abed3b42aa9bd801f6bc77b47c2269ac8

## 1. Problem Definition

One day-count or settlement mistake silently misprices a trade. The engine must turn term sheets and imperfect market data into reproducible prices and risk, fast, and measure how demand responds to price.

## 2. Solution Approach with Use Case

A dealer's valuation run:
1. Load term sheets; invalid ones are rejected with reasons.
2. Clean quotes: stale, crossed, malformed and outlier-spread rows are removed.
3. Bootstrap a government zero curve.
4. Quoted bonds get yield, yield-to-worst, risk and spreads; unquoted bonds are priced off the curve plus their rating's median spread.
5. RFQ history gives demand elasticity and a quote for large orders.
6. Outputs carry a market-snapshot hash.

Decisions:
- **Two engines.** NumPy for speed, 40-digit Decimal as referee. Cost: duplicated maths.
- **Conventions produce exact fractions** (`Legs`); engines never see dates.
- **Compile once, reprice many**: schedules change rarely, markets constantly.

## 3. User Interface Design

One page: edit a term sheet, enter price or yield; see yield, sensitivities, price-yield curve, cash flows and key-rate durations. A REST API and CLI share the code.

## 4. System Architecture & Technical Approach

**Formulation.** Dirty price P(y) = Σ CFᵢ(1+y/f)^(−nᵢ), nᵢ in compounding periods; simple interest in the final period. Clean = dirty − accrued. Curve: log-linear discount factors, sequential bootstrap. Z-spread: constant continuous spread over it.

**Demand.** ln Q = α(bond, side) + ε·x + u, x = signed log price offset; HC1 errors; sparse bonds shrunk to sector. Large-order concession: (Q/Q₀)^(1/|ε|).

**Algorithms.** Cash flows sit in padded arrays bucketed by power-of-two length. Pricing works in log space (log-sum-exp), so 100-year bonds and extreme yields cannot overflow. Yields use Newton on log price with a bisection safeguard, vectorized, each row frozen on convergence. Threads suit the kernel (NumPy releases the GIL); processes suit convention compilation.

**Stack.** Python 3.12, NumPy, Pydantic, FastAPI; hash-pinned lockfile, digest-pinned image.

## 5. Invariants, Concurrency & Edge Conditions

Tested (103 tests, many property-based):
- dirty = clean + accrued; price-yield round trip; strictly decreasing price; non-negative convexity
- par bond = 100; analytic DV01 matches bump-and-reprice
- yield-to-worst ≤ yield-to-maturity
- bootstrap reprices inputs; key-rate durations sum to effective duration
- vector matches Decimal (price 1e-12 relative, yield 1e-10)
- bit-identical results across repeats, input order, batch composition, threads and processes

Edge and adversarial: leap days, end-of-month, holidays at maturity, four stub types, ex-coupon negative accrued, negative and 500% yields, NaN/infinite/negative prices, path-traversal calendar names, duplicate ISINs, poisoned batch rows.

## 6. Empirical Benchmarks

i7-13700H, Docker Desktop (20 logical CPUs, 7.6 GB), 8 workers, seed 99; 4,000 distinct synthetic bonds (mean 25 cash flows) replicated to 1,000,000.

| Operation | Throughput (bonds/s) | 1M time |
|---|---|---|
| Price | 1.06M | 0.94 s |
| Yield solve | 0.26M | 3.8 s |
| Risk | 1.4M | 0.70 s |

Convention compile: 2,300–7,300 bonds/s across runs. Single-bond price-to-yield with risk: p50 0.6–0.95 ms, p99 4–7 ms. Vector pricing ran 47–105× faster than Decimal across runs. Max yield round-trip error 3×10⁻¹⁴.

Sample run: 80 bonds, all 7 planted bad rows rejected, maximum price gap to Decimal 1×10⁻¹³. Sector elasticity estimates fell within 5% of the generator's hidden values.

## 7. Trade-offs & Scalability Limits

- float64 plus Decimal parity instead of Decimal everywhere.
- Padding spends memory (under 2× waste) for vectorization.
- Replication measures kernel throughput, not 1M distinct compiles.
- Log-linear curve: robust and local, but forwards jump at pillars.
- Demand regression assumes offered prices are exogenous; live data needs an instrument.
- Fixed-date holidays only; no floating-rate notes.

**At 10×** (10M bonds) compilation fails first: Python `Fraction` loops would take tens of minutes. Remedy: persist compiled arrays by term-sheet hash and settlement date, move day counting to integer vectors or Rust, and shard by ISIN across nodes. Arrays (several GB) would be memory-mapped per shard.

## 8. AI Assistance Audit Log

**Tools:** Claude Code (Claude Opus 5.5 for planning, Claude Sonnet 5.5 for implementation).

**Flaw 1.** The AI-written engine validated only the dirty price. A clean price of **−1.0** returned a **4,076% yield**, because 3.09 of accrued interest made the dirty price positive. Investigating a wrong AI-written test (it assumed 1e-300 was unsolvable) exposed the hole. Fix: require a positive, finite clean quote in single and batch paths; test −1 and 0.

**Flaw 2.** The first Dockerfile installed `uv` just to install dependencies; the first end-to-end run took 3m19s, over the limit. Timing each layer showed downloads dominating. Fix: `pip --require-hashes` from an export of `uv.lock`, plus a test that the two agree. Cold build fell to 52 s.
