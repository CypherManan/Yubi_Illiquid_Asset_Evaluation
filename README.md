# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

Prices non-actively-traded bonds: a point price/yield/spread **plus 80/90/95 % prediction intervals** built with
(normalised, Mondrian) split-conformal calibration and Adaptive Conformal Inference (ACI) for regime drift.
Runtime dependency: **NumPy only** (pytest for tests).

## Run (one command)

```bash
make run          # seeded synthetic market -> fit -> calibrate -> predict -> report (~20 s on 1 vCPU; limit 180 s)
```

Docker alternative: `docker build -t yubi-p2 . && docker run --rm yubi-p2` (CMD is `make run`).
Other targets: `make test` (90 tests), `make bench` (writes `out/bench.json`), `make wordcount`, `make check-layout`.
Outputs land in `out/`: `predictions.csv`, `report.json`, `data/` (generated CSVs incl. `ground_truth.csv`).
Exit codes: 0 ok · 2 schema error · 3 insufficient calibration data · 4 invariant violated.

## Architecture / data flow

```
observations.csv + benchmark_curve.csv
   schema.validate (reject/repair/flag, counted in report.json)
   curve.fit      Nelson-Siegel per date (grid over lambda, closed-form OLS)
   z-spread s = traded_yield - curve(tenor)   [bps]  (labelled rows)
   features.prepare   as-of comparables (trades strictly BEFORE obs_date, own bond excluded)
   chronological split  TRAIN 60% | CALIB 20% | TEST 20%  (of non-stress dates) + STRESS (last 91 days)
   model:  s_hat = anchor + ridge(x) + kernel residual correction      (anchor = as-of comparable level)
   sigma:  ridge on log|out-of-fold residual|  (heteroskedastic scale)
   conformal: scores |s - s_hat|/sigma on CALIB -> Mondrian cells (liquidity tercile x rating bucket)
   predict: s in [s_hat -/+ q*sigma]  ->  yield = curve + s  ->  price via exact cash flows
            (price strictly decreasing in yield => price interval has the SAME coverage, asymmetric by convexity)
   ACI: online working level alpha_t from realised misses (labels revealed after each weekly batch)
```

| module | role |
|---|---|
| `daycount, cashflows, pricing` | ACT/365F, ACT/360, 30/360US; EOM-aware schedules; street-convention price, Newton+bisection yield, duration/convexity |
| `curve, schema, synth` | NS curve; CSV validation; seeded synthetic market (the model never imports `synth`) |
| `features, model, sigma` | leakage-safe comparables; ridge + Nadaraya-Watson kernel; scale model |
| `conformal, metrics, pipeline, report, cli, bench` | calibration, ACI, metrics, orchestration, I/O, benchmark protocol |

Layering: `daycount → cashflows → pricing → curve → features → model/sigma → conformal → pipeline → cli`.

## Using your own data

`python -m illiq price --obs observations.csv --curve benchmark_curve.csv --asof 2026-12-04`
fits on history up to `--asof` only and prices that date's rows with empty `traded_yield`
(schema: see `src/illiq/schema.py`; `benchmark_curve.csv` = `obs_date,tenor_years,yield`).
`python -m illiq evaluate --pred out/predictions.csv --truth truth.csv` scores yield-space coverage.

## Scope and known limits (see SUBMISSION.md for measured numbers)

Fixed/zero coupon bullet bonds only; callables are a flag, not an option price. Conformal coverage assumes
exchangeability: under regime shift static coverage degrades, ACI recovers part of it (measured, not claimed).
Pricing convention: periodic compounding, street-style exponent `w + k` so clean price is exactly par when
coupon = yield on a coupon date, for every day count.
