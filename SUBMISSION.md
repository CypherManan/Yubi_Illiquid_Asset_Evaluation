# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** [Full Name]
**Institution & Roll Identifier:** [College | Roll]
**GitHub Repository Link:** [URL]
**Target Commit Hash:** fe35084 (code commit; this file added in the next commit)

## 1. Problem Definition
Price bonds with no recent trade: a point price/yield plus intervals that are calibrated (nominal 90% covers about 90%, per segment, under drift) and as narrow as that allows.

## 2. Solution Approach with Use Case
Use case: a desk marks an illiquid corporate bond.
1. Load terms, trade history, benchmark curve.
2. Fit the curve; derive z-spreads from observed trades.
3. Predict the bond's spread from as-of comparables.
4. Convert spread to yield and price with exact cash-flow math.
5. Return price, yield, 80/90/95% intervals, flags.

Trade-offs: spread over price regression; ridge plus kernel over boosted trees (NumPy only); conformal over Gaussian intervals (finite-sample guarantee).

## 3. User Interface Design
CLI (`run`, `price`, `evaluate`, `bench`), CSV/JSON outputs, ASCII reliability table. No web UI, deliberately.

## 4. System Architecture & Technical Approach
Target s = z-spread (bps). Prediction: ŝ = anchor + ridge(x) + kernel residual correction, where anchor is the as-of mean spread of same-rating trades (strictly earlier dates, own bond excluded). σ̂(x) is a ridge on log out-of-fold |residual|. Normalised split conformal, Mondrian cells (liquidity tercile × rating bucket), gives ŝ ± q̂σ̂, q̂ = ⌈(n+1)(1−α)⌉-th score. Price is strictly decreasing in yield, so pricing the interval endpoints preserves coverage exactly (asymmetric by convexity). ACI adapts α online from weekly feedback. Python and NumPy only; blocked brute-force neighbour search.

## 5. Invariants, Concurrency & Edge Conditions
Invariants (90 tests): price monotone in yield (10k bonds); yield round-trip 1e-10; par at coupon date; 60-digit decimal parity (1e-12); lo ≤ point ≤ hi; 80⊆90⊆95; price interval equals pricing of yield interval exactly; finite-sample coverage (500 replications, exact binomial test); ACI long-run error within 1.5 pts; features unchanged by labels at or after the row's date; refit with test labels destroyed gives identical models; +50 bp shift of all yields shifts predictions by 50 bp (error 0.000); byte-identical output per seed. Edge cases: zero/one/identical comparables, empty target or calibration cell, matured/one-day/50-year bonds, zero coupon, negative yields, leap-day/month-end maturities, stale quotes, unseen sector/rating, ±2000 bp outlier, constant spreads. Single-threaded.

## 6. Empirical Benchmarks & Performance Metrics
Environment: 1 vCPU Xeon 2.3 GHz, 4 GB, Linux, Python 3.12.3 (Docker pins 3.11.9), NumPy 1.26.4, seed 42, synthetic market 30,816 rows (889 test rows are masked cold targets), train/calib/test/stress 16,415/5,226/5,461/3,714. Synthetic data only.

PICP (80/90/95), MPIW bp:
- Test: 0.754 / 0.893 [Wilson 0.885,0.901] / 0.956; 90 / 125 / 160.
- Stress, static: 0.428 / 0.573 / 0.687; 91 / 127 / 163.
- Stress, ACI γ=0.05: 0.596 / 0.774 / 0.882; 133 / 206 / 296.

ACI stress PICP90 by γ (0.01/0.05/0.1/0.2): 0.62/0.77/0.84/0.87; reported, not used to choose γ. Six seeds, test PICP90 0.890 mean (0.833–0.914); stress ACI 0.787 (0.766–0.816).
Point MAE bp, test/stress: B0 last-trade 45.5/81.1; B1 rating×tenor median 37.1/82.7; B2 kNN 36.8/84.1; model 31.5/65.4 (price MAE 1.72/3.27 points). Gaussian B3 test PICP90 0.899, MPIW 132: in-distribution conformal is only slightly sharper; its value is the guarantee. Ablation test MAE: ridge 32.3, +kernel 31.5; Mondrian barely changed worst-cell gap.
Performance: fit 1.2/9.1/34.0 s at 4.3k/16.4k/54.6k training rows; predict batch of 1,000: p50/p95/p99 350/391/440 ms, 2,878 rows/s; price map 22k rows/s; peak RSS 675 MB. `make run` 19.6 s.

## 7. Trade-Off Analysis & Scalability Limits
Brute-force neighbours are exact but O(n·m); callable optionality is not priced. Coverage needs exchangeability: stress static coverage fails (0.57) and ACI only partly recovers (0.77 against 0.90), so the blueprint's ≥0.80 stress target is missed at default γ. Predict at 100k rows would take about 35 s, missing the 5 s design target. Largest measured scale is 3.3× rows, not 10×; at 54.6k training rows out-of-fold kernel scoring is 28.6 of 34.0 s and predict falls to 1.8k rows/s. Remediation: ANN or KD-tree index, subsampled out-of-fold scoring, sharding by sector, rolling calibration windows.

## 8. AI Assistance Audit Log
Tool: Claude Sonnet 5.5 (Anthropic). Incidents:
1. Fallback-filled comparables (0 when none existed) turned the anchor and own-spread feature into absolute spread levels for early rows. Detected by the +50 bp shift test (errors to 13 bp); excluded no-comparable rows from fitting and added a regression test.
2. The ACI clamp α ≥ 0.001 voided the guarantee (13.5% error against 10%); removed the lower clamp so an infinite interval is possible.
3. `log_anchor` damped market pass-through (stress and out-of-sample test failures, 0.69 coverage); restricted to the scale model.
4. Yield solver tolerance too loose for long high-yield bonds; a test expected the wrong 30/360 value.
Anchor changes followed stress diagnostics, so stress is not fully untouched.
