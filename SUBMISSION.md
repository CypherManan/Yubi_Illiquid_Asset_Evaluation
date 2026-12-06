# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Manan Mittal \
**Neo ID:** L3N8G1G0 \
**Institution & Roll Identifier:** VIT Bhopal Univesity, 23BAI10011 \
**GitHub Repository Link:**  https://github.com/CypherManan/Yubi_Illiquid_Asset_Evaluation \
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
1. Target s = z-spread (bps). 
2. Prediction: ŝ = anchor + ridge(x) + kernel residual correction, where anchor is the as-of mean spread of same-rating trades (strictly earlier dates, own bond excluded). 
3. σ̂(x) is a ridge on log out-of-fold |residual|. Normalised split conformal, Mondrian cells (liquidity tercile × rating bucket), gives ŝ ± q̂σ̂, q̂ = ⌈(n+1)(1−α)⌉-th score. 
4. Price is strictly decreasing in yield, so pricing the interval endpoints preserves coverage exactly (asymmetric by convexity). 
5. ACI adapts α online from weekly feedback. Python and NumPy only; blocked brute-force neighbour search.

## 5. Invariants, Concurrency & Edge Conditions
**Invariants (90 tests):** 
price monotone in yield (10k bonds); yield round-trip 1e-10; par at coupon date; 60-digit decimal parity (1e-12); lo ≤ point ≤ hi; 80⊆90⊆95; price interval equals pricing of yield interval exactly; finite-sample coverage (500 replications, exact binomial test); ACI long-run error within 1.5 pts; features unchanged by labels at or after the row's date; refit with test labels destroyed gives identical models; +50 bp shift of all yields shifts predictions by 50 bp (error 0.000); byte-identical output per seed. 
**Edge cases:** 
zero/one/identical comparables, empty target or calibration cell, matured/one-day/50-year bonds, zero coupon, negative yields, leap-day/month-end maturities, stale quotes, unseen sector/rating, ±2000 bp outlier, constant spreads. Single-threaded.

## 6. Empirical Benchmarks & Performance Metrics
**Setup:** 1 vCPU Xeon 2.3 GHz, 4 GB, Linux, Python 3.12.3 (Docker pins 3.11.9), NumPy 1.26.4, seed 42. Synthetic market of 30,816 rows split into train, calibration, test and stress sets of 16,415, 5,226, 5,461 and 3,714 rows. 889 test rows are masked cold targets. All results are on synthetic data.

**Calibration:** Empirical coverage at nominal 80/90/95%, with mean interval width in bp:
Test: 0.754/0.893/0.956, width 90/125/160. The 90% figure has a Wilson 95% interval of 0.885 to 0.901.
Stress, static: 0.428/0.573/0.687, width 91/127/163.
Stress with ACI (γ=0.05): 0.596/0.774/0.882, width 133/206/296.
The regime shift breaks static coverage. ACI recovers part of it by widening intervals but stays below nominal. Stress 90% coverage for γ of 0.01/0.05/0.1/0.2 is 0.62/0.77/0.84/0.87, reported for sensitivity and not used to choose γ. Across six seeds, test 90% coverage averages 0.890 (0.833 to 0.914) and stress with ACI 0.787 (0.766 to 0.816).

**Accuracy:** Point MAE in bp, test/stress: last trade 45.5/81.1, rating by tenor median 37.1/82.7, kNN 36.8/84.1, our model 31.5/65.4 (price MAE 1.72/3.27 points). Ridge alone scores 32.3 on test, so the kernel correction adds a little. A Gaussian interval reaches 0.899 test coverage at width 132, so in distribution our conformal intervals are only slightly sharper (125); the gain is the finite sample guarantee. Mondrian cells barely changed the worst cell gap.

**Speed:** Fit takes 1.2/9.1/34.0 s at 4.3k/16.4k/54.6k training rows. Prediction on 1,000 row batches has p50/p95/p99 latency of 350/391/440 ms (2,878 rows/s). Price mapping runs at 22k rows/s, peak memory is 675 MB, and `make run` takes 19.6 s.

## 7. Trade-Off Analysis & Scalability Limits
1. Brute-force neighbours are exact but O(n·m); callable optionality is not priced. 
2. Coverage needs exchangeability: stress static coverage fails (0.57) and ACI only partly recovers (0.77 against 0.90), so the blueprint's ≥0.80 stress target is missed at default γ. 
3. Predict at 100k rows would take about 35 s, missing the 5 s design target. 
4. Largest measured scale is 3.3× rows, not 10×; at 54.6k training rows out-of-fold kernel scoring is 28.6 of 34.0 s and predict falls to 1.8k rows/s. 
5. ## 6. Empirical Benchmarks & Performance Metrics
**Setup.** 1 vCPU Xeon 2.3 GHz, 4 GB, Linux, Python 3.12.3 (Docker pins 3.11.9), NumPy 1.26.4, seed 42. Synthetic market of 30,816 rows split into train, calibration, test and stress sets of 16,415, 5,226, 5,461 and 3,714 rows. 889 test rows are masked cold targets. All results are on synthetic data.

**Calibration.** Empirical coverage at nominal 80/90/95%, with mean interval width in bp:
Test: 0.754/0.893/0.956, width 90/125/160. The 90% figure has a Wilson 95% interval of 0.885 to 0.901.
Stress, static: 0.428/0.573/0.687, width 91/127/163.
Stress with ACI (γ=0.05): 0.596/0.774/0.882, width 133/206/296.
The regime shift breaks static coverage. ACI recovers part of it by widening intervals but stays below nominal. Stress 90% coverage for γ of 0.01/0.05/0.1/0.2 is 0.62/0.77/0.84/0.87, reported for sensitivity and not used to choose γ. Across six seeds, test 90% coverage averages 0.890 (0.833 to 0.914) and stress with ACI 0.787 (0.766 to 0.816).

**Accuracy.** Point MAE in bp, test/stress: last trade 45.5/81.1, rating by tenor median 37.1/82.7, kNN 36.8/84.1, our model 31.5/65.4 (price MAE 1.72/3.27 points). Ridge alone scores 32.3 on test, so the kernel correction adds a little. A Gaussian interval reaches 0.899 test coverage at width 132, so in distribution our conformal intervals are only slightly sharper (125); the gain is the finite sample guarantee. Mondrian cells barely changed the worst cell gap.

**Speed.** Fit takes 1.2/9.1/34.0 s at 4.3k/16.4k/54.6k training rows. Prediction on 1,000 row batches has p50/p95/p99 latency of 350/391/440 ms (2,878 rows/s). Price mapping runs at 22k rows/s, peak memory is 675 MB, and `make run` takes 19.6 s.Remediation: ANN or KD-tree index, subsampled out-of-fold scoring, sharding by sector, rolling calibration windows.

## 8. AI Assistance Audit Log
Tool: Claude Sonnet 5.5 (Anthropic). Incidents:
1. Fallback-filled comparables (0 when none existed) turned the anchor and own-spread feature into absolute spread levels for early rows. Detected by the +50 bp shift test (errors to 13 bp); excluded no-comparable rows from fitting and added a regression test.
2. The ACI clamp α ≥ 0.001 voided the guarantee (13.5% error against 10%); removed the lower clamp so an infinite interval is possible.
3. `log_anchor` damped market pass-through (stress and out-of-sample test failures, 0.69 coverage); restricted to the scale model.
4. Yield solver tolerance too loose for long high-yield bonds; a test expected the wrong 30/360 value.
Anchor changes followed stress diagnostics, so stress is not fully untouched.
