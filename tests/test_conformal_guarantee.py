import math

import numpy as np
import pytest

from illiq.conformal import MondrianCalibrator, aci_run, conformal_quantile, conformal_rank


def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def test_quantile_index_edge_sizes():
    assert conformal_rank(1, 0.05) == 2 and conformal_quantile(np.array([1.0]), 0.05) == math.inf
    assert conformal_rank(18, 0.05) == 19 and conformal_quantile(np.arange(18.0), 0.05) == math.inf
    assert conformal_rank(19, 0.05) == 19 and conformal_quantile(np.arange(19.0), 0.05) == 18.0
    assert conformal_rank(20, 0.05) == 20
    assert conformal_rank(100, 0.10) == 91
    assert conformal_rank(9, 0.10) == 9           # float noise (10*0.9) must not push this to 10
    assert conformal_rank(4, 0.20) == 4
    assert conformal_quantile(np.array([]), 0.1) == math.inf


@pytest.mark.parametrize("alpha", [0.2, 0.1, 0.05])
def test_finite_sample_coverage_500_reps(alpha):
    rng = np.random.default_rng(11)
    n, reps, m = 200, 500, 200
    covered_single, cov_all = 0, []
    for _ in range(reps):
        cal = np.sort(np.abs(rng.standard_t(3, n)))
        q = conformal_quantile(cal, alpha)
        test = np.abs(rng.standard_t(3, m))
        cov_all.append(np.mean(test <= q))
        covered_single += int(test[0] <= q)
    assert np.mean(cov_all) >= 1 - alpha - 0.01
    # exact binomial lower tail: P(X <= observed) under p = 1-alpha must not be extreme
    assert binom_cdf(covered_single, reps, 1 - alpha) > 1e-3


def test_undercoverage_without_plus_one():
    """Regression: the naive ceil(n(1-a)) index undercovers at small n; ours does not."""
    rng = np.random.default_rng(5)
    n, alpha, reps = 20, 0.10, 20_000
    ours, naive = 0, 0
    for _ in range(reps):
        cal = np.sort(rng.random(n)); t = rng.random()
        ours += t <= conformal_quantile(cal, alpha)
        naive += t <= cal[math.ceil(n * (1 - alpha)) - 1]
    assert ours / reps >= 0.895
    assert naive / reps < ours / reps


def test_mondrian_cell_coverage_within_4pts():
    rng = np.random.default_rng(3)
    scales = np.linspace(0.5, 5, 9)
    cell = rng.integers(0, 9, 6000); rb = cell % 3
    sc = np.abs(rng.standard_normal(6000)) * scales[cell]
    cal = MondrianCalibrator(50).fit(sc, cell, rb)
    tc = rng.integers(0, 9, 30000)
    ts = np.abs(rng.standard_normal(30000)) * scales[tc]
    q = cal.quantile(0.10, tc)
    for c in range(9):
        m = tc == c
        assert m.sum() >= 50
        assert abs(np.mean(ts[m] <= q[m]) - 0.90) < 0.04


def test_mondrian_fallback_chain_and_unseen_cell():
    rng = np.random.default_rng(0)
    sc = rng.random(400); cell = np.where(np.arange(400) < 395, 0, 1); rb = np.zeros(400, int)
    cal = MondrianCalibrator(50).fit(sc, cell, rb)
    q = cal.quantile(0.1, np.array([0, 1, 7]))        # cell 1 tiny, cell 7 never seen -> fallbacks, finite
    assert np.all(np.isfinite(q))


def test_aci_long_run_coverage_under_shift():
    rng = np.random.default_rng(8)
    cal = MondrianCalibrator(50).fit(np.abs(rng.standard_normal(500)), np.zeros(500, int), np.zeros(500, int))
    T, alpha = 5000, 0.10
    scale = np.where(np.arange(T) < 1000, 1.0, 2.0)          # variance doubles after 1000 steps
    e = np.abs(rng.standard_normal(T)) * scale
    q_static = cal.quantile(alpha, np.zeros(T, int))
    q_aci, path = aci_run(cal, np.zeros(T, int), e, np.arange(T), alpha, 0.01)
    err_static = np.mean(e[1000:] > q_static[1000:])
    err_aci = np.mean(e > q_aci)
    assert err_static > 0.25                                  # drift really breaks static conformal
    assert abs(err_aci - alpha) < 0.015                       # ACI restores long-run coverage within 1.5 pts
    assert path.max() <= 0.5
