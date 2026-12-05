import math

import numpy as np

from illiq import pipeline as P
from illiq.cashflows import Bond, build_cashflows
from illiq.conformal import MondrianCalibrator
from illiq.pricing import dirty_price
from illiq.report import check_invariants

LV = (0.80, 0.90, 0.95)


def _rows(experiment, n=400):
    B, ev = experiment
    st = ev["stream"]; d = st["ds"].take(np.arange(0, len(st["ds"]), max(1, len(st["ds"]) // n))[:n])
    iv = B["v"].predict_spread(d, LV)
    return B, d, iv, P.price_rows(d, iv, LV)


def test_all_report_invariants_pass(experiment):
    B, d, iv, px = _rows(experiment)
    for name, ok, _ in check_invariants(d, iv, px, LV):
        assert ok, name


def test_ordering_nesting_and_positivity(experiment):
    _, d, iv, px = _rows(experiment)
    for L in LV:
        assert np.all(iv.lo[L] <= iv.point) and np.all(iv.point <= iv.hi[L])
        assert np.all(px["p_lo"][L] <= px["clean"]) and np.all(px["clean"] <= px["p_hi"][L])
        assert np.all(px["p_lo"][L] > 0)
    for a, b in zip(LV[:-1], LV[1:]):
        assert np.all(iv.lo[b] <= iv.lo[a]) and np.all(iv.hi[b] >= iv.hi[a])
        assert np.all(px["p_lo"][b] <= px["p_lo"][a]) and np.all(px["p_hi"][b] >= px["p_hi"][a])
    assert np.all(np.isfinite(px["clean"])) and np.all(px["clean"] > 0)


def test_price_interval_is_exact_pricing_of_yield_interval(experiment):
    """Independent recomputation: P(y_hi) = price lower bound, P(y_lo) = upper bound; asymmetric (convexity)."""
    _, d, iv, px = _rows(experiment, 120)
    t = d.tbl; asym = 0
    for i in range(len(d)):
        c = build_cashflows(Bond(float(t["coupon"][i]), int(t["freq"][i]), str(t["dc"][i]), int(t["maturity"][i])),
                            int(t["obs_date"][i]))
        for L in LV:
            lo_p = dirty_price(c, px["y_hi"][L][i])[0] - c.accrued
            hi_p = dirty_price(c, px["y_lo"][L][i])[0] - c.accrued
            assert lo_p == px["p_lo"][L][i] and hi_p == px["p_hi"][L][i]
        asym += abs((px["p_hi"][0.9][i] - px["clean"][i]) - (px["clean"][i] - px["p_lo"][0.9][i])) > 1e-6
    assert asym > 0.5 * len(d)               # not a symmetric P +/- width interval


def test_width_scales_linearly_with_sigma(experiment):
    B, d, iv, _ = _rows(experiment)
    v = B["v"]; c0 = v.scale.c
    w1 = iv.hi[0.9] - iv.lo[0.9]
    v.scale.c = 2 * c0
    try:
        iv2 = v.predict_spread(d, LV)
    finally:
        v.scale.c = c0
    w2 = iv2.hi[0.9] - iv2.lo[0.9]
    ok = iv.sigma > v.cfg.model.sigma_min_bps * 1.01
    assert ok.sum() > 100 and np.allclose(w2[ok], 2 * w1[ok])


def test_insufficient_calibration_is_explicitly_infinite_and_flagged(experiment):
    B, d, _, _ = _rows(experiment, 50)
    v = B["v"]; saved = v.cal
    try:
        v.cal = MondrianCalibrator(50).fit(np.array([1.0, 2.0, 3.0]), np.zeros(3, int), np.zeros(3, int))
        iv = v.predict_spread(d, LV)
        px = P.price_rows(d, iv, LV)
    finally:
        v.cal = saved
    assert np.all(np.isinf(iv.hi[0.95])) and np.all(np.isinf(iv.lo[0.95]))
    assert np.all((iv.flags & (1 << 4)) > 0)                       # INSUFFICIENT_CALIB
    assert np.all(px["p_lo"][0.95] == 0.0) and np.all(np.isposinf(px["p_hi"][0.95]))
    assert np.all(np.isfinite(px["clean"]))                        # the point stays finite
