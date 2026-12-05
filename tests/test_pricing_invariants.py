from datetime import date

import numpy as np
import pytest

from illiq.cashflows import Bond, build_cashflows, coupon_dates_desc
from illiq.pricing import (clean_price, convexity, dirty_price, modified_duration, reference_dirty_price,
                           yield_from_dirty)

DCS = ["ACT/365F", "ACT/360", "30/360US"]
FREQS = [0, 1, 2, 4, 12]
BASE = date(2026, 1, 1).toordinal()


def random_bond(rng):
    freq = int(rng.choice(FREQS))
    mat = BASE + int(rng.integers(2, 365 * 30))
    cpn = 0.0 if freq == 0 else float(rng.uniform(0, 0.12))
    settle = BASE + int(rng.integers(0, 200))
    return Bond(cpn, freq, str(rng.choice(DCS)), mat), settle


def test_monotone_decreasing_10k():
    rng = np.random.default_rng(1)
    ys = np.linspace(-0.05, 0.40, 40)
    for _ in range(10_000):
        b, s = random_bond(rng)
        if b.maturity <= s:
            continue
        p = dirty_price(build_cashflows(b, s), ys)
        assert np.all(np.diff(p) < 0)


def test_round_trip_yield_price():
    rng = np.random.default_rng(2)
    for _ in range(2000):
        b, s = random_bond(rng)
        if b.maturity <= s:
            continue
        c = build_cashflows(b, s)
        y = float(rng.uniform(-0.02, 0.25))
        assert abs(yield_from_dirty(c, dirty_price(c, y)[0]) - y) < 1e-10


@pytest.mark.parametrize("dc", DCS)
@pytest.mark.parametrize("freq", [1, 2, 4, 12])
def test_par_at_coupon_date(dc, freq):
    mat = date(2033, 8, 31).toordinal()
    for k in range(0, 8):
        settle = coupon_dates_desc(mat, freq, BASE)[-1] + 0
        ds = coupon_dates_desc(mat, freq, BASE + 40 * k)
        settle = ds[-1]
        for cpn in (0.03, 0.07):
            c = build_cashflows(Bond(cpn, freq, dc, mat), settle)
            assert abs(clean_price(c, cpn)[0] - 100.0) < 1e-9


def test_pull_to_par():
    mat = BASE + 400
    errs = []
    for k in (60, 30, 10, 1):
        c = build_cashflows(Bond(0.08, 2, "ACT/365F", mat), mat - k)
        errs.append(abs(clean_price(c, 0.04)[0] - 100.0))
    assert errs == sorted(errs, reverse=True) and errs[-1] < 0.1


def test_zero_coupon_closed_form():
    rng = np.random.default_rng(3)
    for _ in range(200):
        s = BASE; m = BASE + int(rng.integers(30, 365 * 20))
        for dc in DCS:
            c = build_cashflows(Bond(0.0, 0, dc, m), s)
            y = float(rng.uniform(-0.01, 0.2))
            tau = c.expo[0] / 2
            assert dirty_price(c, y)[0] == pytest.approx(100 * (1 + y / 2) ** (-2 * tau), rel=1e-13)


def test_reference_parity_1e12():
    rng = np.random.default_rng(4)
    for _ in range(300):
        b, s = random_bond(rng)
        if b.maturity <= s:
            continue
        c = build_cashflows(b, s)
        y = float(rng.uniform(-0.02, 0.3))
        ref = float(reference_dirty_price(c, y))
        assert abs(dirty_price(c, y)[0] - ref) <= 1e-12 * abs(ref)


def test_negative_yield_and_near_zero():
    c = build_cashflows(Bond(0.02, 1, "ACT/365F", BASE + 365 * 5), BASE)
    assert clean_price(c, -0.01)[0] > clean_price(c, 0.0)[0] > clean_price(c, 0.01)[0]
    assert abs(yield_from_dirty(c, dirty_price(c, -0.01)[0]) + 0.01) < 1e-10
    assert abs(yield_from_dirty(c, dirty_price(c, 1e-9)[0]) - 1e-9) < 1e-10


def test_duration_convexity_match_finite_differences():
    c = build_cashflows(Bond(0.06, 2, "30/360US", BASE + 365 * 8 + 17), BASE + 40)
    y, h = 0.05, 1e-5
    p = lambda yy: dirty_price(c, yy)[0]
    d_num = -(p(y + h) - p(y - h)) / (2 * h) / p(y)
    cv_num = (p(y + h) - 2 * p(y) + p(y - h)) / h ** 2 / p(y)
    assert modified_duration(c, y) == pytest.approx(d_num, rel=1e-6)
    assert convexity(c, y) == pytest.approx(cv_num, rel=1e-4)


def test_price_outside_bracket_is_error():
    c = build_cashflows(Bond(0.05, 2, "ACT/365F", BASE + 1000), BASE)
    with pytest.raises(ValueError):
        yield_from_dirty(c, 1e9)
