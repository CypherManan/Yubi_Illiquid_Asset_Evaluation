from datetime import date

import numpy as np
import pytest

from illiq.cashflows import Bond, build_cashflows, coupon_dates_desc

o = lambda y, m, d: date(y, m, d).toordinal()


def test_month_end_rule():
    ds = coupon_dates_desc(o(2030, 6, 30), 2, o(2026, 1, 15))
    assert [date.fromordinal(x) for x in ds[:3]] == [date(2030, 6, 30), date(2029, 12, 31), date(2029, 6, 30)]
    assert date.fromordinal(ds[-1]) == date(2025, 12, 31) and ds[-1] <= o(2026, 1, 15) < ds[-2]


def test_non_eom_no_drift():
    ds = coupon_dates_desc(o(2030, 3, 15), 12, o(2029, 6, 1))   # monthly, anchored day-15
    assert all(date.fromordinal(x).day == 15 for x in ds)


def test_leap_day_maturity():
    ds = coupon_dates_desc(o(2028, 2, 29), 1, o(2025, 1, 1))
    assert [date.fromordinal(x) for x in ds[:3]] == [date(2028, 2, 29), date(2027, 2, 28), date(2026, 2, 28)]


@pytest.mark.parametrize("dc", ["ACT/365F", "ACT/360", "30/360US"])
@pytest.mark.parametrize("freq", [1, 2, 4, 12])
def test_accrued_bounds_and_zero_on_coupon_date(dc, freq):
    mat = o(2031, 8, 31)
    for settle in range(o(2026, 1, 1), o(2026, 1, 1) + 400, 7):
        c = build_cashflows(Bond(0.06, freq, dc, mat), settle)
        assert 0.0 <= c.accrued <= 100 * 0.06 / freq + 1e-12
    dates = coupon_dates_desc(mat, freq, o(2026, 1, 1))
    on = build_cashflows(Bond(0.06, freq, dc, mat), dates[-1])
    assert on.accrued == 0.0 and on.expo[0] == 1.0


def test_final_cashflow_and_counts():
    c = build_cashflows(Bond(0.05, 2, "30/360US", o(2028, 6, 30)), o(2026, 6, 30))
    assert len(c.cf) == 4 and c.cf[-1] == pytest.approx(102.5) and c.cf[0] == pytest.approx(2.5)


def test_zero_coupon_single_flow():
    c = build_cashflows(Bond(0.0, 0, "ACT/365F", o(2030, 1, 1)), o(2026, 1, 1))
    assert len(c.cf) == 1 and c.cf[0] == 100.0 and c.accrued == 0.0


def test_matures_on_or_before_settlement_rejected():
    with pytest.raises(ValueError):
        build_cashflows(Bond(0.05, 2, "ACT/365F", o(2026, 1, 1)), o(2026, 1, 1))
    with pytest.raises(ValueError):
        build_cashflows(Bond(0.05, 2, "ACT/365F", o(2025, 1, 1)), o(2026, 1, 1))


def test_one_day_and_fifty_year():
    c1 = build_cashflows(Bond(0.05, 2, "ACT/360", o(2026, 1, 2)), o(2026, 1, 1))
    assert len(c1.cf) == 1 and 0 < c1.expo[0] < 0.02
    c50 = build_cashflows(Bond(0.05, 2, "ACT/365F", o(2076, 6, 30)), o(2026, 1, 1))
    assert len(c50.cf) == 101 and np.allclose(np.diff(c50.expo), 1.0, atol=1e-12)


def test_unsupported_frequency():
    with pytest.raises(ValueError):
        build_cashflows(Bond(0.05, 3, "ACT/365F", o(2030, 1, 1)), o(2026, 1, 1))
