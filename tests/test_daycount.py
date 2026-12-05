from datetime import date

import pytest

from illiq.daycount import day_count_days, days_30_360_us, year_fraction

o = lambda y, m, d: date(y, m, d).toordinal()


def test_act_conventions():
    assert year_fraction("ACT/365F", o(2025, 1, 1), o(2026, 1, 1)) == 1.0
    assert year_fraction("ACT/360", o(2025, 1, 1), o(2026, 1, 1)) == pytest.approx(365 / 360)
    # leap year: 2024-02-28 -> 2024-03-01 spans the 29th
    assert day_count_days("ACT/365F", o(2024, 2, 28), o(2024, 3, 1)) == 2
    assert day_count_days("ACT/365F", o(2023, 2, 28), o(2023, 3, 1)) == 1
    assert year_fraction("ACT/365F", o(2024, 1, 1), o(2025, 1, 1)) == pytest.approx(366 / 365)  # Act/365F, not Act/Act


@pytest.mark.parametrize("d1,d2,exp", [
    ((2024, 1, 31), (2024, 3, 31), 60),       # D1=31->30, D2=31 & D1>=30 -> 30
    ((2023, 2, 28), (2023, 3, 31), 30),       # d1 last day of Feb -> D1=30; D2 -> 30
    ((2023, 2, 28), (2024, 2, 29), 360),      # both last day of Feb
    ((2024, 2, 29), (2024, 2, 29), 0),
    ((2023, 12, 30), (2024, 1, 31), 30),      # D1=30, D2=31 -> 30
    ((2023, 12, 15), (2024, 1, 31), 46),      # D1<30 so D2 stays 31
    ((2024, 5, 31), (2024, 6, 30), 30),    # one month; (an earlier draft of this test wrongly expected 0)
    ((2024, 1, 1), (2025, 1, 1), 360),
])
def test_30_360_us(d1, d2, exp):
    assert days_30_360_us(o(*d1), o(*d2)) == exp


def test_unsupported():
    with pytest.raises(ValueError):
        day_count_days("ACT/ACT", 1, 2)
