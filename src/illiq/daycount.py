"""Day-count conventions on integer ordinal days (datetime.date.toordinal)."""
from __future__ import annotations

import calendar
from datetime import date

CONVENTIONS = ("ACT/365F", "ACT/360", "30/360US")


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def days_30_360_us(o1: int, o2: int) -> int:
    """30/360 US (NASD) rule including the end-of-February adjustments."""
    d1, d2 = date.fromordinal(o1), date.fromordinal(o2)
    D1, D2 = d1.day, d2.day
    if _is_last_day_of_feb(d1) and _is_last_day_of_feb(d2):
        D2 = 30
    if _is_last_day_of_feb(d1):
        D1 = 30
    if D2 == 31 and D1 >= 30:
        D2 = 30
    if D1 == 31:
        D1 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (D2 - D1)


def day_count_days(conv: str, o1: int, o2: int) -> float:
    """Numerator of the convention (used for period fractions)."""
    if conv == "30/360US":
        return float(days_30_360_us(o1, o2))
    if conv in ("ACT/365F", "ACT/360"):
        return float(o2 - o1)
    raise ValueError(f"unsupported day count {conv!r}")


def year_fraction(conv: str, o1: int, o2: int) -> float:
    n = day_count_days(conv, o1, o2)
    if conv == "ACT/365F":
        return n / 365.0
    return n / 360.0
