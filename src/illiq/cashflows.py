"""Coupon schedules and cash-flow vectors.

Pricing uses the street (ISMA-style) periodic-compounding convention:
exponent of the k-th remaining coupon is  w + k  (in coupon periods), where
w = 1 - AI_fraction is the fraction of the current period still to run.
This makes clean price exactly par when coupon == yield on a coupon date,
for every day-count convention.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date

import numpy as np

from .daycount import day_count_days, year_fraction

FACE = 100.0
ZERO_COMP_FREQ = 2  # zero-coupon bonds compound semiannually


@dataclass(frozen=True)
class Bond:
    coupon: float
    freq: int
    day_count: str
    maturity: int  # ordinal
    face: float = FACE


@dataclass(frozen=True)
class Cashflows:
    cf: np.ndarray        # remaining cash flows (strictly after settlement)
    expo: np.ndarray      # exponent in compounding periods
    comp_freq: int
    accrued: float
    face: float
    years_to_maturity: float


def _is_month_end(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(anchor: date, k: int, eom: bool) -> int:
    """Ordinal of `anchor` shifted by k months. Anchored (no day drift)."""
    idx = anchor.year * 12 + (anchor.month - 1) + k
    y, m = divmod(idx, 12)
    m += 1
    last = calendar.monthrange(y, m)[1]
    day = last if eom else min(anchor.day, last)
    return date(y, m, day).toordinal()


def coupon_dates_desc(maturity: int, freq: int, settle: int) -> list[int]:
    """Coupon dates from maturity backwards, stopping at the first date <= settle."""
    anchor = date.fromordinal(maturity)
    eom = _is_month_end(anchor)
    step = 12 // freq
    out, k = [], 0
    while True:
        d = add_months(anchor, -k * step, eom)
        out.append(d)
        if d <= settle:
            return out
        k += 1


def build_cashflows(bond: Bond, settle: int) -> Cashflows:
    if bond.maturity <= settle:
        raise ValueError("bond matures on or before settlement")
    ytm = (bond.maturity - settle) / 365.25
    if bond.freq == 0:
        tau = year_fraction(bond.day_count, settle, bond.maturity)
        return Cashflows(np.array([bond.face]), np.array([ZERO_COMP_FREQ * tau]),
                         ZERO_COMP_FREQ, 0.0, bond.face, ytm)
    if bond.freq not in (1, 2, 4, 12):
        raise ValueError(f"unsupported frequency {bond.freq}")
    dates = coupon_dates_desc(bond.maturity, bond.freq, settle)
    prev, future = dates[-1], dates[:-1][::-1]   # ascending future dates
    nxt = future[0]
    period = day_count_days(bond.day_count, prev, nxt)
    frac = day_count_days(bond.day_count, prev, settle) / period
    frac = min(max(frac, 0.0), 1.0)
    w = 1.0 - frac
    c = bond.coupon * bond.face / bond.freq
    cf = np.full(len(future), c)
    cf[-1] += bond.face
    expo = w + np.arange(len(future), dtype=float)
    return Cashflows(cf, expo, bond.freq, c * frac, bond.face, ytm)
