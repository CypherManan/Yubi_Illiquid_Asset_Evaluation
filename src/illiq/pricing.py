"""Price <-> yield, duration, convexity. float64, deterministic."""
from __future__ import annotations

from decimal import Decimal, getcontext

import numpy as np

from .cashflows import Cashflows

Y_MIN, Y_MAX = -0.5, 10.0   # solver / reporting bracket (yield as decimal)


def dirty_price(c: Cashflows, y) -> np.ndarray:
    """Dirty price at yield(s) y (array-like). Strictly decreasing in y."""
    y = np.atleast_1d(np.asarray(y, dtype=float))
    base = 1.0 + y / c.comp_freq
    return (c.cf[None, :] * base[:, None] ** (-c.expo[None, :])).sum(axis=1)


def clean_price(c: Cashflows, y) -> np.ndarray:
    return dirty_price(c, y) - c.accrued


def _derivs(c: Cashflows, y: float):
    f = c.comp_freq
    base = 1.0 + y / f
    t = c.cf * base ** (-c.expo)
    p = t.sum()
    dp = (-c.expo / (f * base) * t).sum()
    d2p = (c.expo * (c.expo + 1.0) / (f * f * base * base) * t).sum()
    return p, dp, d2p


def modified_duration(c: Cashflows, y: float) -> float:
    p, dp, _ = _derivs(c, y)
    return -dp / p


def convexity(c: Cashflows, y: float) -> float:
    p, _, d2p = _derivs(c, y)
    return d2p / p


def yield_from_dirty(c: Cashflows, target: float, tol: float = 1e-12,
                     max_iter: int = 100) -> float:
    """Newton with analytic derivative, safeguarded by bisection on [Y_MIN, Y_MAX]."""
    lo, hi = Y_MIN, Y_MAX
    if not (dirty_price(c, hi)[0] <= target <= dirty_price(c, lo)[0]):
        raise ValueError("price outside solvable yield bracket")
    y = min(max(0.05, lo + 1e-9), hi - 1e-9)
    for _ in range(max_iter):
        p, dp, _ = _derivs(c, y)
        err = p - target
        if abs(err) < tol * c.face:
            return y
        if err > 0:
            lo = y      # price too high -> yield too low
        else:
            hi = y
        y_new = y - err / dp if dp != 0 and np.isfinite(dp) else np.nan
        if not np.isfinite(y_new) or not (lo < y_new < hi):
            y_new = 0.5 * (lo + hi)
        y = y_new
    return y


def reference_dirty_price(c: Cashflows, y: float) -> Decimal:
    """Slow independent reference using 60-digit decimal arithmetic."""
    getcontext().prec = 60
    base = Decimal(1) + Decimal(y) / Decimal(c.comp_freq)
    total = Decimal(0)
    for cf, e in zip(c.cf, c.expo):
        total += Decimal(float(cf)) * base ** (-Decimal(float(e)))
    return total
