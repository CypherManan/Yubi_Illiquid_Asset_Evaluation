"""Nelson-Siegel curve per date: grid over lambda, closed-form OLS for betas."""
from __future__ import annotations

import numpy as np

LAMBDAS = np.geomspace(0.3, 10.0, 40)
MIN_POINTS = 4


def ns_loadings(tau: np.ndarray, lam: float) -> np.ndarray:
    tau = np.maximum(np.asarray(tau, dtype=float), 1e-6)
    x = tau / lam
    l1 = (1.0 - np.exp(-x)) / x
    l2 = l1 - np.exp(-x)
    return np.column_stack([np.ones_like(tau), l1, l2])


def fit_ns(tenors: np.ndarray, yields: np.ndarray):
    best = None
    for lam in LAMBDAS:
        A = ns_loadings(tenors, lam)
        beta, *_ = np.linalg.lstsq(A, yields, rcond=None)
        sse = float(((A @ beta - yields) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, lam, beta)
    return best[1], best[2]


class CurveSet:
    """Fitted curves for every benchmark date; carries last curve forward if stale."""

    def __init__(self, points: dict):
        self.dates, self.params = [], []
        prev = None
        for d in sorted(points):
            ten, yl = points[d]
            if len(ten) >= MIN_POINTS:
                prev = fit_ns(ten, yl)
                self.dates.append(d); self.params.append((prev, False))
        if not self.dates:
            raise ValueError("no date has enough benchmark points")
        self.dates = np.array(self.dates)

    def _params_for(self, d: int):
        i = int(np.searchsorted(self.dates, d, side="right")) - 1
        if i < 0:
            i = 0  # before first curve: use first (flagged stale)
        stale = self.dates[i] != d
        return self.params[i][0], stale

    def at(self, obs_dates: np.ndarray, tau: np.ndarray):
        """Curve yield at (date, tenor); returns (yield, stale_mask)."""
        out = np.empty(len(obs_dates)); stale = np.zeros(len(obs_dates), dtype=bool)
        for d in np.unique(obs_dates):
            m = obs_dates == d
            (lam, beta), st = self._params_for(int(d))
            out[m] = ns_loadings(tau[m], lam) @ beta
            stale[m] = st
        return out, stale
