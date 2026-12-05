"""Heteroskedastic scale model sigma(x): ridge on log|out-of-fold residual|."""
from __future__ import annotations

import numpy as np

from .model import Ridge

EPS_BPS = 0.5


class ScaleModel:
    def __init__(self, lam: float, floor_bps: float):
        self.lam, self.floor = lam, floor_bps

    def fit(self, Xs: np.ndarray, resid: np.ndarray):
        z = np.log(np.abs(resid) + EPS_BPS)
        self.ridge = Ridge(self.lam).fit(Xs, z)
        fit = np.exp(self.ridge.predict(Xs))
        self.c = float(np.median((np.abs(resid) + EPS_BPS) / fit))  # median-correction constant
        return self

    def predict(self, Xs: np.ndarray) -> np.ndarray:
        return np.maximum(np.exp(self.ridge.predict(Xs)) * self.c, self.floor)
