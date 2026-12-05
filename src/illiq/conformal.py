"""Normalised split conformal, Mondrian cells, Adaptive Conformal Inference."""
from __future__ import annotations

import math

import numpy as np


def conformal_rank(n: int, alpha: float) -> int:
    """k = ceil((n+1)(1-alpha)); rounded to kill float noise (e.g. 20*0.95)."""
    return math.ceil(round((n + 1) * (1.0 - alpha), 9))


def conformal_quantile(sorted_scores: np.ndarray, alpha: float) -> float:
    n = len(sorted_scores)
    k = conformal_rank(n, alpha)
    if n == 0 or k > n:
        return math.inf          # explicit: cannot certify this level
    return float(sorted_scores[max(k, 1) - 1])


class MondrianCalibrator:
    """Per-cell score vectors; cell = liq_tercile*3 + rating_bucket (or 0 if not Mondrian).

    Fallback chain for small cells: cell -> rating-bucket marginal -> global.
    """

    def __init__(self, n_min: int = 50):
        self.n_min = n_min

    def fit(self, scores: np.ndarray, cell: np.ndarray, rb: np.ndarray):
        self.glob = np.sort(scores)
        self.rb_scores = {int(g): np.sort(scores[rb == g]) for g in np.unique(rb)}
        self.cell_scores = {int(c): np.sort(scores[cell == c]) for c in np.unique(cell)}
        self.cell_rb = {int(c): int(rb[cell == c][0]) for c in np.unique(cell)}
        self.n_cell = {c: len(v) for c, v in self.cell_scores.items()}
        return self

    def _vec(self, c: int) -> np.ndarray:
        v = self.cell_scores.get(c)
        if v is not None and len(v) >= self.n_min:
            return v
        rbv = self.rb_scores.get(self.cell_rb.get(c, -1))
        if rbv is not None and len(rbv) >= self.n_min:
            return rbv
        return self.glob

    def quantile(self, alpha, cell: np.ndarray) -> np.ndarray:
        """alpha scalar or per-row array; returns q per row (may be inf)."""
        cell = np.asarray(cell, dtype=int)
        alpha = np.broadcast_to(np.asarray(alpha, dtype=float), cell.shape)
        out = np.empty(len(cell))
        for c in np.unique(cell):
            m = cell == c
            vec = self._vec(int(c))
            for a in np.unique(alpha[m]):
                mm = m & (alpha == a)
                out[mm] = conformal_quantile(vec, float(a))
        return out


def aci_run(cal: MondrianCalibrator, cell: np.ndarray, e: np.ndarray, batch: np.ndarray,
            alpha: float, gamma: float, a_min: float = -1.0, a_max: float = 0.5,
            feedback: np.ndarray | None = None):
    """Adaptive Conformal Inference over batches in chronological order.

    e: realised normalised scores |s - s_hat| / sigma (only read where feedback is True).
    Returns (q_used per row, alpha_path per batch). Labels of a batch are revealed
    only after the batch is priced.
    """
    cell = np.asarray(cell); batch = np.asarray(batch)
    fb = np.ones(len(e), bool) if feedback is None else feedback
    q = np.empty(len(e)); a_t = alpha; path = []
    for b in np.unique(batch):
        m = batch == b
        q[m] = cal.quantile(a_t, cell[m])
        path.append(a_t)
        f = m & fb
        if f.any():
            err = float(np.mean(e[f] > q[f]))
            a_t = min(max(a_t + gamma * (alpha - err), a_min), a_max)
    return q, np.array(path)
