"""Calibration and accuracy metrics (definitions in blueprint section 5.2)."""
from __future__ import annotations

import numpy as np


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def picp(lo, hi, y) -> float:
    return float(np.mean((lo <= y) & (y <= hi))) if len(y) else float("nan")


def mpiw(lo, hi) -> float:
    w = hi - lo
    return float(np.mean(w[np.isfinite(w)])) if np.isfinite(w).any() else float("inf")


def interval_score(lo, hi, y, alpha) -> float:
    sc = (hi - lo) + np.where(y < lo, (2 / alpha) * (lo - y), 0.0) + np.where(y > hi, (2 / alpha) * (y - hi), 0.0)
    sc = sc[np.isfinite(sc)]
    return float(np.mean(sc)) if len(sc) else float("inf")


def pinball(q, y, tau) -> float:
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def interval_metrics(lo, hi, y, level) -> dict:
    alpha = 1 - level
    k = int(((lo <= y) & (y <= hi)).sum()); n = len(y)
    w = wilson(k, n)
    fin = np.isfinite(lo) & np.isfinite(hi)
    return {"n": n, "frac_infinite": float(np.mean(~(np.isfinite(lo) & np.isfinite(hi)))) if n else 0.0, "picp": k / n if n else float("nan"), "wilson95": [w[0], w[1]],
            "mpiw": mpiw(lo, hi), "interval_score": interval_score(lo, hi, y, alpha),
            "pinball": (pinball(lo[fin], y[fin], alpha / 2) + pinball(hi[fin], y[fin], 1 - alpha / 2)) / 2
            if fin.any() else float("nan")}


def point_metrics(pred, y) -> dict:
    e = pred - y
    return {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "median_ae": float(np.median(np.abs(e))), "bias": float(np.mean(e))}


def segment_coverage(lo, hi, y, cell, n_min=100) -> dict:
    out = {}
    for c in np.unique(cell):
        m = cell == c
        if m.sum() >= n_min:
            out[int(c)] = {"n": int(m.sum()), "picp": picp(lo[m], hi[m], y[m])}
    return out


def worst_cell_gap(seg: dict, level: float) -> float:
    return max((abs(v["picp"] - level) for v in seg.values()), default=float("nan"))
