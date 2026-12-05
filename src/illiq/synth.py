"""Deterministic synthetic market. The model never imports this module.

Writes observations.csv, benchmark_curve.csv, ground_truth.csv.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from .curve import ns_loadings

TENORS = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 30]
START = date(2024, 12, 6)  # a Friday; weekly observation grid
RATINGS = ["AAA", "AA", "A", "BBB", "BB", "B"]


@dataclass(frozen=True)
class SynthParams:
    n_bonds: int = 1500
    n_issuers: int = 220
    n_sectors: int = 8
    n_weeks: int = 104
    stress_weeks: int = 13
    mask_frac: float = 0.15
    mask_start_frac: float = 0.8           # of the non-stress window
    rating_probs: tuple = (0.05, 0.15, 0.30, 0.30, 0.14, 0.06)
    tenor_min: float = 0.25
    tenor_max: float = 17.0
    base_spread: tuple = (25, 50, 90, 150, 320, 520)
    stress_jump: tuple = (40.0, 100.0)
    stress_vol_mult: float = 1.8
    trade_p0: float = 0.02
    trade_p1: float = 0.6


def _curve_true(beta, lam, tau):
    return ns_loadings(tau, lam) @ beta


def generate(seed: int, out_dir: str, p: SynthParams = SynthParams()) -> dict:
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    W, B = p.n_weeks, p.n_bonds
    dates = [START + timedelta(days=7 * k) for k in range(W)]
    dord = np.array([d.toordinal() for d in dates])
    stress0 = W - p.stress_weeks

    # ---- benchmark curve: Nelson-Siegel factors, weekly AR(1)
    lam = 2.0
    mean = np.array([0.050, -0.012, 0.006]); phi = 0.985
    sd = np.array([0.0004, 0.0004, 0.0006])
    beta = np.empty((W, 3)); beta[0] = mean
    for t in range(1, W):
        beta[t] = mean + phi * (beta[t - 1] - mean) + rng.normal(0, sd)
    # ---- credit market factor (bps), stress regime from stress0
    m = np.zeros(W)
    jump = rng.uniform(*p.stress_jump)
    for t in range(1, W):
        vol = 5.0 * (p.stress_vol_mult if t >= stress0 else 1.0)
        m[t] = 0.97 * m[t - 1] + rng.normal(0, vol) + (jump if t == stress0 else 0.0)

    # ---- bonds
    issuer = rng.integers(0, p.n_issuers, size=B)
    issuer_sector = rng.integers(0, p.n_sectors, size=p.n_issuers)
    sector = issuer_sector[issuer]
    issuer_rating = rng.choice(len(p.rating_probs), size=p.n_issuers, p=p.rating_probs) + 1
    rating = np.clip(issuer_rating[issuer] + rng.choice([-1, 0, 0, 0, 1], size=B), 1, len(p.rating_probs))
    logsize = rng.normal(0, 0.9, size=B)
    size = 50.0 * np.exp(logsize)
    liq = 1.0 / (1.0 + np.exp(-(0.9 * logsize + rng.normal(0, 1.0, size=B))))
    issue_date = dord[0] - rng.integers(30, 1500, size=B)
    tenor0 = rng.uniform(p.tenor_min, p.tenor_max, size=B)
    maturity = dord[0] + (tenor0 * 365.25).astype(int)
    eom = rng.random(B) < 0.2
    for i in np.nonzero(eom)[0]:  # month-end maturities
        d = date.fromordinal(int(maturity[i]))
        nm = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
        maturity[i] = (nm - timedelta(days=1)).toordinal()
    freq = rng.choice([0, 1, 2, 4, 12], size=B, p=[0.07, 0.15, 0.68, 0.07, 0.03])
    dc = rng.choice(["ACT/365F", "ACT/360", "30/360US"], size=B)
    callable_ = (rng.random(B) < 0.10).astype(int)
    base = np.array(p.base_spread, dtype=float)
    ncls = len(p.rating_probs)
    base = base if len(base) == ncls else np.interp(np.arange(ncls), np.arange(len(base)), base)
    coupon = np.maximum(0.0, np.round((0.05 + base[rating - 1] / 1e4 + rng.normal(0, 0.003, B)) * 800) / 800)
    coupon[freq == 0] = 0.0
    sec_eff = rng.normal(0, 15, size=p.n_sectors)[sector]
    iss_eff = rng.normal(0, 18, size=p.n_issuers)[issuer] * (0.5 + rating / 6.0)
    beta_r = 0.6 + 0.3 * rating
    illiq = 60.0 * (1.0 - liq) ** 1.5 * (0.5 + rating / 5.0)

    # ---- panel of (week, bond)
    tau = (maturity[None, :] - dord[:, None]) / 365.25                 # W x B
    alive = (tau > 0.02) & (issue_date[None, :] <= dord[:, None])
    ptrade = p.trade_p0 + p.trade_p1 * liq ** 2
    traded = alive & (rng.random((W, B)) < ptrade[None, :])
    masked_bond = rng.random(B) < p.mask_frac
    mask_start = int(p.mask_start_frac * stress0)
    is_masked = traded & masked_bond[None, :] & (np.arange(W)[:, None] >= mask_start)
    observed = traded & ~is_masked

    # liquidity covariates from OBSERVED history strictly before each week
    cs = np.cumsum(np.vstack([np.zeros((1, B)), observed]), axis=0)     # cs[t] = obs count in weeks < t
    cnt90 = np.zeros((W, B)); age = np.full((W, B), np.nan); last = np.full(B, -1)
    for t in range(W):
        cnt90[t] = cs[t] - cs[max(0, t - 13)]
        has = last >= 0
        age[t, has] = (dord[t] - dord[last[has]]).astype(float)
        last = np.where(observed[t], t, last)

    ti, bi = np.nonzero(traded)                                         # date-major order
    tv = tau[ti, bi]
    spread_true = (base[rating[bi] - 1] + (8 + 10 * rating[bi]) * (1 - np.exp(-tv / 4.0))
                   + sec_eff[bi] + iss_eff[bi] + illiq[bi] + beta_r[bi] * m[ti])
    scale = (3 + 20 * (1 - liq[bi]) + 1.2 * tv + 4 * rating[bi]) * np.where(ti >= stress0, p.stress_vol_mult, 1.0)
    noise = scale * rng.standard_t(5, size=len(ti)) / np.sqrt(5 / 3)
    cy = np.empty(len(ti))
    for t in np.unique(ti):
        sel = ti == t
        cy[sel] = _curve_true(beta[t], lam, tv[sel])
    y = cy + (spread_true + noise) / 1e4
    masked_row = is_masked[ti, bi]

    obs_path = os.path.join(out_dir, "observations.csv")
    with open(obs_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "issuer_id", "sector", "rating", "coupon_rate", "frequency", "day_count",
                    "issue_date", "maturity_date", "issue_size", "callable", "obs_date", "traded_yield",
                    "last_trade_age_days", "trade_count_90d"])
        for k in range(len(ti)):
            b, t = bi[k], ti[k]
            a = age[t, b]
            w.writerow([f"B{b:05d}", f"ISS{issuer[b]:04d}", f"SEC{sector[b]}", RATINGS[min(rating[b], 6) - 1],
                        f"{coupon[b]:.5f}", int(freq[b]), dc[b],
                        date.fromordinal(int(issue_date[b])).isoformat(),
                        date.fromordinal(int(maturity[b])).isoformat(), f"{size[b]:.3f}", int(callable_[b]),
                        dates[t].isoformat(), "" if masked_row[k] else f"{y[k]:.8f}",
                        "" if np.isnan(a) else f"{a:.0f}", int(cnt90[t, b])])
    curve_path = os.path.join(out_dir, "benchmark_curve.csv")
    with open(curve_path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["obs_date", "tenor_years", "yield"])
        for t in range(W):
            for tn in TENORS:
                w.writerow([dates[t].isoformat(), tn,
                            f"{_curve_true(beta[t], lam, np.array([tn]))[0] + rng.normal(0, 1e-4):.8f}"])
    truth_path = os.path.join(out_dir, "ground_truth.csv")
    with open(truth_path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["bond_id", "obs_date", "true_yield"])
        for k in np.nonzero(masked_row)[0]:
            w.writerow([f"B{bi[k]:05d}", dates[ti[k]].isoformat(), f"{y[k]:.8f}"])
    return {"observations": obs_path, "curve": curve_path, "truth": truth_path,
            "rows": int(len(ti)), "masked": int(masked_row.sum())}


def params_for(n_bonds: int) -> SynthParams:
    """Default market scaled to n_bonds (issuer count fixed at the default for the default size)."""
    if n_bonds == SynthParams().n_bonds:
        return SynthParams()
    from dataclasses import replace
    return replace(SynthParams(), n_bonds=n_bonds, n_issuers=max(50, n_bonds // 7))
