"""Fit / calibrate / predict orchestration and the experiment driver."""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass

import numpy as np

from . import metrics as mt
from .cashflows import Bond, build_cashflows
from .conformal import MondrianCalibrator, aci_run
from .config import Config
from .curve import CurveSet
from .features import DESIGN_NAMES, Dataset, Encoders, fit_encoders, make_dataset, prepare, sub_comps
from .model import SpreadModel, Standardizer
from .pricing import Y_MAX, Y_MIN, dirty_price
from .schema import FLAG_BIT, Table, parse_date
from .sigma import ScaleModel


# log_anchor is collinear with the cross-sectional rating level and would damp 1:1 pass-through of market moves
# (found via out-of-sample test); it only informs the scale model.
POINT_COLS = [i for i, n in enumerate(DESIGN_NAMES) if n != "log_anchor"]


class InsufficientCalibration(RuntimeError):
    """Exit code 3."""


@dataclass
class Intervals:
    point: np.ndarray
    sigma: np.ndarray
    cell: np.ndarray
    mass: np.ndarray
    neff: np.ndarray
    lo: dict
    hi: dict
    q: dict
    flags: np.ndarray


class Valuer:
    def __init__(self, cfg: Config, use_kernel: bool = True, mondrian: bool = True):
        self.cfg, self.use_kernel, self.mondrian = cfg, use_kernel, mondrian

    # ------------------------------------------------------------ fit
    def fit(self, tr: Dataset, enc: Encoders) -> "Valuer":
        c = self.cfg
        self.enc = enc
        m = np.isfinite(tr.s) & np.isfinite(tr.anchor)         # rows with no comparables carry no deviation target
        self.anchor_fb = float(np.mean(tr.s[m] if m.any() else [0.0]))
        X, M, sec, y = tr.X[m], tr.M[m], tr.sec[m], tr.s[m] - tr.anchor[m]   # deviation from anchor
        import time
        t0 = time.perf_counter()
        self.model = SpreadModel(c.model, self.use_kernel, c.seed).fit(X[:, POINT_COLS], M, sec, y)
        t1 = time.perf_counter()
        oof = self.model.oof_residuals(X[:, POINT_COLS], M, sec, y, tr.tbl["obs_date"][m])
        self.oof_std = float(oof.std())
        self.stage_s = {"ridge_kernel_tune_s": t1 - t0, "oof_s": time.perf_counter() - t1}
        self.sxs = Standardizer().fit(X)
        self.scale = ScaleModel(c.model.sigma_lambda, c.model.sigma_min_bps).fit(self.sxs.transform(X), oof)
        return self

    def cells(self, ds: Dataset) -> np.ndarray:
        if not self.mondrian:
            return np.zeros(len(ds), dtype=int)
        c1, c2 = self.enc.liq_cuts
        tercile = (ds.liq > c1).astype(int) + (ds.liq > c2).astype(int)
        return tercile * 3 + ds.rb

    def segment_cells(self, ds: Dataset) -> np.ndarray:
        """Fixed liquidity-tercile x rating-bucket definition used for REPORTING, whatever the variant."""
        c1, c2 = self.enc.liq_cuts
        return ((ds.liq > c1).astype(int) + (ds.liq > c2).astype(int)) * 3 + ds.rb

    def _rb(self, ds):
        return ds.rb if self.mondrian else np.zeros(len(ds), dtype=int)

    def point(self, ds: Dataset):
        pr = self.model.predict(ds.X[:, POINT_COLS], ds.M, ds.sec)
        anc = np.where(np.isfinite(ds.anchor), ds.anchor, self.anchor_fb)
        pr.point = pr.point + anc; pr.ridge = pr.ridge + anc
        return pr, self.scale.predict(self.sxs.transform(ds.X))

    # ------------------------------------------------------------ calibrate
    def calibrate(self, ds: Dataset) -> "Valuer":
        m = np.isfinite(ds.s)
        if m.sum() < 1:
            raise InsufficientCalibration("no labelled calibration rows")
        sub = ds.take(np.nonzero(m)[0])
        pr, sig = self.point(sub)
        e = np.abs(sub.s - pr.point) / sig
        self.cal = MondrianCalibrator(self.cfg.conformal.n_min_cell).fit(e, self.cells(sub), self._rb(sub))
        self.n_calib = int(m.sum())
        return self

    def scores(self, ds: Dataset, s_true: np.ndarray):
        pr, sig = self.point(ds)
        return np.abs(s_true - pr.point) / sig

    # ------------------------------------------------------------ predict
    def predict_spread(self, ds: Dataset, levels=None, q_override: dict | None = None) -> Intervals:
        levels = tuple(self.cfg.conformal.levels if levels is None else levels)
        pr, sig = self.point(ds)
        cell = self.cells(ds)
        # temporarily align rating-bucket fallback with the cell definition
        q = {}
        for L in levels:
            q[L] = q_override[L] if q_override and L in q_override else self.cal.quantile(1 - L, cell)
        ordered = sorted(levels)           # nesting by construction (also under ACI)
        run = np.zeros(len(ds))
        for L in ordered:
            run = np.maximum(run, q[L]); q[L] = run.copy()
        lo = {L: pr.point - q[L] * sig for L in levels}
        hi = {L: pr.point + q[L] * sig for L in levels}
        return Intervals(pr.point, sig, cell, pr.mass, pr.neff, lo, hi, q, self._flags(ds, pr, q))

    def _flags(self, ds: Dataset, pr, q) -> np.ndarray:
        f = ds.tbl["flags"].copy()
        f[pr.mass < self.cfg.model.sparse_mass] |= FLAG_BIT["SPARSE_COMPARABLES"]
        f[~np.isfinite(ds.anchor)] |= FLAG_BIT["SPARSE_COMPARABLES"]
        out = ((ds.watch < self.enc.lo) | (ds.watch > self.enc.hi) | ~np.isfinite(ds.watch)).any(1)
        out |= ~np.isfinite(ds.tbl["rating_ord"]) | (ds.sec < 0)
        f[out] |= FLAG_BIT["EXTRAPOLATION"]
        f[ds.curve_stale] |= FLAG_BIT["CURVE_STALE"]
        f[ds.tbl["callable"] == 1] |= FLAG_BIT["CALLABLE_UNMODELED"]
        for L in q:
            f[~np.isfinite(q[L])] |= FLAG_BIT["INSUFFICIENT_CALIB"]
        return f


# ---------------------------------------------------------------- price map
def _clip_y(y):
    return np.where(np.isfinite(y), np.clip(y, Y_MIN, Y_MAX), y)


def price_rows(ds: Dataset, iv: Intervals, levels, truth_y: np.ndarray | None = None) -> dict:
    """Spread -> yield -> price via exact cash-flow math (price strictly decreasing in yield)."""
    n, L = len(ds), len(levels)
    t = ds.tbl
    out = {k: np.full(n, np.nan) for k in ("dirty", "clean", "yield", "ai", "dur", "clean_true")}
    out["y_lo"] = {l: np.full(n, np.nan) for l in levels}; out["y_hi"] = {l: np.full(n, np.nan) for l in levels}
    out["p_lo"] = {l: np.full(n, np.nan) for l in levels}; out["p_hi"] = {l: np.full(n, np.nan) for l in levels}
    y_pt = _clip_y(ds.curve_y + iv.point / 1e4)
    for l in levels:
        out["y_lo"][l] = _clip_y(ds.curve_y + iv.lo[l] / 1e4)
        out["y_hi"][l] = _clip_y(ds.curve_y + iv.hi[l] / 1e4)
    out["yield"] = y_pt
    for i in range(n):
        cf = build_cashflows(Bond(float(t["coupon"][i]), int(t["freq"][i]), str(t["dc"][i]),
                                  int(t["maturity"][i])), int(t["obs_date"][i]))
        ys = [y_pt[i]] + [out["y_hi"][l][i] for l in levels] + [out["y_lo"][l][i] for l in levels]
        if truth_y is not None and np.isfinite(truth_y[i]):
            ys.append(truth_y[i])
        ys = np.array(ys, dtype=float)
        fin = np.isfinite(ys)
        pr = np.empty(len(ys))
        pr[fin] = dirty_price(cf, ys[fin]) - cf.accrued
        out["ai"][i] = cf.accrued
        out["clean"][i] = pr[0]; out["dirty"][i] = pr[0] + cf.accrued
        for j, l in enumerate(levels):
            ph, pl = pr[1 + j], pr[1 + L + j]           # price at y_hi (low price), at y_lo (high price)
            out["p_lo"][l][i] = ph if np.isfinite(ys[1 + j]) else 0.0
            out["p_hi"][l][i] = pl if np.isfinite(ys[1 + L + j]) else math.inf
        if truth_y is not None and np.isfinite(truth_y[i]):
            out["clean_true"][i] = pr[-1]
    return out


# ---------------------------------------------------------------- splits / truth
def split_indices(tbl: Table, d) -> dict:
    od = tbl["obs_date"]
    dates = np.unique(od)
    stress_dates = dates[dates > dates[-1] - d.stress_days] if d.stress_days > 0 else dates[:0]
    rest = dates[~np.isin(dates, stress_dates)]
    n = len(rest)
    a, b = int(d.train_frac * n), int((d.train_frac + d.calib_frac) * n)
    pick = lambda ds_: np.nonzero(np.isin(od, ds_))[0]
    return {"train": pick(rest[:a]), "calib": pick(rest[a:b]), "test": pick(rest[b:]), "stress": pick(stress_dates)}


def load_truth(path: str) -> dict:
    with open(path, newline="") as fh:
        return {(r["bond_id"], parse_date(r["obs_date"])): float(r["true_yield"]) for r in csv.DictReader(fh)}


def truth_vector(tbl: Table, truth: dict | None) -> np.ndarray:
    y = tbl["y"].copy()
    if truth:
        for i in np.nonzero(~np.isfinite(y))[0]:
            y[i] = truth.get((tbl["bond_id"][i], int(tbl["obs_date"][i])), np.nan)
    return y


# ---------------------------------------------------------------- experiment
def regime_flags(err: np.ndarray, fb: np.ndarray, batch: np.ndarray, window: int, tol: float, level: float):
    """REGIME_SHIFT: rolling coverage of the last `window` labelled points deviates > tol from nominal."""
    flag = np.zeros(len(err), bool)
    lab_err = []
    for b in np.unique(batch):
        m = batch == b
        if len(lab_err) >= 50:
            cov = 1 - float(np.mean(lab_err[-window:]))
            flag[m] = abs(cov - level) > tol
        lab_err.extend(err[m & fb].tolist())
    return flag


def build_everything(tbl: Table, curves: CurveSet, cfg: Config, truth_y: np.ndarray | None,
                     use_kernel=True, mondrian=True, timings: dict | None = None, split: dict | None = None):
    import time
    T = timings if timings is not None else {}
    t0 = time.perf_counter()
    prep = prepare(tbl, curves, cfg.data)
    T["features_s"] = time.perf_counter() - t0
    sp = split if split is not None else split_indices(tbl, cfg.data)
    tr_idx = sp["train"][np.isfinite(prep.s[sp["train"]])]
    enc = fit_encoders(tbl.take(tr_idx), sub_comps(prep.comps, tr_idx))
    ds, names = make_dataset(tbl, prep, enc)
    tr = ds.take(tr_idx)
    ca_idx = sp["calib"][np.isfinite(ds.s[sp["calib"]])]
    t0 = time.perf_counter()
    v = Valuer(cfg, use_kernel, mondrian).fit(tr, enc)
    T["fit_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    v.calibrate(ds.take(ca_idx))
    T["calibrate_s"] = time.perf_counter() - t0
    return {"v": v, "ds": ds, "enc": enc, "split": sp, "names": names, "prep": prep, "train_idx": tr_idx,
            "calib_idx": ca_idx, "timings": T}


def evaluate_experiment(B: dict, cfg: Config, truth_y: np.ndarray, with_aci: bool = True) -> dict:
    """Evaluate TEST and STRESS windows (static + ACI) from a built experiment."""
    v, ds, sp = B["v"], B["ds"], B["split"]
    levels = cfg.conformal.levels
    s_true_all = (truth_y - ds.curve_y) * 1e4
    res = {"windows": {}}
    stream_idx = np.concatenate([sp["test"], sp["stress"]])
    stream_idx = stream_idx[np.isfinite(s_true_all[stream_idx])]
    dst = ds.take(stream_idx)
    s_true = s_true_all[stream_idx]
    iv_static = v.predict_spread(dst, levels)
    e = np.abs(s_true - iv_static.point) / iv_static.sigma
    fb = np.isfinite(dst.s)
    batch = dst.tbl["obs_date"]
    q_aci = {}
    for L in levels:
        q_aci[L], _ = aci_run(v.cal, iv_static.cell, e, batch, 1 - L, cfg.conformal.aci_gamma,
                              cfg.conformal.aci_alpha_min, cfg.conformal.aci_alpha_max, fb)
    iv_aci = v.predict_spread(dst, levels, q_override=q_aci)
    seg_cell = v.segment_cells(dst)
    in_stress = np.isin(stream_idx, sp["stress"])
    in_test = ~in_stress
    L90 = 0.90 if 0.90 in levels else levels[len(levels) // 2]
    err90 = ~((iv_static.lo[L90] <= s_true) & (s_true <= iv_static.hi[L90]))
    rflag = regime_flags(err90, fb, batch, cfg.conformal.regime_window, cfg.conformal.regime_tol, L90)

    def window(name, m, iv):
        r = {"n": int(m.sum()), "n_masked": int((m & ~fb).sum()), "levels": {}}
        y = s_true[m]
        for L in levels:
            lo, hi = iv.lo[L][m], iv.hi[L][m]
            d = mt.interval_metrics(lo, hi, y, L)
            seg = mt.segment_coverage(lo, hi, y, seg_cell[m])
            d["worst_cell_gap"] = mt.worst_cell_gap(seg, L); d["cells"] = seg
            mm = ~fb[m]
            if mm.sum() >= 30:
                d["picp_masked_only"] = mt.picp(lo[mm], hi[mm], y[mm])
            r["levels"][L] = d
        r["calibration_error"] = max(abs(r["levels"][L]["picp"] - L) for L in levels)
        r["point"] = mt.point_metrics(iv.point[m], y)
        return r

    for name, m in (("test", in_test), ("stress", in_stress)):
        res["windows"][name] = {"static": window(name, m, iv_static), "aci": window(name, m, iv_aci)}
    res["stream"] = {"idx": stream_idx, "s_true": s_true, "static": iv_static, "aci": iv_aci,
                     "regime_flag": rflag, "in_stress": in_stress, "fb": fb, "ds": dst}
    return res
