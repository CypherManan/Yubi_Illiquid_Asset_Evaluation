"""Leakage-safe feature construction.

Comparable features for a row at obs_date d use ONLY labelled trades with
date in [d - window, d) (strictly before d), excluding every trade of the row's own
bond (and own-bond history is exposed separately as `own_last_*`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import DataConfig
from .curve import CurveSet
from .schema import FLAG_BIT, Table

N_SECTOR_COLS = 8


def spreads_bps(tbl: Table, curves: CurveSet):
    """z-spread (bps) of every labelled row plus curve yield and stale mask."""
    tau = (tbl["maturity"] - tbl["obs_date"]) / 365.25
    cy, stale = curves.at(tbl["obs_date"], tau)
    s = (tbl["y"] - cy) * 1e4
    return s, cy, stale


def comparables(tbl: Table, s: np.ndarray, cfg: DataConfig) -> dict:
    n = len(tbl)
    od = tbl["obs_date"]
    _, bidx = np.unique(tbl["bond_id"], return_inverse=True)
    _, iidx = np.unique(tbl["issuer_id"], return_inverse=True)
    _, sidx = np.unique(tbl["sector"], return_inverse=True)
    ridx = np.nan_to_num(tbl["rating_ord"], nan=0.0).astype(int)
    nb, ni, nr, ns = bidx.max() + 1, iidx.max() + 1, ridx.max() + 1, sidx.max() + 1
    rsidx = ridx * ns + sidx
    nrs = nr * ns
    lab = np.nonzero(np.isfinite(s))[0]            # labelled rows, already chronological
    lab_d = od[lab]
    out = {k: np.full(n, np.nan) for k in ("c_rating", "c_rs", "c_issuer", "c_all", "own_s", "own_y")}
    out["n_rs"] = np.zeros(n); out["n_issuer"] = np.zeros(n); out["own_row"] = np.full(n, -1)
    last_s = np.full(nb, np.nan); last_y = np.full(nb, np.nan); last_row = np.full(nb, -1)
    for d in np.unique(od):
        rows = np.nonzero(od == d)[0]
        a = np.searchsorted(lab_d, d - cfg.comp_window_days, side="left")
        b = np.searchsorted(lab_d, d, side="left")          # strictly before d
        w = lab[a:b]
        if len(w):
            sv = s[w]
            sb = np.bincount(bidx[w], sv, nb); cb = np.bincount(bidx[w], None, nb)
            sr = np.bincount(ridx[w], sv, nr); cr = np.bincount(ridx[w], None, nr)
            srs = np.bincount(rsidx[w], sv, nrs); crs = np.bincount(rsidx[w], None, nrs)
            si = np.bincount(iidx[w], sv, ni); ci = np.bincount(iidx[w], None, ni)
            tot, cnt = sv.sum(), len(sv)
            rb_, rr, rrs, ri = bidx[rows], ridx[rows], rsidx[rows], iidx[rows]
            def mean(ssum, scnt, own_s, own_c):
                c = scnt - own_c
                with np.errstate(invalid="ignore", divide="ignore"):
                    return np.where(c > 0, (ssum - own_s) / c, np.nan), c
            out["c_rating"][rows], _ = mean(sr[rr], cr[rr], sb[rb_], cb[rb_])
            out["c_rs"][rows], c_rs = mean(srs[rrs], crs[rrs], sb[rb_], cb[rb_])
            out["c_issuer"][rows], c_i = mean(si[ri], ci[ri], sb[rb_], cb[rb_])
            out["c_all"][rows] = (tot - sb[rb_]) / np.maximum(cnt - cb[rb_], 1)
            out["n_rs"][rows] = c_rs; out["n_issuer"][rows] = c_i
        out["own_s"][rows] = last_s[bidx[rows]]; out["own_y"][rows] = last_y[bidx[rows]]
        out["own_row"][rows] = last_row[bidx[rows]]
        lr = rows[np.isfinite(s[rows])]                      # update history AFTER processing d
        last_s[bidx[lr]] = s[lr]; last_y[bidx[lr]] = tbl["y"][lr]; last_row[bidx[lr]] = lr
    # fallback chain: rs -> rating -> all-market -> 0
    c_rating = np.where(np.isfinite(out["c_rating"]), out["c_rating"], np.nan_to_num(out["c_all"], nan=0.0))
    c_rs = np.where(np.isfinite(out["c_rs"]), out["c_rs"], c_rating)
    c_iss = np.where(np.isfinite(out["c_issuer"]), out["c_issuer"], c_rs)
    has_own = np.isfinite(out["own_s"])
    own = np.where(has_own, out["own_s"], c_rs)
    anchor = np.where(np.isfinite(out["c_rating"]), out["c_rating"], out["c_all"])   # NaN when NO comparables exist
    orow = out["own_row"].astype(int)
    # bond premium vs. its comparables AT ITS OWN LAST TRADE (market-relative, so stale quotes can be re-based)
    # only where a REAL comparable existed then (fallback-filled zeros would turn this into an absolute level)
    avail = np.isfinite(out["c_rs"]) | np.isfinite(out["c_rating"])
    own_rel = np.where(has_own & avail[np.maximum(orow, 0)], out["own_s"] - c_rs[np.maximum(orow, 0)], 0.0)
    return {"c_rating": c_rating, "c_rs": c_rs, "c_issuer": c_iss, "own_s": own, "own_rel": own_rel, "anchor": anchor,
            "has_own": has_own.astype(float), "n_rs": out["n_rs"], "n_issuer": out["n_issuer"],
            "own_y": out["own_y"]}


@dataclass
class Encoders:
    sector_order: list = field(default_factory=list)
    med_logsize: float = 0.0
    lo: np.ndarray = None           # 1st percentile of extrapolation-watch features
    hi: np.ndarray = None
    liq_cuts: tuple = (0.0, 0.0)
    rating_fill: float = 4.0


DESIGN_NAMES = (["rating", "rating2", "logten", "logten2", "rating_x_logten", "coupon", "logsize", "callable",
                 "log_age", "log_cnt", "is_zero", "d_rs", "d_issuer", "d_own", "has_own", "own_rel",
                 "log_anchor", "log_n_rs", "log_n_issuer"]
                + [f"sector_{k}" for k in range(N_SECTOR_COLS)])
EXTRAP_COLS = ("rating", "logten", "logsize", "log_age")


def sector_codes(tbl: Table, enc: Encoders) -> np.ndarray:
    rank = {s: i for i, s in enumerate(enc.sector_order)}
    return np.array([rank.get(s, -1) for s in tbl["sector"]], dtype=int)  # -1 = "other"


def liquidity_score(tbl: Table) -> np.ndarray:
    return np.log1p(tbl["tcount"]) - 0.5 * np.log1p(tbl["age"])


def rating_bucket(rating_ord: np.ndarray) -> np.ndarray:
    r = np.nan_to_num(rating_ord, nan=4.0)
    return np.where(r <= 2, 0, np.where(r <= 4, 1, 2))


def design(tbl: Table, comps: dict, enc: Encoders):
    """Returns X (ridge design), M (kernel metric, numeric), sector codes, extrap-watch matrix, names."""
    n = len(tbl)
    r = np.where(np.isfinite(tbl["rating_ord"]), tbl["rating_ord"], enc.rating_fill)
    lt = np.log(np.maximum((tbl["maturity"] - tbl["obs_date"]) / 365.25, 1e-3))
    logsize = np.log(np.maximum(tbl["size"], 1e-6))
    log_age = np.log1p(tbl["age"]); log_cnt = np.log1p(tbl["tcount"])
    sec = sector_codes(tbl, enc)
    cols = [r, r * r, lt, lt * lt, r * lt, tbl["coupon"], logsize, tbl["callable"].astype(float),
            log_age, log_cnt, (tbl["freq"] == 0).astype(float),
            comps["c_rs"] - comps["c_rating"], comps["c_issuer"] - comps["c_rating"],
            np.where(comps["has_own"] > 0, comps["own_s"] - comps["c_rating"], 0.0), comps["has_own"],
            comps["own_rel"], np.log(np.maximum(comps["c_rating"], 1.0)),
            np.log1p(comps["n_rs"]), np.log1p(comps["n_issuer"])]
    names = list(DESIGN_NAMES[:-N_SECTOR_COLS])
    for k in range(N_SECTOR_COLS):
        cols.append((sec == k).astype(float)); names.append(f"sector_{k}")
    assert names == list(DESIGN_NAMES) and len(cols) == len(names)
    X = np.nan_to_num(np.column_stack(cols), nan=0.0, posinf=0.0, neginf=0.0)
    M = np.nan_to_num(np.column_stack([r, lt, logsize, log_cnt]), nan=0.0, posinf=0.0, neginf=0.0)
    watch = np.column_stack([r, lt, logsize, log_age])      # raw: NaN here is flagged EXTRAPOLATION
    return X, M, sec, watch, names


def fit_encoders(tbl: Table, comps: dict) -> Encoders:
    enc = Encoders()
    vals, counts = np.unique(tbl["sector"], return_counts=True)
    enc.sector_order = [v for _, v in sorted(zip(-counts, vals))][:N_SECTOR_COLS]
    enc.med_logsize = float(np.median(np.log(np.maximum(tbl["size"], 1e-6))))
    rr = tbl["rating_ord"][np.isfinite(tbl["rating_ord"])]
    enc.rating_fill = float(np.median(rr)) if len(rr) else 4.0
    _, _, _, watch, _ = design(tbl, comps, enc)
    enc.lo = np.percentile(watch, 1, axis=0); enc.hi = np.percentile(watch, 99, axis=0)
    q = np.percentile(liquidity_score(tbl), [100 / 3, 200 / 3])
    enc.liq_cuts = (float(q[0]), float(q[1]))
    return enc


@dataclass
class Dataset:
    tbl: Table
    X: np.ndarray
    M: np.ndarray
    sec: np.ndarray
    watch: np.ndarray
    s: np.ndarray            # z-spread bps, NaN where unlabelled
    curve_y: np.ndarray
    curve_stale: np.ndarray
    liq: np.ndarray
    rb: np.ndarray
    own_y: np.ndarray
    anchor: np.ndarray       # as-of comparable level (bps), NaN if no comparables: model predicts deviation from it

    def __len__(self):
        return len(self.tbl)

    def take(self, idx) -> "Dataset":
        return Dataset(self.tbl.take(idx), self.X[idx], self.M[idx], self.sec[idx], self.watch[idx],
                       self.s[idx], self.curve_y[idx], self.curve_stale[idx], self.liq[idx],
                       self.rb[idx], self.own_y[idx], self.anchor[idx])


@dataclass
class Prepared:
    """Per-row quantities that need the whole history table (as-of safe)."""
    s: np.ndarray
    curve_y: np.ndarray
    curve_stale: np.ndarray
    comps: dict


def prepare(tbl: Table, curves: CurveSet, cfg: DataConfig) -> Prepared:
    s, cy, stale = spreads_bps(tbl, curves)
    return Prepared(s, cy, stale, comparables(tbl, s, cfg))


def sub_comps(comps: dict, idx) -> dict:
    return {k: v[idx] for k, v in comps.items()}


def make_dataset(tbl: Table, prep: Prepared, enc: Encoders):
    X, M, sec, watch, names = design(tbl, prep.comps, enc)
    ds = Dataset(tbl, X, M, sec, watch, prep.s, prep.curve_y, prep.curve_stale, liquidity_score(tbl),
                 rating_bucket(tbl["rating_ord"]), prep.comps["own_y"], prep.comps["anchor"])
    return ds, names
