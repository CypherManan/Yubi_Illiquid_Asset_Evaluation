"""Benchmark protocol: baselines B0-B3, ablations, ACI sensitivity, latency, scaling."""
from __future__ import annotations

import json
import os
import platform
import resource
import tempfile
import time
from dataclasses import replace

import numpy as np

from . import metrics as mt
from . import pipeline as P
from . import report as R
from . import synth
from .config import Config
from .curve import CurveSet
from .model import KernelState, knn_correction
from .schema import load_curve_points, load_observations

Z = {0.80: 1.2816, 0.90: 1.6449, 0.95: 1.9600}


def environment(cfg: Config, seed: int) -> dict:
    cpu = "unknown"
    try:
        cpu = next(l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    mem = "unknown"
    try:
        mem = f"{int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemTotal'))) / 1e6:.1f} GB"
    except Exception:
        pass
    return {"cpu": cpu, "cores": os.cpu_count(), "ram": mem, "os": platform.platform(),
            "python": platform.python_version(), "numpy": np.__version__, "seed": seed,
            "config_hash": cfg.digest(), "git_sha": R.git_sha(), "threads": os.environ.get("OPENBLAS_NUM_THREADS", "default")}


def _load(d):
    tbl, _ = load_observations(os.path.join(d, "observations.csv"))
    cs = CurveSet(load_curve_points(os.path.join(d, "benchmark_curve.csv")))
    ty = P.truth_vector(tbl, P.load_truth(os.path.join(d, "ground_truth.csv")))
    return tbl, cs, ty


def _summ(ev, w, mode):
    r = ev["windows"][w][mode]
    return {"mae": r["point"]["mae"], **{str(L): {"picp": d["picp"], "mpiw": d["mpiw"], "is": d["interval_score"],
                                                  "worst_cell_gap": d["worst_cell_gap"]} for L, d in r["levels"].items()}}


def baselines(B, ev, cfg, ty) -> dict:
    ds, v, sp = B["ds"], B["v"], B["split"]
    idx = ev["stream"]["idx"]; st = ev["stream"]["ds"]; s_true = ev["stream"]["s_true"]
    tr = B["train_idx"]
    str_ = ds.s[tr]
    has_hist = np.isfinite(st.own_y)                      # common subset: rows with a last-trade yield
    out_rows = {}
    pts = {}
    pts["B0_last_trade_carry"] = np.where(has_hist, (st.own_y - st.curve_y) * 1e4, np.nan)
    r_tr = ds.tbl["rating_ord"][tr]; ten_tr = (ds.tbl["maturity"][tr] - ds.tbl["obs_date"][tr]) / 365.25
    bucket = lambda t: np.digitize(t, [2, 5, 10])
    med = {(int(r), int(b)): np.median(str_[(r_tr == r) & (bucket(ten_tr) == b)])
           for r in np.unique(r_tr[np.isfinite(r_tr)]) for b in range(4) if ((r_tr == r) & (bucket(ten_tr) == b)).sum() >= 5}
    gmed = float(np.median(str_))
    r_st = np.nan_to_num(st.tbl["rating_ord"], nan=4.0); ten_st = (st.tbl["maturity"] - st.tbl["obs_date"]) / 365.25
    pts["B1_rating_tenor_median"] = np.array([med.get((int(r), int(b)), gmed) for r, b in zip(r_st, bucket(ten_st))])
    m = v.model
    mu = float(str_.mean())
    ref = KernelState(m.state.M, m.state.sec, np.zeros(len(m.state.M)))
    # kNN only: weighted mean of neighbour SPREADS (no ridge backbone, no anchor)
    trs = np.isfinite(ds.s[B["train_idx"]])
    Mtr = m.ms.transform(ds.M[tr]); ref = KernelState(Mtr[m.ref_idx], ds.sec[tr][m.ref_idx], (str_ - mu)[m.ref_idx])
    c, _, _ = knn_correction(m.ms.transform(st.M), st.sec, ref, m.w, cfg.model.knn_k, 1e-9, cfg.model.block)
    pts["B2_knn_only"] = mu + c
    pr, sig = v.point(st)
    pts["full_model"] = pr.point
    for k, p in pts.items():
        ok = has_hist & np.isfinite(p)
        out_rows[k] = {"mae_common_subset": float(np.mean(np.abs(p[ok] - s_true[ok]))), "n_common": int(ok.sum())}
        for w, msk in (("test", ~ev["stream"]["in_stress"]), ("stress", ev["stream"]["in_stress"])):
            mm = ok & msk
            out_rows[k][f"{w}_mae"] = float(np.mean(np.abs(p[mm] - s_true[mm]))); out_rows[k][f"{w}_bias"] = float(np.mean(p[mm] - s_true[mm]))
    # B3: Gaussian interval around the full-model point, global std (no conformal)
    g = {}
    for w, msk in (("test", ~ev["stream"]["in_stress"]), ("stress", ev["stream"]["in_stress"])):
        g[w] = {}
        for L, z in Z.items():
            lo, hi = pr.point[msk] - z * v.oof_std, pr.point[msk] + z * v.oof_std
            g[w][str(L)] = {"picp": mt.picp(lo, hi, s_true[msk]), "mpiw": float(2 * z * v.oof_std),
                            "is": mt.interval_score(lo, hi, s_true[msk], 1 - L)}
    return {"point": out_rows, "B3_gaussian_interval": g}


def main_part(a) -> int:
    cfg = Config(seed=a.seed)
    out = {"env": environment(cfg, a.seed), "part": "main"}
    with tempfile.TemporaryDirectory() as d:
        info = synth.generate(a.seed, d)
        tbl, cs, ty = _load(d)
        out["dataset"] = {"rows": len(tbl), "masked_cold_targets": info["masked"]}
        full = {}
        variants = [("ridge_only", False, False), ("ridge+kernel", True, False), ("ridge+kernel+mondrian", True, True)]
        for name, uk, mo in variants:
            B = P.build_everything(tbl, cs, cfg, ty, use_kernel=uk, mondrian=mo)
            ev = P.evaluate_experiment(B, cfg, ty)
            full[name] = {"test_static": _summ(ev, "test", "static"), "stress_static": _summ(ev, "stress", "static"),
                          "test_aci": _summ(ev, "test", "aci"), "stress_aci": _summ(ev, "stress", "aci")}
            if mo:
                main_B, main_ev = B, ev
        out["ablations"] = full
        out["baselines"] = baselines(main_B, main_ev, cfg, ty)
        # ACI gamma sensitivity (reported, NOT used to select the default)
        sens = {}
        for g in (0.01, 0.05, 0.1, 0.2):
            c2 = replace(cfg, conformal=replace(cfg.conformal, aci_gamma=g))
            e2 = P.evaluate_experiment(main_B, c2, ty)
            sens[str(g)] = {"stress_aci_picp90": e2["windows"]["stress"]["aci"]["levels"][0.9]["picp"],
                            "stress_aci_mpiw90": e2["windows"]["stress"]["aci"]["levels"][0.9]["mpiw"],
                            "test_aci_picp90": e2["windows"]["test"]["aci"]["levels"][0.9]["picp"]}
        out["aci_gamma_sensitivity"] = sens
        # latency / throughput: batches of 1000 rows, 1 warm-up, median of 5 passes
        v, dst = main_B["v"], main_ev["stream"]["ds"]
        nb = len(dst) // 1000
        batches = [dst.take(np.arange(i * 1000, (i + 1) * 1000)) for i in range(nb)]
        v.predict_spread(batches[0])
        lat, thr = [], []
        for _ in range(5):
            t0 = time.perf_counter(); per = []
            for b in batches:
                t1 = time.perf_counter(); v.predict_spread(b); per.append(time.perf_counter() - t1)
            thr.append(nb * 1000 / (time.perf_counter() - t0)); lat.append(per)
        flat = np.concatenate(lat) * 1e3
        out["predict"] = {"batch": 1000, "p50_ms": float(np.percentile(flat, 50)), "p95_ms": float(np.percentile(flat, 95)),
                          "p99_ms": float(np.percentile(flat, 99)), "rows_per_s_median": float(np.median(thr)),
                          "rows_per_s_spread": [float(min(thr)), float(max(thr))]}
        px_rows = batches[0]; ivb = v.predict_spread(px_rows)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter(); P.price_rows(px_rows, ivb, (0.8, 0.9, 0.95)); ts.append(1000 / (time.perf_counter() - t0))
        out["price_map_rows_per_s_median"] = float(np.median(ts))
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    _merge(a.out, out, "main")
    return 0


def scale_part(a) -> int:
    cfg = Config(seed=a.seed)
    p = replace(synth.SynthParams(), n_bonds=a.n_bonds, n_issuers=max(50, a.n_bonds // 7))
    with tempfile.TemporaryDirectory() as d:
        info = synth.generate(a.seed, d, p)
        tbl, cs, ty = _load(d)
        fits, last = [], None
        for r in range(a.reps + 1):                      # first run is the warm-up
            T = {}
            B = P.build_everything(tbl, cs, cfg, ty, timings=T)
            if r > 0:
                fits.append(T["fit_s"])
            last = (B, T)
        B, T = last
        v, ds, sp = B["v"], B["ds"], B["split"]
        tgt = ds.take(sp["test"][: min(5000, len(sp["test"]))])
        t0 = time.perf_counter(); v.predict_spread(tgt); pt = time.perf_counter() - t0
    res = {"n_bonds": a.n_bonds, "rows": len(tbl), "n_train": int(len(B["train_idx"])), "n_calib": int(len(B["calib_idx"])),
           "fit_s_median": float(np.median(fits)), "fit_s_all": fits, "stage_s": v.stage_s, "features_s": T["features_s"],
           "calibrate_s": T["calibrate_s"], "predict_rows_per_s": len(tgt) / pt,
           "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "reps": a.reps}
    _merge(a.out, {"scale": {str(a.n_bonds): res}}, "scale")
    print(json.dumps(R.jsonable(res), indent=1))
    return 0


def robust_part(a) -> int:
    """Multi-seed robustness: same code/config, different generator seeds (600 bonds each)."""
    cfg = Config(seed=a.seed)
    rows = {}
    for sd in (1, 2, 3, 4, 5, 2024):
        with tempfile.TemporaryDirectory() as d:
            synth.generate(sd, d, replace(synth.SynthParams(), n_bonds=600, n_issuers=90))
            tbl, cs, ty = _load(d)
            B = P.build_everything(tbl, cs, cfg, ty); ev = P.evaluate_experiment(B, cfg, ty)
            w = ev["windows"]
            rows[str(sd)] = {"test_picp90": w["test"]["static"]["levels"][0.9]["picp"], "test_mae": w["test"]["static"]["point"]["mae"],
                             "test_bias": w["test"]["static"]["point"]["bias"],
                             "stress_picp90_static": w["stress"]["static"]["levels"][0.9]["picp"],
                             "stress_picp90_aci": w["stress"]["aci"]["levels"][0.9]["picp"]}
    arr = lambda k: np.array([r[k] for r in rows.values()])
    rows["summary"] = {k: {"mean": float(arr(k).mean()), "min": float(arr(k).min()), "max": float(arr(k).max())}
                       for k in ("test_picp90", "stress_picp90_static", "stress_picp90_aci")}
    _merge(a.out, {"robustness": rows}, "robust")
    return 0


def _merge(path, new, part):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cur = json.load(open(path)) if os.path.exists(path) else {}
    for k, v in R.jsonable(new).items():
        if isinstance(v, dict) and isinstance(cur.get(k), dict):
            cur[k].update(v)
        else:
            cur[k] = v
    json.dump(cur, open(path, "w"), indent=1)
    print(f"wrote {path} ({part})")


def main(a) -> int:
    return {"main": main_part, "scale": scale_part, "robust": robust_part}[a.part](a)
