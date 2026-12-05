"""Command line entry point: python -m illiq {run,price,evaluate,bench}."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

from . import pipeline as P
from . import report as R
from . import synth
from .config import Config
from .curve import CurveSet
from .schema import FLAG_BIT, SchemaError, load_curve_points, load_observations, parse_date

EXIT_SCHEMA, EXIT_CALIB, EXIT_INVARIANT = 2, 3, 4


def _window_labels(sp, idx):
    lab = np.where(np.isin(idx, sp["stress"]), "stress", "test")
    return lab


def _run_core(obs, curve, truth, out, cfg: Config, extra_report: dict | None = None):
    T = {}
    t0 = time.perf_counter()
    tbl, load_rep = load_observations(obs, cfg.data.max_age_days)
    curves = CurveSet(load_curve_points(curve))
    T["load_s"] = time.perf_counter() - t0
    tdict = P.load_truth(truth) if truth else None
    ty = P.truth_vector(tbl, tdict)
    B = P.build_everything(tbl, curves, cfg, ty, timings=T)
    t0 = time.perf_counter()
    ev = P.evaluate_experiment(B, cfg, ty)
    T["evaluate_s"] = time.perf_counter() - t0
    st = ev["stream"]; dst = st["ds"]; levels = cfg.conformal.levels
    t0 = time.perf_counter()
    truth_stream = ty[st["idx"]]
    px = P.price_rows(dst, st["static"], levels, truth_stream)
    px_aci = P.price_rows(dst, st["aci"], (0.90,), None)
    T["pricing_s"] = time.perf_counter() - t0
    st["static"].flags[st["regime_flag"]] |= FLAG_BIT["REGIME_SHIFT"]
    os.makedirs(out, exist_ok=True)
    win = np.where(st["in_stress"], "stress", "test")
    R.write_predictions(os.path.join(out, "predictions.csv"), dst, st["static"], px, levels, win, px_aci)
    checks = R.check_invariants(dst, st["static"], px, levels, st["s_true"])
    pm = np.isfinite(px["clean_true"])
    price_pt = {w: {"mae_price": float(np.mean(np.abs(px["clean"][pm & (win == w)] - px["clean_true"][pm & (win == w)])))}
                for w in ("test", "stress")}
    rep = {"config_hash": cfg.digest(), "git_sha": R.git_sha(), "seed": cfg.seed, "rows": len(tbl),
           "load": load_rep, "split_sizes": {k: int(len(v)) for k, v in B["split"].items()},
           "windows": ev["windows"], "price_point": price_pt, "runtime_s": {k: round(v, 2) for k, v in T.items()},
           "invariants": [{"name": n, "pass": bool(o), "detail": d} for n, o, d in checks],
           "kernel_scales": B["v"].model.w.tolist(), "stage_s": B["v"].stage_s}
    if extra_report:
        rep.update(extra_report)
    with open(os.path.join(out, "report.json"), "w") as fh:
        json.dump(R.jsonable(rep), fh, indent=1)
    print(R.format_summary(rep, checks))
    return 0 if all(o for _, o, _ in checks) else EXIT_INVARIANT


def cmd_run(a) -> int:
    cfg = Config(seed=a.seed)
    t0 = time.perf_counter()
    params = replace(synth.SynthParams(), n_bonds=a.n_bonds, n_issuers=max(50, a.n_bonds // 7))
    info = synth.generate(a.seed, os.path.join(a.out, "data"), params)
    gen_s = time.perf_counter() - t0
    d = os.path.join(a.out, "data")
    code = _run_core(info["observations"], info["curve"], info["truth"], a.out, cfg,
                     {"synthetic": {k: info[k] for k in ("rows", "masked")}, "generate_s": round(gen_s, 2)})
    print(f"total wall-clock: {time.perf_counter() - t0:.1f}s")
    return code


def cmd_price(a) -> int:
    """Price rows at --asof using only history up to --asof."""
    cfg = Config()
    tbl, rep = load_observations(a.obs, cfg.data.max_age_days)
    curves = CurveSet(load_curve_points(a.curve))
    asof = parse_date(a.asof)
    tbl = tbl.take(np.nonzero(tbl["obs_date"] <= asof)[0])            # no future data
    od = tbl["obs_date"]
    hist_dates = np.unique(od[od < asof])
    if len(hist_dates) < 10:
        raise P.InsufficientCalibration("need >= 10 historical dates")
    cut = hist_dates[int(0.7 * len(hist_dates))]
    sp = {"train": np.nonzero(od < cut)[0], "calib": np.nonzero((od >= cut) & (od < asof))[0],
          "test": np.nonzero(od == asof)[0], "stress": np.array([], dtype=int)}
    B = P.build_everything(tbl, curves, cfg, tbl["y"], split=sp)
    v, ds = B["v"], B["ds"]
    tgt = sp["test"][~np.isfinite(ds.s[sp["test"]])]
    if len(tgt) == 0:
        tgt = sp["test"]
    d = ds.take(tgt)
    iv = v.predict_spread(d, tuple(a.levels))
    px = P.price_rows(d, iv, tuple(a.levels))
    os.makedirs(a.out, exist_ok=True)
    R.write_predictions(os.path.join(a.out, "predictions.csv"), d, iv, px, tuple(a.levels),
                        np.array(["asof"] * len(d)), None)
    checks = R.check_invariants(d, iv, px, tuple(a.levels))
    for n, o, det in checks:
        print(f"[{'PASS' if o else 'FAIL'}] {n}")
    print(f"priced {len(d)} rows -> {a.out}/predictions.csv")
    return 0 if all(o for _, o, _ in checks) else EXIT_INVARIANT


def cmd_evaluate(a) -> int:
    with open(a.truth, newline="") as fh:
        truth = {(r["bond_id"], r["obs_date"]): float(r["true_yield"]) for r in csv.DictReader(fh)}
    from .metrics import interval_metrics, point_metrics
    with open(a.pred, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if (r["bond_id"], r["obs_date"]) in truth]
    if not rows:
        print("no overlapping rows"); return EXIT_SCHEMA
    y = np.array([truth[(r["bond_id"], r["obs_date"])] for r in rows])
    print(f"evaluated {len(rows)} rows (yield space, bps)")
    pt = np.array([float(r["yield"]) for r in rows])
    print("point:", {k: round(v * 1e4, 2) for k, v in point_metrics(pt, y).items()})
    for L in (0.80, 0.90, 0.95):
        k = int(L * 100)
        if f"y{k}_lo" in rows[0]:
            lo = np.array([float(r[f"y{k}_lo"]) for r in rows]); hi = np.array([float(r[f"y{k}_hi"]) for r in rows])
            m = interval_metrics(lo, hi, y, L)
            print(f"level {L:.2f}: PICP={m['picp']:.3f} Wilson95={np.round(m['wilson95'], 3).tolist()} "
                  f"MPIW={m['mpiw'] * 1e4:.1f}bp")
    return 0


def cmd_bench(a) -> int:
    from . import bench
    return bench.main(a)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="illiq")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--seed", type=int, default=42); r.add_argument("--out", default="out/")
    r.add_argument("--n-bonds", type=int, default=1500)
    p = sub.add_parser("price")
    p.add_argument("--obs", required=True); p.add_argument("--curve", required=True)
    p.add_argument("--asof", required=True); p.add_argument("--levels", type=float, nargs="+", default=[0.8, 0.9, 0.95])
    p.add_argument("--out", default="out/")
    e = sub.add_parser("evaluate"); e.add_argument("--pred", required=True); e.add_argument("--truth", required=True)
    b = sub.add_parser("bench"); b.add_argument("--seed", type=int, default=42); b.add_argument("--out", default="out/bench.json")
    b.add_argument("--part", choices=["main", "scale", "robust"], default="main")
    b.add_argument("--n-bonds", type=int, default=1500); b.add_argument("--reps", type=int, default=3)
    a = ap.parse_args(argv)
    try:
        return {"run": cmd_run, "price": cmd_price, "evaluate": cmd_evaluate, "bench": cmd_bench}[a.cmd](a)
    except SchemaError as ex:
        print(f"schema error: {ex}", file=sys.stderr); return EXIT_SCHEMA
    except P.InsufficientCalibration as ex:
        print(f"insufficient calibration data: {ex}", file=sys.stderr); return EXIT_CALIB


if __name__ == "__main__":
    sys.exit(main())
