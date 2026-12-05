"""Output files, invariant self-checks and the terminal summary."""
from __future__ import annotations

import csv
import json
import math
import subprocess

import numpy as np

from .schema import flags_to_str


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (isinstance(o, float) and math.isnan(o)) else (float(o) if np.isfinite(o) else str(float(o)))
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def _fmt(x, nd=6):
    return "inf" if x == math.inf else ("-inf" if x == -math.inf else ("" if x != x else f"{x:.{nd}f}"))


def write_predictions(path: str, ds, iv, px, levels, window, px_aci=None, aci_level=0.90):
    t = ds.tbl
    head = ["bond_id", "obs_date", "window", "clean_price", "dirty_price", "yield", "spread_bps", "sigma_bps"]
    head += [f"p{int(L*100)}_{e}" for L in levels for e in ("lo", "hi")]
    head += [f"y{int(L*100)}_{e}" for L in levels for e in ("lo", "hi")]
    head += [f"p{int(aci_level*100)}_aci_lo", f"p{int(aci_level*100)}_aci_hi", "cell", "n_eff", "flags"]
    from datetime import date
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(head)
        for i in range(len(ds)):
            row = [t["bond_id"][i], date.fromordinal(int(t["obs_date"][i])).isoformat(), window[i],
                   _fmt(px["clean"][i]), _fmt(px["dirty"][i]), _fmt(px["yield"][i], 8),
                   _fmt(iv.point[i], 4), _fmt(iv.sigma[i], 4)]
            row += [_fmt(px[k][L][i]) for L in levels for k in ("p_lo", "p_hi")]
            row += [_fmt(px[k][L][i], 8) for L in levels for k in ("y_lo", "y_hi")]
            if px_aci is not None:
                row += [_fmt(px_aci["p_lo"][aci_level][i]), _fmt(px_aci["p_hi"][aci_level][i])]
            else:
                row += ["", ""]
            row += [int(iv.cell[i]), _fmt(iv.neff[i], 2), flags_to_str(int(iv.flags[i]))]
            w.writerow(row)


def check_invariants(ds, iv, px, levels, s_true=None, tol=1e-9):
    """Returns [(name, passed, detail)]; run on every `make run`."""
    res = []
    L = sorted(levels)
    ok = all(np.all(iv.lo[l] <= iv.point + tol) and np.all(iv.point <= iv.hi[l] + tol) for l in L)
    res.append(("lo <= point <= hi (spread space)", ok, ""))
    ok = all(np.all(px["p_lo"][l] <= px["clean"] + 1e-9) and np.all(px["clean"] <= px["p_hi"][l] + 1e-9) for l in L)
    res.append(("price lo <= clean point <= hi", ok, ""))
    ok = all(np.all(iv.lo[a] >= iv.lo[b] - tol) and np.all(iv.hi[a] <= iv.hi[b] + tol) for a, b in zip(L[1:], L[:-1])) \
        if False else all(np.all(iv.lo[L[k + 1]] <= iv.lo[L[k]] + tol) and np.all(iv.hi[L[k + 1]] >= iv.hi[L[k]] - tol)
                          for k in range(len(L) - 1))
    res.append(("nesting 80 ⊆ 90 ⊆ 95", ok, ""))
    ok = all(np.all(px["p_lo"][L[k + 1]] <= px["p_lo"][L[k]] + 1e-9) and np.all(px["p_hi"][L[k + 1]] >= px["p_hi"][L[k]] - 1e-9)
             for k in range(len(L) - 1))
    res.append(("nesting in price space", ok, ""))
    fin = np.isfinite(iv.q[L[-1]])
    res.append(("finite outputs unless INSUFFICIENT_CALIB", bool(np.all(np.isfinite(px["clean"])) and np.all(np.isfinite(iv.point))), ""))
    res.append(("prices >= 0, lower bound >= 0", bool(np.all(px["clean"] > -1e-9) and all(np.all(px["p_lo"][l] >= 0) for l in L)), ""))
    ok = all(np.all(px["y_lo"][l] <= px["yield"] + 1e-12) and np.all(px["yield"] <= px["y_hi"][l] + 1e-12) for l in L)
    res.append(("yield interval brackets point yield", ok, ""))
    if s_true is not None:
        from .metrics import picp
        mk = np.isfinite(px["clean_true"])
        l = 0.90 if 0.90 in L else L[0]
        cs = picp(iv.lo[l][mk], iv.hi[l][mk], s_true[mk])
        cp = float(np.mean((px["p_lo"][l][mk] <= px["clean_true"][mk] + 1e-9) & (px["clean_true"][mk] <= px["p_hi"][l][mk] + 1e-9)))
        res.append(("price-map exactness: price coverage == spread coverage", abs(cs - cp) < 1e-3, f"{cs:.4f} vs {cp:.4f}"))
    return res


def format_summary(rep: dict, checks) -> str:
    out = ["", "=" * 78, "ILLIQUID BOND VALUATION  -  calibration report", "=" * 78]
    out.append(f"config={rep['config_hash']} seed={rep['seed']} rows={rep['rows']} "
               f"train/calib/test/stress={rep['split_sizes']}")
    for wname in ("test", "stress"):
        w = rep["windows"][wname]
        for mode in ("static", "aci"):
            r = w[mode]
            out.append(f"\n[{wname.upper()}] {'conformal (static)' if mode == 'static' else 'conformal + ACI'}  "
                       f"n={r['n']} (cold/masked={r['n_masked']})   MAE={r['point']['mae']:.1f}bp "
                       f"RMSE={r['point']['rmse']:.1f}bp bias={r['point']['bias']:+.1f}bp")
            out.append("  nominal  empirical  Wilson95%        MPIW(bp)  IntervalScore  worst-cell-gap")
            for L, d in r["levels"].items():
                out.append(f"  {float(L):7.2f}  {d['picp']:9.3f}  [{d['wilson95'][0]:.3f},{d['wilson95'][1]:.3f}]  "
                           f"{d['mpiw']:8.1f}  {d['interval_score']:13.1f}  {d['worst_cell_gap']:14.3f}")
    out.append("\nINVARIANT CHECKS")
    for name, ok, det in checks:
        out.append(f"  [{'PASS' if ok else 'FAIL'}] {name} {det}")
    out.append(f"\nruntime: {rep['runtime_s']}")
    return "\n".join(out)
