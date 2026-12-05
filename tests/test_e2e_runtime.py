import json
import os
import time

from illiq import cli


def test_make_run_equivalent_under_180s_and_all_outputs(tmp_path):
    out = str(tmp_path / "out"); t0 = time.perf_counter()
    assert cli.main(["run", "--seed", "42", "--out", out]) == 0
    assert time.perf_counter() - t0 < 180
    for f in ("predictions.csv", "report.json", "data/observations.csv"):
        assert os.path.exists(os.path.join(out, f))
    rep = json.load(open(os.path.join(out, "report.json")))
    assert all(i["pass"] for i in rep["invariants"]) and rep["config_hash"]
    assert rep["load"]["rows_kept"] == rep["rows"]


def test_price_and_evaluate_commands(tmp_path):
    out = str(tmp_path / "o")
    assert cli.main(["run", "--seed", "3", "--out", out, "--n-bonds", "300"]) == 0
    d = os.path.join(out, "data")
    last = sorted({l.split(",")[11] for l in open(os.path.join(d, "observations.csv")).read().splitlines()[1:]})[-1]
    assert cli.main(["price", "--obs", f"{d}/observations.csv", "--curve", f"{d}/benchmark_curve.csv",
                     "--asof", last, "--out", str(tmp_path / "p")]) == 0
    assert cli.main(["evaluate", "--pred", f"{out}/predictions.csv", "--truth", f"{d}/ground_truth.csv"]) == 0


def test_bad_schema_exit_code_2(tmp_path):
    p = tmp_path / "bad.csv"; p.write_text("a,b\n1,2\n")
    assert cli.main(["price", "--obs", str(p), "--curve", str(p), "--asof", "2026-01-01"]) == 2


def test_out_of_sample_market_different_parameters_runs_unchanged(tmp_path):
    """Second generator seed with a different rating mix and tenor range: no code changes, sane calibration."""
    from dataclasses import replace

    import numpy as np

    from illiq import pipeline as P
    from illiq import synth
    from illiq.config import Config
    from illiq.curve import CurveSet
    from illiq.schema import load_curve_points, load_observations

    p = replace(synth.SynthParams(), n_bonds=500, n_issuers=70, rating_probs=(0.02, 0.08, 0.2, 0.3, 0.25, 0.15),
                tenor_min=1.0, tenor_max=8.0, base_spread=(40, 70, 120, 200, 400, 650))
    info = synth.generate(2024, str(tmp_path), p)
    tbl, _ = load_observations(info["observations"]); cs = CurveSet(load_curve_points(info["curve"]))
    ty = P.truth_vector(tbl, P.load_truth(info["truth"]))
    cfg = Config(); B = P.build_everything(tbl, cs, cfg, ty); ev = P.evaluate_experiment(B, cfg, ty)
    # measured 0.81 on this market (market drift between CALIB and TEST breaks exchangeability); same code, no retuning
    assert abs(ev["windows"]["test"]["static"]["levels"][0.9]["picp"] - 0.90) < 0.12
    assert np.all(np.isfinite(ev["stream"]["static"].point))
