from dataclasses import replace

import numpy as np

from illiq import pipeline as P
from illiq.features import make_dataset, prepare


def _perturbed(tbl, mask, bps):
    t2 = tbl.take(np.arange(len(tbl)))
    y = t2["y"].copy(); y[mask & np.isfinite(y)] += bps / 1e4
    t2["y"] = y
    return t2


def test_features_invariant_to_labels_at_or_after_obs_date(market):
    tbl, cs, cfg = market["tbl"], market["cs"], market["cfg"]
    base = prepare(tbl, cs, cfg.data)
    d0 = int(np.unique(tbl["obs_date"])[60])
    alt = prepare(_perturbed(tbl, tbl["obs_date"] >= d0, 500.0), cs, cfg.data)
    early = tbl["obs_date"] <= d0                    # rows AT d0 may only use trades strictly before d0
    for k, v in base.comps.items():
        assert np.array_equal(v[early], alt.comps[k][early], equal_nan=True), k
    assert np.array_equal(base.s[tbl["obs_date"] < d0], alt.s[tbl["obs_date"] < d0], equal_nan=True)


def test_own_label_never_enters_own_features(market):
    tbl, cs, cfg = market["tbl"], market["cs"], market["cfg"]
    base = prepare(tbl, cs, cfg.data)
    i = int(np.nonzero(np.isfinite(tbl["y"]) & (tbl["obs_date"] > np.unique(tbl["obs_date"])[30]))[0][0])
    m = np.zeros(len(tbl), bool); m[i] = True
    alt = prepare(_perturbed(tbl, m, 800.0), cs, cfg.data)
    for k, v in base.comps.items():
        assert np.array_equal(v[i], alt.comps[k][i], equal_nan=True), k


def test_same_bond_excluded_from_comparables(market):
    tbl, cs, cfg = market["tbl"], market["cs"], market["cfg"]
    base = prepare(tbl, cs, cfg.data)
    ids, cnt = np.unique(tbl["bond_id"][np.isfinite(tbl["y"])], return_counts=True)
    b = ids[np.argmax(cnt)]
    own = tbl["bond_id"] == b
    alt = prepare(_perturbed(tbl, own, 300.0), cs, cfg.data)
    for k in ("c_rating", "c_rs", "c_issuer", "n_rs", "n_issuer"):      # exact up to float cancellation
        assert np.allclose(base.comps[k][own], alt.comps[k][own], atol=1e-6, equal_nan=True), k
    assert not np.array_equal(base.comps["own_s"][own], alt.comps["own_s"][own])   # own history DOES change


def test_predictions_invariant_to_future_labels(experiment, market):
    B, _ = experiment
    tbl, cs, cfg, v = market["tbl"], market["cs"], market["cfg"], B["v"]
    d0 = int(np.unique(tbl["obs_date"])[-30])                   # inside TEST/STRESS
    t2 = _perturbed(tbl, tbl["obs_date"] >= d0, 400.0)
    ds2, _ = make_dataset(t2, prepare(t2, cs, cfg.data), B["enc"])
    idx = np.nonzero(tbl["obs_date"] <= d0)[0]
    a = v.predict_spread(B["ds"].take(idx)); b = v.predict_spread(ds2.take(idx))
    assert np.array_equal(a.point, b.point) and np.array_equal(a.sigma, b.sigma)
    for L in a.lo:
        assert np.array_equal(a.lo[L], b.lo[L])


def test_model_sigma_conformal_never_see_test_or_stress_labels(market):
    """Refit after destroying every TEST/STRESS label: fitted objects must be identical."""
    tbl, cs, cfg = market["tbl"], market["cs"], market["cfg"]
    sp = P.split_indices(tbl, cfg.data)
    held = np.zeros(len(tbl), bool); held[np.concatenate([sp["test"], sp["stress"]])] = True
    B1 = P.build_everything(tbl, cs, cfg, market["ty"], split=sp)
    t2 = _perturbed(tbl, held, 1500.0)
    B2 = P.build_everything(t2, cs, cfg, market["ty"], split=sp)
    assert np.array_equal(B1["v"].model.ridge.coef, B2["v"].model.ridge.coef)
    assert np.array_equal(B1["v"].scale.ridge.coef, B2["v"].scale.ridge.coef)
    assert np.array_equal(B1["v"].cal.glob, B2["v"].cal.glob)
    assert np.array_equal(B1["v"].model.w, B2["v"].model.w)
