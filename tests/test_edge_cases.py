import csv
import math
from datetime import date

import numpy as np
import pytest

from illiq import pipeline as P
from illiq.cashflows import Bond, build_cashflows
from illiq.conformal import MondrianCalibrator
from illiq.curve import CurveSet, fit_ns, ns_loadings
from illiq.features import make_dataset, prepare
from illiq.model import KernelState, knn_correction
from illiq.pricing import dirty_price, yield_from_dirty
from illiq.schema import FLAG_BIT, SchemaError, load_observations
from illiq.sigma import ScaleModel

HEAD = ["bond_id", "issuer_id", "sector", "rating", "coupon_rate", "frequency", "day_count", "issue_date",
        "maturity_date", "issue_size", "callable", "obs_date", "traded_yield", "last_trade_age_days", "trade_count_90d"]


def _row(**kw):
    r = dict(bond_id="B1", issuer_id="I1", sector="S", rating="BBB", coupon_rate="0.05", frequency="2",
             day_count="ACT/365F", issue_date="2020-01-01", maturity_date="2030-01-01", issue_size="100",
             callable="0", obs_date="2026-01-02", traded_yield="0.06", last_trade_age_days="10", trade_count_90d="3")
    r.update({k: str(v) for k, v in kw.items()})
    return r


def _load(tmp_path, rows, head=HEAD):
    p = tmp_path / "o.csv"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=head, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    return load_observations(str(p))


# ---------------- schema ----------------
def test_schema_rejects_and_counts_never_silent(tmp_path):
    rows = [_row(), _row(bond_id="B2", maturity_date="2026-01-02"), _row(bond_id="B3", coupon_rate="-0.01"),
            _row(bond_id="B4", frequency="3"), _row(bond_id="B5", day_count="ACT/ACT"),
            _row(bond_id="B6", obs_date="not-a-date")]
    t, rep = _load(tmp_path, rows)
    assert len(t) == 1 and sum(rep["rejected"].values()) == 5 and rep["rows_in"] == 6


def test_schema_missing_column_and_empty(tmp_path):
    with pytest.raises(SchemaError):
        _load(tmp_path, [_row()], head=HEAD[:-1])
    with pytest.raises(SchemaError):
        _load(tmp_path, [_row(maturity_date="2020-01-01")])


def test_schema_duplicates_keep_last_and_repairs(tmp_path):
    rows = [_row(traded_yield="0.05"), _row(traded_yield="0.07"),
            _row(bond_id="B2", issue_size="", last_trade_age_days="", trade_count_90d=""),
            _row(bond_id="B3", last_trade_age_days="400", rating="ZZZ")]
    t, rep = _load(tmp_path, rows)
    assert len(t) == 3 and rep["rejected"]["duplicate_replaced"] == 1
    i = list(t["bond_id"]).index("B1"); assert t["y"][i] == 0.07
    j = list(t["bond_id"]).index("B2")
    assert t["flags"][j] & FLAG_BIT["IMPUTED_SIZE"] and t["flags"][j] & FLAG_BIT["STALE"] and t["tcount"][j] == 0
    k = list(t["bond_id"]).index("B3")
    assert t["flags"][k] & FLAG_BIT["STALE"] and math.isnan(t["rating_ord"][k])      # stale >365d; unknown rating


# ---------------- pricing edges ----------------
def test_pricing_edges():
    o = lambda *a: date(*a).toordinal()
    c = build_cashflows(Bond(0.0, 0, "30/360US", o(2076, 1, 1)), o(2026, 1, 1))
    assert np.isfinite(dirty_price(c, 0.05)[0]) and dirty_price(c, 0.05)[0] > 0         # 50y zero coupon
    c = build_cashflows(Bond(0.04, 2, "ACT/365F", o(2028, 2, 29)), o(2027, 12, 25))      # leap-day, weekend settle
    assert yield_from_dirty(c, dirty_price(c, -0.03)[0]) == pytest.approx(-0.03, abs=1e-10)


# ---------------- model edges ----------------
def test_knn_zero_one_and_identical_comparables():
    rng = np.random.default_rng(0)
    Mq = rng.random((5, 4)); sq = np.zeros(5, int); w = np.ones(5)
    empty = KernelState(np.zeros((0, 4)), np.zeros(0, int), np.zeros(0))
    c, mass, ne = knn_correction(Mq, sq, empty, w, 40, 1.0, 64)
    assert np.all(c == 0) and np.all(mass == 0)                                           # -> ridge fallback
    one = KernelState(Mq[:1].copy(), np.zeros(1, int), np.array([10.0]))
    c, mass, ne = knn_correction(Mq[:1], sq[:1], one, w, 40, 1.0, 64)
    assert c[0] == pytest.approx(5.0) and ne[0] == pytest.approx(1.0)                     # 10 * 1/(1+1)
    same = KernelState(np.tile(Mq[:1], (7, 1)), np.zeros(7, int), np.full(7, 4.0))
    c, mass, ne = knn_correction(Mq[:1], sq[:1], same, w, 40, 1.0, 64)
    assert ne[0] == pytest.approx(7.0) and c[0] == pytest.approx(4.0 * 7 / 8)


def test_constant_spread_market_sigma_floor():
    X = np.random.default_rng(1).standard_normal((200, 3))
    sm = ScaleModel(10.0, 1.0).fit(X, np.zeros(200))
    assert np.all(sm.predict(X) >= 1.0) and np.all(np.isfinite(sm.predict(X)))


def test_unseen_sector_and_rating_flagged_not_crashing(experiment, market):
    B, _ = experiment
    t2 = market["tbl"].take(np.arange(len(market["tbl"])))
    t2["sector"] = np.array(["NEWSECTOR"] * len(t2), dtype=object)
    t2["rating_ord"] = np.full(len(t2), np.nan)
    ds2, _ = make_dataset(t2, prepare(t2, market["cs"], market["cfg"].data), B["enc"])
    idx = B["split"]["test"][:200]
    iv = B["v"].predict_spread(ds2.take(idx))
    assert np.all(np.isfinite(iv.point)) and np.all((iv.flags & FLAG_BIT["EXTRAPOLATION"]) > 0)


def test_empty_target_set_and_empty_cell(experiment):
    B, _ = experiment
    iv = B["v"].predict_spread(B["ds"].take(np.array([], dtype=int)))
    assert len(iv.point) == 0
    px = P.price_rows(B["ds"].take(np.array([], dtype=int)), iv, (0.9,))
    assert len(px["clean"]) == 0
    cal = MondrianCalibrator(50).fit(np.random.default_rng(0).random(300), np.zeros(300, int), np.zeros(300, int))
    assert np.isfinite(cal.quantile(0.1, np.array([8]))).all()                           # never-seen cell -> fallback


def test_extreme_outlier_trade_is_contained(market):
    tbl = market["tbl"]; cfg = market["cfg"]
    sp = P.split_indices(tbl, cfg.data)
    base = P.build_everything(tbl, market["cs"], cfg, market["ty"], split=sp)
    t2 = tbl.take(np.arange(len(tbl))); y = t2["y"].copy()
    i = sp["train"][np.isfinite(y[sp["train"]])][100]; y[i] += 0.20                      # +2000 bps
    t2["y"] = y
    alt = P.build_everything(t2, market["cs"], cfg, market["ty"], split=sp)
    tgt = base["split"]["test"][:300]
    a = base["v"].predict_spread(base["ds"].take(tgt)).point; b = alt["v"].predict_spread(alt["ds"].take(tgt)).point
    assert np.all(np.isfinite(b)) and np.median(np.abs(a - b)) < 5.0


# ---------------- curve edges ----------------
def test_curve_recovers_known_ns_and_negative_rates():
    ten = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 30.0])
    for beta in (np.array([0.05, -0.01, 0.005]), np.array([-0.004, -0.002, 0.003])):   # second: negative-rate world
        lam, b = fit_ns(ten, ns_loadings(ten, 2.0) @ beta)
        assert np.max(np.abs(ns_loadings(ten, lam) @ b - ns_loadings(ten, 2.0) @ beta)) < 2e-5


def test_curve_stale_when_too_few_points():
    ten = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10.0]); d1, d2 = 100, 107
    cs = CurveSet({d1: (ten, 0.03 + 0 * ten), d2: (ten[:3], 0.05 + 0 * ten[:3])})
    y, stale = cs.at(np.array([d1, d2]), np.array([5.0, 5.0]))
    assert not stale[0] and stale[1] and y[0] == pytest.approx(y[1])                      # carried forward + flagged
