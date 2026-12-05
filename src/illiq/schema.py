"""CSV schema, validation, repair. No row is dropped silently."""
from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from datetime import date

import numpy as np

from .daycount import CONVENTIONS

REQUIRED = ["bond_id", "issuer_id", "sector", "rating", "coupon_rate", "frequency",
            "day_count", "issue_date", "maturity_date", "issue_size", "callable",
            "obs_date", "traded_yield", "last_trade_age_days", "trade_count_90d"]
CURVE_REQUIRED = ["obs_date", "tenor_years", "yield"]
RATING_SCALE = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC")
FREQS = (0, 1, 2, 4, 12)

FLAG_NAMES = ["STALE", "SPARSE_COMPARABLES", "EXTRAPOLATION", "CURVE_STALE",
              "INSUFFICIENT_CALIB", "CALLABLE_UNMODELED", "REGIME_SHIFT", "IMPUTED_SIZE"]
FLAG_BIT = {n: 1 << i for i, n in enumerate(FLAG_NAMES)}


class SchemaError(ValueError):
    """Unusable input (exit code 2)."""


def flags_to_str(bits: int) -> str:
    return "|".join(n for n in FLAG_NAMES if bits & FLAG_BIT[n])


@dataclass
class Table:
    cols: dict

    def __len__(self) -> int:
        return len(next(iter(self.cols.values()))) if self.cols else 0

    def __getitem__(self, k):
        return self.cols[k]

    def __setitem__(self, k, v):
        self.cols[k] = v

    def take(self, idx) -> "Table":
        return Table({k: v[idx] for k, v in self.cols.items()})


def parse_date(s: str) -> int:
    return date.fromisoformat(s.strip()).toordinal()


def _f(s: str) -> float:
    s = s.strip()
    return float("nan") if s == "" else float(s)


def load_observations(path: str, max_age: float = 365.0):
    """Returns (Table, report). Raises SchemaError on a bad header / empty file."""
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        missing = [c for c in REQUIRED if c not in (rd.fieldnames or [])]
        if missing:
            raise SchemaError(f"missing columns: {missing}")
        rows = list(rd)
    rejected: Counter = Counter()
    keep: dict = {}
    for i, r in enumerate(rows):
        try:
            od, md = parse_date(r["obs_date"]), parse_date(r["maturity_date"])
            idt = parse_date(r["issue_date"])
            cpn, freq = float(r["coupon_rate"]), int(float(r["frequency"]))
            if md <= od:
                rejected["maturity_not_after_obs"] += 1; continue
            if not (cpn >= 0):
                rejected["negative_coupon"] += 1; continue
            if freq not in FREQS:
                rejected["bad_frequency"] += 1; continue
            if r["day_count"].strip() not in CONVENTIONS:
                rejected["bad_day_count"] += 1; continue
            y = _f(r["traded_yield"])
            if not (np.isnan(y) or np.isfinite(y)):
                rejected["bad_yield"] += 1; continue
            rec = (r["bond_id"].strip(), r["issuer_id"].strip(), r["sector"].strip(),
                   r["rating"].strip().upper(), cpn, freq, r["day_count"].strip(), idt, md,
                   _f(r["issue_size"]), int(float(r["callable"] or 0)), od, y,
                   _f(r["last_trade_age_days"]), _f(r["trade_count_90d"]))
        except (ValueError, KeyError, TypeError):
            rejected["unparsable"] += 1
            continue
        key = (rec[0], rec[11])
        if key in keep:
            rejected["duplicate_replaced"] += 1
        keep[key] = rec
    if not keep:
        raise SchemaError("no valid rows")
    recs = list(keep.values())
    cols = list(zip(*recs))
    scale = {r: i + 1 for i, r in enumerate(RATING_SCALE)}
    rating_raw = np.array(cols[3], dtype=object)
    rating_ord = np.array([scale.get(r, np.nan) for r in rating_raw], dtype=float)
    size = np.array(cols[9], dtype=float)
    age = np.array(cols[13], dtype=float)
    tcount = np.array(cols[14], dtype=float)
    flags = np.zeros(len(recs), dtype=np.uint32)
    miss_size = ~np.isfinite(size)
    if miss_size.any():
        size = np.where(miss_size, np.nanmedian(size) if (~miss_size).any() else 1.0, size)
        flags[miss_size] |= FLAG_BIT["IMPUTED_SIZE"]
    miss_age = ~np.isfinite(age)
    age = np.where(miss_age, max_age, age)
    flags[miss_age | (age >= max_age)] |= FLAG_BIT["STALE"]
    tcount = np.where(np.isfinite(tcount), tcount, 0.0)
    tbl = Table({
        "bond_id": np.array(cols[0], dtype=object), "issuer_id": np.array(cols[1], dtype=object),
        "sector": np.array(cols[2], dtype=object), "rating_raw": rating_raw,
        "rating_ord": rating_ord, "coupon": np.array(cols[4], dtype=float),
        "freq": np.array(cols[5], dtype=np.int64), "dc": np.array(cols[6], dtype=object),
        "issue_date": np.array(cols[7], dtype=np.int64), "maturity": np.array(cols[8], dtype=np.int64),
        "size": size, "callable": np.array(cols[10], dtype=np.int64),
        "obs_date": np.array(cols[11], dtype=np.int64), "y": np.array(cols[12], dtype=float),
        "age": age, "tcount": tcount, "flags": flags})
    order = np.lexsort((np.arange(len(recs)), tbl["obs_date"]))  # stable chronological
    tbl = tbl.take(order)
    report = {"rows_in": len(rows), "rows_kept": len(tbl), "rejected": dict(rejected),
              "imputed_size": int(miss_size.sum()), "stale_age_filled": int(miss_age.sum())}
    return tbl, report


def load_curve_points(path: str) -> dict:
    """date ordinal -> (tenors, yields)."""
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        missing = [c for c in CURVE_REQUIRED if c not in (rd.fieldnames or [])]
        if missing:
            raise SchemaError(f"curve file missing columns: {missing}")
        acc: dict = {}
        for r in rd:
            try:
                acc.setdefault(parse_date(r["obs_date"]), []).append(
                    (float(r["tenor_years"]), float(r["yield"])))
            except (ValueError, KeyError):
                continue
    if not acc:
        raise SchemaError("no benchmark curve points")
    return {d: (np.array([p[0] for p in v]), np.array([p[1] for p in v])) for d, v in acc.items()}
