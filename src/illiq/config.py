"""Frozen configuration. Every tunable and the single global seed live here."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass(frozen=True)
class ModelConfig:
    ridge_lambda: float = 10.0
    knn_k: int = 40
    kappa: float = 1.0          # prior mass shrinking the kernel correction to 0
    tune_queries: int = 600     # LOO queries used to tune kernel scales
    max_ref: int = 25000        # cap on kernel reference set (seeded subsample)
    oof_folds: int = 5
    sigma_lambda: float = 10.0
    sigma_min_bps: float = 1.0
    sparse_mass: float = 1.0    # kernel mass below this -> SPARSE_COMPARABLES
    block: int = 1024


@dataclass(frozen=True)
class ConformalConfig:
    levels: tuple = (0.80, 0.90, 0.95)
    n_min_cell: int = 50
    aci_gamma: float = 0.05     # per-batch (weekly) step; per-row use 0.01 in tests
    aci_alpha_min: float = -1.0   # NOT clamped at ~0: alpha_t<=1/(n+1) must yield an explicit infinite interval,
                                  # otherwise the long-run ACI guarantee is void (found by test_aci_long_run)
    aci_alpha_max: float = 0.5
    regime_window: int = 200
    regime_tol: float = 0.05


@dataclass(frozen=True)
class DataConfig:
    comp_window_days: int = 28
    max_age_days: float = 365.0
    train_frac: float = 0.6     # of non-stress dates
    calib_frac: float = 0.2     # of non-stress dates; the rest is TEST
    stress_days: int = 91       # trailing window held out as STRESS (0 = none)


@dataclass(frozen=True)
class Config:
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    conformal: ConformalConfig = field(default_factory=ConformalConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def digest(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


def make_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)
