"""Point model: ridge backbone + Nadaraya-Watson kernel correction on ridge residuals."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ModelConfig


class Standardizer:
    def fit(self, A: np.ndarray):
        self.mu = A.mean(0); self.sd = np.where(A.std(0) < 1e-9, 1.0, A.std(0))
        return self

    def transform(self, A):
        return (A - self.mu) / self.sd


class Ridge:
    """Closed form; intercept is NOT penalised (columns centred)."""

    def __init__(self, lam: float):
        self.lam = lam

    def fit(self, X, y):
        self.xm, self.ym = X.mean(0), float(y.mean())
        Xc = X - self.xm
        A = Xc.T @ Xc + self.lam * np.eye(X.shape[1])
        self.coef = np.linalg.solve(A, Xc.T @ (y - self.ym))
        return self

    def predict(self, X):
        return (X - self.xm) @ self.coef + self.ym


@dataclass
class KernelState:
    M: np.ndarray       # standardised numeric metric features
    sec: np.ndarray
    r: np.ndarray       # ridge residuals of reference rows


def knn_correction(Mq, secq, ref: KernelState, w: np.ndarray, K: int, kappa: float,
                   block: int, self_idx: np.ndarray | None = None):
    """Returns (correction, kernel mass, n_eff) for each query."""
    n, nref = len(Mq), len(ref.M)
    if nref == 0 or n == 0:                      # no comparables at all -> fall back to the ridge backbone
        z = np.zeros(n)
        return z, z.copy(), z.copy()
    Aw, Bw = Mq * w[:4], ref.M * w[:4]
    b2 = (Bw ** 2).sum(1)
    k = min(K, nref)
    corr, mass, neff = np.zeros(n), np.zeros(n), np.zeros(n)
    for a in range(0, n, block):
        sl = slice(a, min(n, a + block))
        A = Aw[sl]
        D = (A ** 2).sum(1)[:, None] + b2[None, :] - 2.0 * A @ Bw.T
        D += (w[4] ** 2) * (secq[sl][:, None] != ref.sec[None, :])
        np.maximum(D, 0.0, out=D)
        if self_idx is not None:
            D[np.arange(D.shape[0]), self_idx[sl]] = np.inf
        if k < nref:
            part = np.argpartition(D, k - 1, axis=1)[:, :k]
        else:
            part = np.broadcast_to(np.arange(nref), D.shape)
        d2 = np.take_along_axis(D, part, 1)
        wt = np.exp(-0.5 * d2)
        sw = wt.sum(1)
        sw2 = (wt ** 2).sum(1)
        corr[sl] = (wt * ref.r[part]).sum(1) / (sw + kappa)
        mass[sl] = sw
        neff[sl] = np.where(sw2 > 0, sw ** 2 / np.maximum(sw2, 1e-300), 0.0)
    return corr, mass, neff


@dataclass
class Pred:
    point: np.ndarray
    ridge: np.ndarray
    mass: np.ndarray
    neff: np.ndarray


class SpreadModel:
    def __init__(self, cfg: ModelConfig, use_kernel: bool = True, seed: int = 42):
        self.cfg, self.use_kernel, self.seed = cfg, use_kernel, seed

    # -- fitting ---------------------------------------------------------
    def fit(self, X, M, sec, y):
        cfg = self.cfg
        self.xs = Standardizer().fit(X); self.ms = Standardizer().fit(M)
        Xs, Ms = self.xs.transform(X), self.ms.transform(M)
        self.ridge = Ridge(cfg.ridge_lambda).fit(Xs, y)
        resid = y - self.ridge.predict(Xs)
        rng = np.random.default_rng(self.seed)
        n = len(y)
        self.ref_idx = np.sort(rng.choice(n, cfg.max_ref, replace=False)) if n > cfg.max_ref else np.arange(n)
        self.state = KernelState(Ms[self.ref_idx], sec[self.ref_idx], resid[self.ref_idx])
        self.w = np.ones(5)
        if self.use_kernel and n > 50:
            self._tune(rng)
        self.n_train = n
        return self

    def _loo_mae(self, w, qpos, sub: KernelState):
        c, _, _ = knn_correction(sub.M[qpos], sub.sec[qpos], sub, w, self.cfg.knn_k,
                                 self.cfg.kappa, self.cfg.block, self_idx=qpos)
        return float(np.mean(np.abs(sub.r[qpos] - c)))

    def _tune(self, rng):
        """Coordinate search over per-feature kernel scales by leave-one-out MAE."""
        st = self.state
        nq = min(self.cfg.tune_queries, len(st.r))
        qpos = rng.choice(len(st.r), nq, replace=False)
        w = np.ones(5)
        best = self._loo_mae(w, qpos, st)
        for g in (0.5, 2.0):
            cand = self._loo_mae(w * g, qpos, st)
            if cand < best: best, w = cand, w * g
        for j in range(5):
            for f in (0.0, 0.5, 2.0):
                cand_w = w.copy(); cand_w[j] = w[j] * f
                cand = self._loo_mae(cand_w, qpos, st)
                if cand < best: best, w = cand, cand_w
        self.w = w
        self.tune_loo_mae, self.tune_base_mae = best, float(np.mean(np.abs(st.r[qpos])))

    # -- prediction ------------------------------------------------------
    def predict(self, X, M, sec, state: KernelState | None = None) -> Pred:
        Xs = self.xs.transform(X)
        base = self.ridge.predict(Xs)
        if not self.use_kernel:
            z = np.zeros(len(base))
            return Pred(base, base, z, z)
        st = state or self.state
        c, mass, neff = knn_correction(self.ms.transform(M), sec, st, self.w, self.cfg.knn_k,
                                       self.cfg.kappa, self.cfg.block)
        return Pred(base + c, base, mass, neff)

    # -- blocked time-series OOF residuals --------------------------------
    def oof_residuals(self, X, M, sec, y, order_key):
        """Contiguous (time-blocked) K-fold: honest residuals for the scale model."""
        n, K = len(y), self.cfg.oof_folds
        order = np.argsort(order_key, kind="stable")
        folds = np.array_split(order, K)
        oof = np.empty(n)
        rng = np.random.default_rng(self.seed + 1)
        for k in range(K):
            te = folds[k]
            tr = np.concatenate([folds[j] for j in range(K) if j != k])
            sub = SpreadModel(self.cfg, self.use_kernel, self.seed)
            sub.xs, sub.ms = self.xs, self.ms
            Xs = sub.xs.transform(X[tr])
            sub.ridge = Ridge(self.cfg.ridge_lambda).fit(Xs, y[tr])
            sub.w = self.w
            if self.use_kernel:
                resid = y[tr] - sub.ridge.predict(Xs)
                ref = np.sort(rng.choice(len(tr), self.cfg.max_ref, replace=False)) if len(tr) > self.cfg.max_ref else np.arange(len(tr))
                sub.state = KernelState(sub.ms.transform(M[tr])[ref], sec[tr][ref], resid[ref])
            oof[te] = y[te] - sub.predict(X[te], M[te], sec[te]).point
        return oof
