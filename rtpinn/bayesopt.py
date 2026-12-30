"""Bayesian optimization of the width and depth of the network on a grid of candidates (numpy and scipy only).

A Gaussian process with a Matern-5/2 kernel models the objective, and the expected improvement picks the next trial.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm

WIDTHS = (32, 64, 96, 128, 192, 256)
DEPTHS = tuple(range(2, 11))


def candidates(widths=WIDTHS, depths=DEPTHS):
    C = [(w, d) for w in widths for d in depths]
    lw = np.log2([c[0] for c in C])
    dd = np.array([c[1] for c in C], float)
    F = np.stack([(lw - lw.min()) / max(np.ptp(lw), 1e-12), (dd - dd.min()) / max(np.ptp(dd), 1e-12)], 1)
    return C, F


def _matern52(A, B, ls, var):
    d = np.sqrt(np.sum(((A[:, None, :] - B[None, :, :]) / ls) ** 2, -1))
    s5 = math.sqrt(5.0) * d
    return var * (1.0 + s5 + 5.0 / 3.0 * d ** 2) * np.exp(-s5)


class GP:
    def __init__(self, noise_floor=1e-6):
        self.noise_floor = noise_floor

    def fit(self, X, y, restarts=8, seed=0):
        self.X = np.asarray(X, float)
        self.mu, self.sd = float(np.mean(y)), float(np.std(y) + 1e-12)
        self.y = (np.asarray(y, float) - self.mu) / self.sd
        rng = np.random.default_rng(seed)

        def nll(theta):
            ls = np.exp(theta[:2]); var = np.exp(theta[2]); noise = np.exp(theta[3]) + self.noise_floor
            K = _matern52(self.X, self.X, ls, var) + noise * np.eye(len(self.X))
            try:
                c = cho_factor(K, lower=True)
            except np.linalg.LinAlgError:
                return 1e10
            a = cho_solve(c, self.y)
            return 0.5 * self.y @ a + np.sum(np.log(np.diag(c[0]))) + 0.5 * len(self.y) * math.log(2 * math.pi)

        best = None
        bounds = [(math.log(0.05), math.log(5.0))] * 2 + [(math.log(0.05), math.log(20.0)), (math.log(1e-6), math.log(1.0))]
        for _ in range(restarts):
            th0 = np.array([rng.uniform(lo, hi) for lo, hi in bounds])
            r = minimize(nll, th0, method="L-BFGS-B", bounds=bounds)
            if best is None or r.fun < best.fun:
                best = r
        th = best.x
        self.ls, self.var, self.noise = np.exp(th[:2]), np.exp(th[2]), np.exp(th[3]) + self.noise_floor
        K = _matern52(self.X, self.X, self.ls, self.var) + self.noise * np.eye(len(self.X))
        self.c = cho_factor(K, lower=True)
        self.alpha = cho_solve(self.c, self.y)
        return self

    def predict(self, Xs):
        Ks = _matern52(np.asarray(Xs, float), self.X, self.ls, self.var)
        mean = Ks @ self.alpha
        v = cho_solve(self.c, Ks.T)
        var = np.maximum(self.var - np.sum(Ks * v.T, 1), 1e-12)
        return mean * self.sd + self.mu, np.sqrt(var) * self.sd


def expected_improvement(mean, std, best, xi=0.01):
    z = (best - mean - xi) / std
    return (best - mean - xi) * norm.cdf(z) + std * norm.pdf(z)


def best_trial(hist, skip_failed=False):
    """The trial with the lowest value, with skip_failed among those that did not fail (if there are any)."""
    ok = [h for h in hist if not (skip_failed and h.get("failed"))]
    return min(ok or hist, key=lambda h: h["value"])


def optimize(objective, n_init=4, n_iter=8, widths=WIDTHS, depths=DEPTHS, history=None, log=print, seed=0,
             on_trial=None, fail_offset=None):
    """Minimize objective((width, depth)) and return (best trial, history). `history` resumes a search, and
    on_trial(hist) is called after every trial. A trial that raises is marked failed and takes the worst value + 1 or,
    with fail_offset, the worst value of the others + fail_offset, updated after every trial."""
    raw_objective = objective

    def objective(c):
        try:
            return float(raw_objective(c)), False
        except Exception as exc:  # diverged trial: record it and continue
            log(f"BO trial {c} failed: {exc!r}")
            vals = [h["value"] for h in hist if not h.get("failed")]
            return (max(vals) + 1.0 if vals else 1.0), True

    def refresh_failed():
        vals = [h["value"] for h in hist if not h.get("failed")]
        if fail_offset is not None and vals:
            for h in hist:
                if h.get("failed"):
                    h["value"] = max(vals) + float(fail_offset)
    C, F = candidates(widths, depths)
    hist = list(history or [])
    refresh_failed()
    done = {(h["width"], h["depth"]) for h in hist}
    # space-filling initial design: corners and center of the grid
    init = [(widths[0], depths[0]), (widths[-1], depths[-1]), (widths[0], depths[-1]), (widths[-1], depths[0]),
            (widths[len(widths) // 2], depths[len(depths) // 2])][:n_init]
    for c in init:
        if c not in done:
            v, failed = objective(c)
            hist.append({"width": c[0], "depth": c[1], "value": v, "stage": "init", "failed": failed})
            done.add(c)
            refresh_failed()
            log(f"BO init {c}: {hist[-1]['value']:.4f}")
            if on_trial:
                on_trial(hist)
    start = sum(1 for h in hist if str(h.get("stage", "")).startswith("bo"))
    for it in range(start, n_iter):
        Xo = np.array([F[C.index((h["width"], h["depth"]))] for h in hist])
        yo = np.array([h["value"] for h in hist])
        gp = GP().fit(Xo, yo, seed=seed + it)
        free = [i for i, c in enumerate(C) if c not in done]
        if not free:
            break
        m, s = gp.predict(F[free])
        ei = expected_improvement(m, s, yo.min())
        j = free[int(np.argmax(ei))]
        c = C[j]
        v, failed = objective(c)
        hist.append({"width": c[0], "depth": c[1], "value": v, "stage": f"bo{it}", "ei": float(ei.max()),
                     "pred_mean": float(m[int(np.argmax(ei))]), "pred_std": float(s[int(np.argmax(ei))]),
                     "failed": failed})
        done.add(c)
        refresh_failed()
        if on_trial:
            on_trial(hist)
        log(f"BO iter {it} {c}: {hist[-1]['value']:.4f} (predicted {m[int(np.argmax(ei))]:.4f} +- "
            f"{s[int(np.argmax(ei))]:.4f})")
    best = best_trial(hist, skip_failed=fail_offset is not None)
    return best, hist


def save_history(path, best, hist):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"best": best, "history": hist}, f, indent=2)
