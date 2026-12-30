"""Tests for rtpinn.bayesopt on a synthetic objective."""
import math

import numpy as np

from rtpinn import bayesopt as BO


def test_gp_interpolates():
    X = np.random.default_rng(0).uniform(size=(12, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
    gp = BO.GP().fit(X, y)
    m, s = gp.predict(X)
    assert np.max(np.abs(m - y)) < 0.05
    assert np.all(s < 0.2)


def test_bo_finds_minimum_of_bowl():
    target = (128, 6)

    def obj(c):
        w, d = c
        return (math.log2(w) - math.log2(target[0])) ** 2 + 0.1 * (d - target[1]) ** 2

    best, hist = BO.optimize(obj, n_init=4, n_iter=10, log=lambda *a: None)
    assert (best["width"], best["depth"]) == target, best
    assert len(hist) <= 14
