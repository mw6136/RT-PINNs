"""Tests for scripts/inverse_loop_count.py: the two interface models, the gradient, and the recovery of one mode."""
import importlib.util
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("inverse_loop_count", ROOT / "scripts" / "inverse_loop_count.py")
Q = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(Q)


def _unknowns(m, a, delta=Q.DELTA):
    th = np.zeros(17)
    th[m - 1], th[16] = a, math.log(delta)
    return th


def test_sheet_grows_at_the_rate_of_linear_theory():
    """A tiny mode of the regularized sheet follows cosh(sigma t), sigma^2 = A_t g m exp(-m Delta)."""
    a = 1e-6
    for m in (2, 4, 5):
        y, x = Q.sheet_paths(_unknowns(m, a)[None])
        sigma = math.sqrt(Q.AT * Q.G * m * math.exp(-m * Q.DELTA))
        for k, t in enumerate(Q.T_OBS):
            got = 2.0 * np.mean(x[k, 0] * np.cos(m * y[k, 0])) / a
            assert abs(got / math.cosh(sigma * t) - 1.0) < 0.03, (m, t, got, math.cosh(sigma * t))


def test_sheet_is_converged_in_time():
    th = Q.truth("single")[None]
    a, b = Q.sheet_paths(th), Q.sheet_paths(th, n_step=2 * Q.N_STEP)
    assert max(np.abs(p - q).max() for p, q in zip(a, b)) < 1e-4


def test_modes_start_from_the_interface_and_saturate():
    """A small mode grows as cosh(gamma t), and a large one no faster than the potential-flow velocities allow."""
    y = np.linspace(0.0, Q.LY, 257)
    g = Q.gamma(Q.DELTA)[3]
    small = Q.modes_eta(_unknowns(4, 1e-6), y, 3)
    assert abs(small.max() / (1e-6 * math.cosh(g * Q.T_OBS[3])) - 1.0) < 1e-3
    large = Q.modes_eta(_unknowns(4, 0.5), y, 3)
    v_b, v_s = (math.sqrt(2.0 * Q.AT * Q.G / (3.0 * 4.0 * (1.0 + s * Q.AT))) for s in (1, -1))
    assert 0.5 < large.max() < 0.5 + v_b * Q.T_OBS[3]
    assert 0.5 < -large.min() < 0.5 + v_s * Q.T_OBS[3]


def test_a_gradient_takes_eighteen_simulations():
    """One at the current estimate and one for each of the 17 unknowns. A repeated estimate costs nothing."""
    for model in ("modes", "sheet"):
        pts, data = Q.observations("single", model, 0, 32)
        loop = Q.Loop(pts, data, model)
        p = Q.Loop.params(Q.truth("single"))
        assert loop.residual(p).shape == (128,) and loop.n == 1
        assert loop.jacobian(p).shape == (128, 17) and loop.n == 18
        loop.residual(p)
        assert loop.n == 18
        f, g = loop.misfit(p + 0.01)
        assert loop.n == 36 and f > 0.0 and g.shape == (17,)


def test_gradient_of_the_misfit():
    """The forward-difference gradient agrees with a central difference of the misfit along a random direction."""
    pts, data = Q.observations("mm", "modes", 0, 64)
    loop = Q.Loop(pts, data, "modes")
    rng = np.random.default_rng(3)
    p, e = Q.Loop.params(Q.truth("mm")) + 0.05 * rng.normal(size=17), rng.normal(size=17)
    h = 1e-5
    fd = (loop.misfit(p + h * e)[0] - loop.misfit(p - h * e)[0]) / (2.0 * h)
    assert abs(loop.misfit(p)[1] @ e / fd - 1.0) < 1e-3


def test_single_mode_is_recovered_from_the_linear_start():
    for model in ("modes", "sheet"):
        r = Q.count((model, "single_linear", "least_squares", 0, 64))
        assert r["error_start"] > 0.03 and r["error_end"] < 1e-6 and abs(r["delta_end"] - 1.0) < 1e-6, r
        assert r["n_within_1pct"] % 18 == 1 and r["n_within_1pct"] <= r["n_total"] < 300, r
