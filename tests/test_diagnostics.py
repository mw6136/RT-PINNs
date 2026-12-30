"""Tests for rtpinn.rtdiag and rtpinn.diagnostics on analytic fields."""
import math

import numpy as np

from rtpinn import diagnostics as D
from rtpinn import rtdiag as R
from rtpinn.physics import Physics


def _V_field(c, x, y, delta, amp=0.0, n=4, phase=-math.pi / 2):
    """Heavy-fluid volume fraction with a tanh profile about eta(y) = Lx/2 + amp cos(n y + phase)."""
    X, Yg = np.meshgrid(x, y, indexing="ij")
    eta = 0.5 * c.Lx + amp * np.cos(n * Yg + phase)
    return 0.5 * (1.0 + np.tanh((X - eta) / delta))


def _record(c, x, y, V):
    Y = R.mass_frac(V, c)
    one = np.ones_like(Y)
    return R.snapshot_record(x, y, one, 0 * Y, 0 * Y, one, Y, c)


def test_consts_match_physics():
    phys, c = Physics(), R.consts()
    for k in ("Lx", "Ly", "gx", "rho_h", "rho_l", "At", "lambda0"):
        assert abs(getattr(phys, k) - getattr(c, k)) < 1e-14, k


def test_vol_frac_roundtrip():
    c = R.consts()
    Y = np.linspace(0, 1, 11)
    assert np.allclose(R.mass_frac(R.vol_frac(Y, c), c), Y)
    assert abs(R.vol_frac(np.array(0.75), c) - 0.5) < 1e-14  # Y_h = 3/4 is V_h = 1/2 for M_h/M_l = 3


def test_widths_of_flat_tanh_layer():
    c = R.consts()
    x = np.linspace(0, c.Lx, 40001)
    y = np.arange(8) * c.Ly / 8
    delta = 0.2
    s, prof, eta = _record(c, x, y, _V_field(c, x, y, delta))
    assert abs(s["W"] - 0.5 * delta) < 1e-6  # int (1/4) sech^2(x / delta) dx = delta / 2
    assert abs(s["h"] - 3.0 * delta) < 1e-5
    assert abs(s["h_C"] - 2.0 * math.log(2.0) * delta) < 1e-5
    hb1 = math.atanh(0.98) * delta  # height of Vbar = 0.99 above the center of the layer
    assert abs(s["hb1"] - hb1) < 1e-5 and abs(s["hs1"] - hb1) < 1e-5
    assert abs(s["Theta"] - 1.0) < 1e-9 and abs(s["Xi"] - 1.0) < 1e-9 and abs(s["segregation"]) < 1e-9
    assert np.allclose(eta, 0.5 * c.Lx, atol=1e-9)


def test_column_height_modes_and_tips():
    c = R.consts()
    x, y = R.grid(c, 280)
    amp = 0.5
    V = _V_field(c, x, y, 2 * c.Lx / 256, amp=amp)
    s, prof, eta = _record(c, x, y, V)
    cm = R.mode_spectrum(eta)[0]
    assert abs(abs(cm[4]) - amp) < 1e-9 and abs(np.angle(cm[4]) + math.pi / 2) < 1e-9
    assert abs(cm[0] - 0.5 * c.Lx) < 1e-9 and np.abs(cm[[1, 2, 3, 5, 6, 8]]).max() < 1e-9
    assert abs(s["a_b"] - amp) < 2e-3 and abs(s["a_s"] - amp) < 2e-3
    assert s["Theta"] < 0.2 and s["segregation"] > 0.5


def test_hydrostatic_state_energetics():
    phys = Physics()
    x, y = R.grid(phys, 140)
    import torch
    X, Yg = np.meshgrid(x, y, indexing="ij")
    q = phys.initial_state(torch.tensor(X), torch.tensor(Yg))
    rho, u, v, p, Y = (a.numpy() for a in q)
    s, prof, eta = R.snapshot_record(x, y, rho, u, v, p, Y, phys)
    assert s["K"] == 0.0 and s["mach"] == 0.0 and s["Py"] == 0.0 and s["enstrophy"] == 0.0
    M = phys.Ly * R.trapz(rho.mean(1), x)
    assert abs(s["M"] - M) < 1e-12 and 0.2 < s["Mh"] / s["M"] < 0.9
    # h_Y4 = 4 int Ybar (1 - Ybar) dx of the default initial interface
    assert abs(s["h_Y4"] - 0.826) < 2e-3, s["h_Y4"]


def test_time_derivative_even_reflection():
    t = np.linspace(0, 100, 201)
    h = 0.3 + 0.002 * t ** 2
    d = R.time_derivative(t, h, win_time=5.0)
    assert np.allclose(d, 0.004 * t, atol=1e-10)  # exact for a quadratic, including t = 0


def test_growth_series_alpha_fit_and_froude_identity():
    c = R.consts()
    t = np.linspace(0, 100, 201)
    alpha, tv = 0.04, -12.0
    h = alpha * c.At * abs(c.gx) * (t - tv) ** 2
    g = R.growth_series(t, h, c.At, c.gx, fit=(50, 100))
    assert abs(g["alpha_fit"] - alpha) < 1e-10 and abs(g["t_virtual"] - tv) < 1e-8
    late = t > 20
    assert np.allclose(g["alpha"][late], alpha, rtol=1e-8)
    assert np.allclose(g["Fr"][late], 2 * np.sqrt(g["alpha"][late]), rtol=1e-12)


def test_series_from_records_shapes_and_drifts():
    c = R.consts()
    x, y = R.grid(c, 140)
    t = np.arange(0, 10.01, 0.5)
    recs = [_record(c, x, y, _V_field(c, x, y, 0.1 + 0.01 * ti, amp=0.3 + 0.02 * ti)) for ti in t]
    S, P, E = zip(*recs)
    s = R.series_from_records(t, S, P, E, c)
    assert s["mode_amp"].shape == (t.size, y.size // 2 + 1)
    assert np.allclose(s["mode_amp"][:, 4], 0.3 + 0.02 * t, atol=1e-6)
    assert np.allclose(s["mass_drift"], 0.0) and s["h"].shape == t.shape
    assert np.all(np.isfinite(s["Fr_b"]))


def test_width_integral_of_a_tanh_profile():
    phys = Physics()
    x = np.linspace(0, phys.Lx, 20001)
    delta = 0.2
    Yb = 0.5 * (1 + np.tanh((x - 0.5 * phys.Lx) / delta))
    assert abs(D.width_integral(Yb, x) - 2 * delta) < 1e-6
