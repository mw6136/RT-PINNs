"""Tests for rtpinn.mixing on analytic fields."""
import math

import numpy as np

from rtpinn import mixing as MX
from rtpinn import rtdiag as R


def _fields(c, x, y, eta, delta):
    X, Yg = np.meshgrid(x, y, indexing="ij")
    V = 0.5 * (1.0 + np.tanh((X - eta(Yg)) / delta))
    Y = R.mass_frac(V, c)
    one = np.ones_like(V)
    return X, Yg, V, Y, one


def test_interface_length():
    c = R.consts()
    x = np.linspace(0, c.Lx, 2401)
    y = np.arange(512) * c.Ly / 512
    # a flat layer has L_c / Ly = 1
    _, _, V, Y, one = _fields(c, x, y, lambda yy: 0.5 * c.Lx + 0 * yy, 0.05)
    m = MX.snapshot_mixing(x, y, one, 0 * one, 0 * one, Y, c)
    assert abs(m["interface_length"] - 1.0) < 0.01, m["interface_length"]
    # a sinusoid a sin(4 y) has the arc length mean sqrt(1 + (4 a cos 4y)^2) per unit width
    a = 0.3
    _, _, V, Y, one = _fields(c, x, y, lambda yy: 0.5 * c.Lx + a * np.sin(4 * yy), 0.03)
    m = MX.snapshot_mixing(x, y, one, 0 * one, 0 * one, Y, c)
    ys = np.linspace(0, 2 * math.pi, 200001)
    exact = np.mean(np.sqrt(1 + (4 * a * np.cos(4 * ys)) ** 2))
    assert abs(m["interface_length"] / exact - 1.0) < 0.02, (m["interface_length"], exact)


def test_pdf_spectrum_and_second_moments():
    c = R.consts()
    x = np.linspace(0, c.Lx, 801)
    y = np.arange(256) * c.Ly / 256
    X, Yg = np.meshgrid(x, y, indexing="ij")
    # a linear layer of width 3 with the lateral modulation 0.1 cos(4 y), clipped to [0, 1]
    V = np.clip(0.5 + (X - 0.5 * c.Lx) / 3.0 + 0.1 * np.cos(4 * Yg), 0.0, 1.0)
    Y = R.mass_frac(V, c)
    rho = 2.0 + 0.5 * np.cos(4 * Yg)
    u = 0.02 * np.cos(4 * Yg)
    m = MX.snapshot_mixing(x, y, rho, u, 0 * u, Y, c)
    widths = np.diff(m["pdf_edges"])
    assert abs(np.sum(m["pdf_layer"] * widths) - 1.0) < 1e-12
    assert np.argmax(m["spec_layer"]) == 4
    # b = <rho><1/rho> - 1, where <1/rho> = 1/sqrt(4 - 0.25) for rho = 2 + 0.5 cos(4 y)
    assert abs(m["b"][400] - (2.0 / math.sqrt(3.75) - 1.0)) < 1e-10
    # a_x = <rho'u'>/<rho> = 0.5 * 0.02 / 2 / 2
    assert abs(m["a_x"][400] - 0.5 * 0.02 / 2 / 2.0) < 1e-12
    assert np.max(np.abs(m["R_yy"])) < 1e-14 and m["R_xx"][400] > 1e-4  # all fluctuating kinetic energy is vertical
    # no correlations at uniform density
    one = np.ones_like(V)
    m0 = MX.snapshot_mixing(x, y, 2 * one, 0 * one, 0 * one, Y, c)
    assert np.max(np.abs(m0["b"])) < 1e-14 and np.max(np.abs(m0["a_x"])) < 1e-14


def test_pdf_counts_overshooting_cells():
    """Cells with V_h slightly outside [0, 1] count in the end bins of the PDF."""
    c = R.consts()
    x = np.linspace(0, c.Lx, 401)
    y = np.arange(64) * c.Ly / 64
    X, Yg = np.meshgrid(x, y, indexing="ij")
    Y = np.clip(0.5 + (X - 0.5 * c.Lx) / 2.0 + 0.1 * np.cos(4 * Yg), 0.0, 1.0)
    Yo = np.where(Y >= 1.0, 1.0 + 5e-4, np.where(Y <= 0.0, -5e-4, Y))  # overshoots where the ramp is clipped
    one = np.ones_like(Y)
    m = MX.snapshot_mixing(x, y, one, 0 * one, 0 * one, Yo, c)
    V = R.vol_frac(Yo, c)
    lo, hi = m["layer"]
    Vl = V[(x >= lo) & (x <= hi)]
    assert (Vl > 1.0).any() and (Vl < 0.0).any(), "the layer holds overshooting cells"
    ref, _ = np.histogram(np.clip(Vl, 0.0, 1.0), bins=m["pdf_edges"], density=True)
    np.testing.assert_allclose(m["pdf_layer"], ref, rtol=0, atol=1e-12)
    dropped, _ = np.histogram(Vl, bins=m["pdf_edges"], density=True)
    assert not np.allclose(dropped, ref), "the in-range cells alone, renormalized, give another PDF"


def test_vorticity_of_solid_rotation_like_field():
    c = R.consts()
    x = np.linspace(0, c.Lx, 401)
    y = np.arange(128) * c.Ly / 128
    X, Yg = np.meshgrid(x, y, indexing="ij")
    u = np.sin(Yg)               # du/dy = cos y
    v = 0.5 * X                  # dv/dx = 0.5
    w = MX.vorticity(x, y, u, v)
    assert np.max(np.abs(w - (0.5 - np.cos(Yg)))) < 1e-3
