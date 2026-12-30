"""Mixing measures of one field snapshot (numpy only), the same for the neural solver and pyranda.

Fields are [nx, ny] on the pyranda grid (x with both walls, y periodic without the end point), averages < > are over y,
and V is the heavy-gas volume fraction. The layer is 0.01 < Vbar < 0.99, and the center plane x_c is at Vbar = 1/2.
"""
from __future__ import annotations

import numpy as np

from . import rtdiag as R


def _ddy(f, y):
    return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2.0 * (y[1] - y[0]))


def _ddx(f, x):
    return np.gradient(f, x, axis=0, edge_order=2)


def contour_length(x, y, F, level=0.5):
    """Length of the F = level line on the grid (marching squares, periodic in y)."""
    Fw = np.concatenate([F, F[:, :1]], axis=1)  # periodic wrap in y
    yw = np.concatenate([y, [y[0] + (y[1] - y[0]) * y.size]])
    a, b, c_, d = Fw[:-1, :-1], Fw[1:, :-1], Fw[:-1, 1:], Fw[1:, 1:]  # (i,j) (i+1,j) (i,j+1) (i+1,j+1)
    X0, X1 = x[:-1, None], x[1:, None]
    Y0, Y1 = yw[None, :-1], yw[None, 1:]

    def cross(va, vb):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (level - va) / (vb - va)
        ok = (va >= level) != (vb >= level)  # nodes equal to the level count as inside
        return np.where(ok, t, np.nan)

    t0, t1, t2, t3 = cross(a, b), cross(c_, d), cross(a, c_), cross(b, d)  # bottom, top, left, right edges
    P = [(X0 + t0 * (X1 - X0), Y0 + 0 * t0), (X0 + t1 * (X1 - X0), Y1 + 0 * t1),
         (X0 + 0 * t2, Y0 + t2 * (Y1 - Y0)), (X1 + 0 * t3, Y0 + t3 * (Y1 - Y0))]
    has = np.stack([np.isfinite(t) for t in (t0, t1, t2, t3)])
    n = has.sum(0)
    seg = lambda p, q: np.hypot(p[0] - q[0], p[1] - q[1])
    L = 0.0
    # two crossings: one segment between them
    two = n == 2
    for i in range(4):
        for j in range(i + 1, 4):
            m = two & has[i] & has[j]
            if m.any():
                L += float(np.nansum(np.where(m, seg(P[i], P[j]), 0.0)))
    # saddles: pair the crossings around the corners cut off by the center value
    four = n == 4
    if four.any():
        diag = (a >= level) == (0.25 * (a + b + c_ + d) >= level)  # a and d connected through the center
        l1 = seg(P[0], P[3]) + seg(P[2], P[1])  # cut off corners b and c
        l2 = seg(P[0], P[2]) + seg(P[3], P[1])  # cut off corners a and d
        L += float(np.sum(np.where(four & diag, l1, 0.0)) + np.sum(np.where(four & ~diag, l2, 0.0)))
    return L


def vorticity(x, y, u, v):
    """omega_z = dv/dx - du/dy (x vertical, y periodic) by second-order differences."""
    return _ddx(v, x) - _ddy(u, y)


def snapshot_mixing(x, y, rho, u, v, Y, c, nbins: int = 40):
    V = R.vol_frac(Y, c)
    Vb = V.mean(1)
    lo = R._outer_cross(x, Vb, 0.01, from_top=False)
    hi = R._outer_cross(x, Vb, 0.99, from_top=True)
    lo = x[0] if not np.isfinite(lo) else lo
    hi = x[-1] if not np.isfinite(hi) else hi
    layer = (x >= lo) & (x <= hi)
    xc = R._outer_cross(x, Vb, 0.5, from_top=False)
    xc = 0.5 * c.Lx if not np.isfinite(xc) else xc
    if not layer.any():  # the two rows around the center plane
        ic = int(np.clip(np.searchsorted(x, xc), 1, x.size - 1))
        layer[ic - 1:ic + 1] = True
    Vl = V[layer]
    edges = np.linspace(0.0, 1.0, nbins + 1)
    # clipped because np.histogram drops the slight overshoots beyond [0, 1] and renormalizes the rest
    pdf_layer, _ = np.histogram(np.clip(Vl, 0.0, 1.0), bins=edges, density=True)
    mixed = float(np.mean((Vl > 0.1) & (Vl < 0.9)))
    spec = (np.abs(R.mode_spectrum(Vl - Vl.mean(1, keepdims=True))) ** 2).mean(0)  # lateral spectrum |c_m|^2, layer mean
    # b = <rho><1/rho> - 1 (Besnard et al. 1992), mass flux a_x = <rho'u'>/<rho> (Livescu and Ristorcelli 2008), and
    # Favre stresses R_xx and R_yy
    rb = rho.mean(1)
    b = rb * (1.0 / rho).mean(1) - 1.0
    ax = ((rho - rb[:, None]) * (u - u.mean(1)[:, None])).mean(1) / rb
    ut = (rho * u).mean(1) / rb  # Favre means
    vt = (rho * v).mean(1) / rb
    Rxx = (rho * (u - ut[:, None]) ** 2).mean(1) / rb
    Ryy = (rho * (v - vt[:, None]) ** 2).mean(1) / rb
    return {"layer": (float(lo), float(hi)), "pdf_edges": edges, "pdf_layer": pdf_layer,
            "mixed_fraction": mixed, "spec_layer": spec, "b": b, "a_x": ax, "R_xx": Rxx, "R_yy": Ryy,
            "interface_length": contour_length(x, y, V, 0.5) / c.Ly}  # of the V = 1/2 line
