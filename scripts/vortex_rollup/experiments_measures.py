"""Loader of the networks and measures of the growth and the vortex roll-up, shared by the experiment scripts.

The same measures serve the neural solvers and the iLES. They give the series of a whole record, and the folds, the
interface length, and the widths of a single Y_h field.
"""
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("RTPINN_DATA") or CODE).resolve()  # the folder that holds results/
sys.path.insert(0, str(CODE))

import numpy as np  # noqa: E402

from rtpinn import mixing as MX  # noqa: E402
from rtpinn import rtdiag as R  # noqa: E402
from rtpinn.figs import common as C  # noqa: E402
from rtpinn.reference import load_pyranda  # noqa: E402

ILES = ("N280", "N560", "N1120")
QUANT = ("h", "hdot", "a_b", "a_s", "Theta", "theta_Y", "a4", "h_V", "hdot_V", "alpha", "Fr_b", "Xi")
MIX_LO, MIX_HI = 0.05, 0.95  # range of Y_h that counts as mixed in A_mix
# definitions for the json files
DEFINITIONS = {
    "h": "4 int Ybar (1 - Ybar) dx",
    "h_V": "6 int Vbar (1 - Vbar) dx, V_h = volume fraction",
    "hdot": "dh/dt, cubic Savitzky-Golay derivative over 5 time units, h even in time at t = 0",
    "a_b, a_s": "distance of the highest and the lowest V_h = 1/2 point from L_x/2",
    "Theta": "int mean(V_h V_l) dx / int Vbar (1 - Vbar) dx",
    "theta_Y": "int mean(Y_h Y_l) dx / int Ybar (1 - Ybar) dx",
    "a4": "|c_4| of the column height L_x - int V_h dx over the initial amplitude",
    "f_fold3, f_fold5": "share of the columns that cross Y_h = 1/2 at least 3 times (overhang) and 5 times (curl)",
    "Lc_Y": "length of the Y_h = 1/2 line over L_y",
    "A_mix": "area with 0.05 < Y_h < 0.95 over L_y"}


def finite(o):
    """Copy of a nested structure for json, with NaN and inf as None and numpy types as Python types."""
    if isinstance(o, dict):
        return {k: finite(v) for k, v in o.items()}
    if isinstance(o, np.ndarray):
        o = o.tolist()
    if isinstance(o, (list, tuple)):
        return [finite(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    return None if isinstance(o, float) and not np.isfinite(o) else o


# ---- networks ----
def load_network(name):
    """(model, physics, source of the weights) of a marching solver or a single network in results/growth, or of an
    inverse network in results/inverse. The physics of an inverse network hold the true initial interface."""
    # imported here because the scripts without a network need no torch
    from rtpinn.chain import is_chain, load_chain, load_window
    from rtpinn.inverse import load_inverse, truth_physics
    folder = ROOT / "results" / "growth" / name
    if is_chain(folder):
        model = load_chain(folder)
        return model, model.phys, model.src
    if folder.exists():
        cfg, model, src = load_window(folder)
        return model, cfg.physics, src
    cfg, icfg, model, _ = load_inverse(ROOT / "results" / "inverse" / name)
    icfg.truth_path = ROOT / icfg.truth_path
    return model, truth_physics(icfg, cfg.physics), "final"


# ---- cases ----
def pinn_cases(runs):
    """{training: Case} of the folders {training: path from ROOT}, which must have the same physics. The tips a_b and
    a_s are those of eval.npz (n = 140), although the figure cache holds some on a finer grid."""
    cases = {k: C.case_from_dir(ROOT / v) for k, v in runs.items()}
    ref = vars(next(iter(cases.values())).phys)
    for k, c in cases.items():
        diff = [q for q in ref if q not in ("t_min", "t_max") and repr(vars(c.phys).get(q)) != repr(ref[q])]
        assert not diff, (k, diff)
        for q in ("tips_t", "tips_a_b", "tips_a_s", "tips_n_pts"):
            c.d.pop(q, None)
    return cases


def iles_cases_std(phys):
    """{name: Case} of the single-mode iLES N280, N560, and N1120, each from its own folder. common.iles_cases takes
    the simulation that continues N1120 instead."""
    out = {}
    for k in ILES:
        rd = C.PYRANDA_ROOT / f"RT_2D_{k}"
        status, perf = C._iles_status(rd)
        assert status in C.ILES_ENDED, (rd.name, status)
        c = C.Case(k, load_pyranda(rd, phys), "0.3", "iles", rd, phys=phys)
        c.status, c.run_t_end = status, float(perf["t_end"])
        out[k] = c
    return out


def sources(cases):
    """{solver: folder, from ROOT} of the cases."""
    return {k: Path(c.path).relative_to(ROOT).as_posix() for k, c in cases.items()}


# ---- series ----
def series_of(c, t_end):
    """Growth series of a Case in solver units, with the record cut at t_end before the derivative. h and theta_Y come
    from Y_h, and h_V, Theta, and the tips a_b and a_s from the volume fraction V_h. a4 is relative to a_0."""
    d = c.d
    sY = C.comp_series(d, c.phys, comp="Y", t_end=t_end)
    sV = C.comp_series(d, c.phys, comp="V", t_end=t_end)
    sel = np.asarray(d["t"], float) <= t_end + 1e-9
    a0 = abs(float(c.phys.modes[0][1]))
    out = {"t": sY["t"], **{q: sY[q] for q in ("h", "hdot", "alpha", "a_b", "a_s", "Fr_b")}, "theta_Y": sY["theta"],
           "h_V": sV["h"], "hdot_V": sV["hdot"], "Theta": np.asarray(d["Theta"], float)[sel],
           "Xi": np.asarray(d["Xi"], float)[sel], "a4": np.asarray(d["mode_amp"], float)[sel, 4] / a0}
    dth = float(np.nanmax(np.abs(out["Theta"] - sV["theta"])))  # the stored Theta is that of V_h
    assert dth < 1e-10, (c.name, dth)
    return out


def on_grid(s, t_grid):
    """Series values at the times t_grid, NaN where the record has none."""
    idx = {round(float(v), 6): i for i, v in enumerate(s["t"])}
    pos = [idx.get(round(float(v), 6)) for v in t_grid]
    return {k: np.array([np.asarray(s[k], float)[i] if i is not None else np.nan for i in pos]) for k in QUANT}


# ---- fields ----
def regrid(xs, ys, F, xd, yd):
    """F [nx, ny] at the points of the coarser grid (xd, yd), whose y nodes are a subset of ys, linear in x."""
    if len(xs) == len(xd) and len(ys) == len(yd) and np.allclose(xs, xd) and np.allclose(ys, yd):
        return np.asarray(F, float)
    s = int(round(len(ys) / len(yd)))
    if s < 1 or not np.allclose(ys[::s], yd, atol=1e-12):
        raise ValueError("y nodes are not nested")
    G = np.asarray(F, float)[:, ::s]
    j = np.clip(np.searchsorted(xs, xd, side="right") - 1, 0, len(xs) - 2)
    w = (xd - xs[j]) / (xs[j + 1] - xs[j])
    return (1.0 - w)[:, None] * G[j] + w[:, None] * G[j + 1]


def macro_from_Y(x, y, Y, phys):
    """Widths, tips, mixing fractions, and a4 of one Y_h field (rtdiag.snapshot_record with rho = p = 1, u = v = 0)."""
    one = np.ones_like(Y)
    s, prof, eta = R.snapshot_record(x, y, one, 0 * one, 0 * one, one, Y, phys)
    a0 = abs(float(phys.modes[0][1]))
    Yb = prof["Ybar"]
    den = R.trapz(Yb * (1.0 - Yb), x)
    return {"h": s["h_Y4"], "h_V": s["h"], "a_b": s["a_b"], "a_s": s["a_s"], "Theta": s["Theta"],
            "theta_Y": float(R.trapz(prof["YYbar"], x) / max(den, 1e-300)),
            "a4": float(np.abs(R.mode_spectrum(eta)[0])[4] / a0)}


def crossings(F, level):
    """Number of crossings of F = level in each column (fixed y). A node at the level counts as inside."""
    up = F >= level
    return (up[:-1] != up[1:]).sum(0)


def vortex_rollup_measures(x, y, Y, phys):
    """Measures of one Y_h field: length over L_y of the 1/2 iso-lines (Lc_Y, Lc_V), mixed area per width (A_mix), mixed
    share of the layer (f_m), mean and largest number of crossings of 1/2 per column (n_cross, n_cross_max), and shares
    of columns with at least 3 (f_fold3, overhang) or 5 (f_fold5, curl) crossings. The suffix _V stands for V_h."""
    V = R.vol_frac(Y, phys)
    Ly = float(phys.Ly)
    nY, nV = crossings(Y, 0.5), crossings(V, 0.5)
    ind = ((Y > MIX_LO) & (Y < MIX_HI)).astype(float)
    Vb = V.mean(1)
    lo = R._outer_cross(x, Vb, 0.01, from_top=False)
    hi = R._outer_cross(x, Vb, 0.99, from_top=True)
    lo = x[0] if not np.isfinite(lo) else lo
    hi = x[-1] if not np.isfinite(hi) else hi
    Vl = V[(x >= lo) & (x <= hi)]
    return {"Lc_V": MX.contour_length(x, y, V, 0.5) / Ly, "Lc_Y": MX.contour_length(x, y, Y, 0.5) / Ly,
            "A_mix": float(R.trapz(ind.mean(1), x)), "f_m": float(np.mean((Vl > 0.1) & (Vl < 0.9))),
            "n_cross": float(nY.mean()), "f_fold3": float(np.mean(nY >= 3)), "f_fold5": float(np.mean(nY >= 5)),
            "f_fold3_V": float(np.mean(nV >= 3)), "f_fold5_V": float(np.mean(nV >= 5)), "n_cross_max": int(nY.max())}
