"""Mixing-layer diagnostics in numpy and scipy (no torch), shared by the neural solver and the iLES.

V_h is the heavy-gas volume fraction, Vbar the y-average, and W = int Vbar (1 - Vbar) dx. The layer width is h = 6 W
(Andrews and Spalding 1990), the product width h_C = int 2 min(Vbar, 1 - Vbar) dx (Cook et al. 2004), and the bubble
and spike heights hb and hs lie where Vbar is 1 % or 5 % away from the pure gas (Dimonte et al. 2004).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

try:
    from numpy import trapezoid as _trapz
except ImportError:  # numpy < 2
    from numpy import trapz as _trapz

SCALAR_KEYS = ("W", "h", "h_C", "h_Y4", "hb1", "hs1", "hb5", "hs5", "a_b", "a_s", "Theta", "Xi",
               "K", "Kx", "Ky", "PE", "Eint", "Etot", "M", "Mh", "Py", "mach", "enstrophy",
               "rho_rms_mid", "segregation")
PROFILE_KEYS = ("Vbar", "VVbar", "Ybar", "YYbar", "rho_bar", "p_bar", "u_bar", "v_bar", "ke_bar", "rhou_bar")

# initial interfaces eta(y) = Lx/2 + sum_m a_m cos(m y + phi_m) as [[m, a_m, phi_m], ...], used by both solvers
IC_CASES = {
    "single": [[4, 0.5, -math.pi / 2]],                                    # 0.5 sin(4 y), k a0 = 2
    "mm": [[2, 0.08, 0.7], [3, 0.06, -2.1], [5, 0.05, 1.3], [7, 0.04, -0.4]],  # multi-mode, k a <= 0.28
}


def consts(**kw):
    """Problem constants as a namespace with the attribute names of physics.Physics."""
    c = dict(Lx=2.8 * math.pi, Ly=2.0 * math.pi, gx=-0.01, mw_h=3.0, mw_l=1.0, cp_h=1.4, cv_h=1.0,
             cp_l=1.4, cv_l=1.0, R_univ=1.0, T0=1.0, p_ref=1.0, n_mode=4)
    c.update(kw)
    ns = SimpleNamespace(**c)
    ns.rho_h = ns.p_ref * ns.mw_h / (ns.R_univ * ns.T0)
    ns.rho_l = ns.p_ref * ns.mw_l / (ns.R_univ * ns.T0)
    ns.At = (ns.rho_h - ns.rho_l) / (ns.rho_h + ns.rho_l)
    ns.lambda0 = ns.Ly / ns.n_mode
    return ns


def trapz(f, x, axis=-1):
    return _trapz(f, x, axis=axis)


def grid(c, n_pts: int = 280):
    """(x, y) of the iLES grid: Nx = 7 N / 5 nodes on [0, Lx] (both walls), Ny = N periodic nodes j Ly / N."""
    nx, ny = 7 * int(n_pts) // 5, int(n_pts)
    return np.linspace(0.0, c.Lx, nx), np.arange(ny) * (c.Ly / ny)


def vol_frac(Y, c):
    a = Y / c.mw_h
    return a / (a + (1.0 - Y) / c.mw_l)


def mass_frac(V, c):
    """Inverse of vol_frac."""
    a = V * c.mw_h
    return a / (a + (1.0 - V) * c.mw_l)


def eta_of(modes, Lx):
    """Interface function y -> Lx/2 + sum_m a_m cos(m y + phi_m) of a mode list."""
    return lambda y: 0.5 * Lx + sum(a * np.cos(m * np.asarray(y) + ph) for m, a, ph in modes)


def mean_hydrostatic_log_pressure(Lx, Ly, eta_fn, delta, R_h, R_l, gx, T0=1.0, p_ref=1.0, nx=4097, nq=256):
    """(x, ln p0, d ln p0/dx) of the 'mean' initial pressure, d ln p0/dx = gx mean_y(1/R) / T0 with p0 = p_ref at Lx/2.
    The numpy version of Physics.mean_log_pressure, to be evaluated with hermite."""
    xg = np.linspace(0.0, Lx, nx)
    yq = np.arange(nq) * (Ly / nq)
    Y = 0.5 * (1.0 + np.tanh((xg[:, None] - np.asarray(eta_fn(yq))[None, :]) / delta))
    f = gx * (1.0 / (Y * R_h + (1.0 - Y) * R_l)).mean(1) / T0
    h = Lx / (nx - 1)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * h)])
    return xg, math.log(p_ref) + cum - cum[(nx - 1) // 2], f


def hermite(X, xg, v, dv):
    """Cubic Hermite interpolation of tabulated values v and slopes dv on the uniform grid xg."""
    X = np.asarray(X, float)
    h = xg[1] - xg[0]
    s = np.clip((X - xg[0]) / h, 0.0, xg.size - 1.0)
    i = np.minimum(np.floor(s).astype(int), xg.size - 2)
    w = s - i
    w2, w3 = w * w, w * w * w
    return ((2 * w3 - 3 * w2 + 1) * v[i] + (w3 - 2 * w2 + w) * h * dv[i]
            + (-2 * w3 + 3 * w2) * v[i + 1] + (w3 - w2) * h * dv[i + 1])


# ---- one snapshot ----
def _outer_cross(x, F, level, from_top):
    """Outermost crossing of a mean profile with `level` (linear interpolation; nan if none)."""
    if from_top:
        idx = np.nonzero(F < level)[0]
        if idx.size == 0 or idx[-1] == x.size - 1:
            return np.nan
        j = idx[-1]
        return x[j] + (level - F[j]) * (x[j + 1] - x[j]) / (F[j + 1] - F[j])
    idx = np.nonzero(F > level)[0]
    if idx.size == 0 or idx[0] == 0:
        return np.nan
    j = idx[0]
    return x[j - 1] + (level - F[j - 1]) * (x[j] - x[j - 1]) / (F[j] - F[j - 1])


def _crossings(x, F, level=0.5):
    """Heights at which F crosses `level` [nx - 1, ny], linear between the nodes of a column, NaN without a crossing."""
    s = F - level
    m = (s[:-1] * s[1:] <= 0) & (F[:-1] != F[1:])
    with np.errstate(invalid="ignore", divide="ignore"):
        xc = x[:-1, None] + (level - F[:-1]) * (x[1:, None] - x[:-1, None]) / (F[1:] - F[:-1])
    return np.where(m, xc, np.nan)


def _contour_extremes(x, F, level=0.5):
    """Highest and lowest x of the F = level crossings over all columns (bubble and spike tips)."""
    xc = _crossings(x, F, level)
    if np.all(np.isnan(xc)):
        return np.nan, np.nan
    return float(np.nanmax(xc)), float(np.nanmin(xc))


def snapshot_record(x, y, rho, u, v, p, Y, c):
    """(scalars, profiles, eta_c) of one snapshot with fields [nx, ny], with heights measured from Lx/2.
    hb and hs are the threshold heights of Vbar, a_b and a_s the bubble and spike tips of the V_h = 1/2 contour, and
    eta_c(y) = Lx - int V_h dx is the column height."""
    x0 = 0.5 * c.Lx
    g = abs(c.gx)
    V = vol_frac(Y, c)
    Vl = 1.0 - V
    Vb, Yb = V.mean(1), Y.mean(1)
    cp = Y * c.cp_h + (1.0 - Y) * c.cp_l
    cv = Y * c.cv_h + (1.0 - Y) * c.cv_l
    gamma = cp / cv
    area = lambda f: c.Ly * trapz(f.mean(1), x)          # integral over the domain, y periodic
    s = {}
    W = trapz(Vb * (1.0 - Vb), x)
    s["W"], s["h"] = W, 6.0 * W
    s["h_C"] = trapz(2.0 * np.minimum(Vb, 1.0 - Vb), x)
    s["h_Y4"] = 4.0 * trapz(Yb * (1.0 - Yb), x)
    for eps, tag in ((0.01, "1"), (0.05, "5")):
        s["hb" + tag] = _outer_cross(x, Vb, 1.0 - eps, True) - x0
        s["hs" + tag] = x0 - _outer_cross(x, Vb, eps, False)
    xmax, xmin = _contour_extremes(x, V, 0.5)
    s["a_b"], s["a_s"] = xmax - x0, x0 - xmin
    VV = (V * Vl).mean(1)
    s["Theta"] = trapz(VV, x) / max(W, 1e-300)
    s["Xi"] = trapz((2.0 * np.minimum(V, Vl)).mean(1), x) / max(s["h_C"], 1e-300)
    ke = 0.5 * rho * (u * u + v * v)
    s["K"] = area(ke)
    s["Kx"] = area(0.5 * rho * u * u)
    s["Ky"] = area(0.5 * rho * v * v)
    s["PE"] = area(rho * g * x[:, None])
    s["Eint"] = area(p / (gamma - 1.0))
    s["Etot"] = s["K"] + s["PE"] + s["Eint"]
    s["M"] = area(rho)
    s["Mh"] = area(rho * Y)
    s["Py"] = area(rho * v)
    s["mach"] = float(np.max(np.sqrt((u * u + v * v) * rho / (gamma * p))))
    dvdx = np.gradient(v, x, axis=0, edge_order=2)
    dudy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2.0 * (y[1] - y[0]))
    s["enstrophy"] = area(0.5 * (dvdx - dudy) ** 2)
    i0 = int(np.argmin(np.abs(x - x0)))
    rb = rho.mean(1)
    s["rho_rms_mid"] = float(np.sqrt(((rho[i0] - rb[i0]) ** 2).mean()) / rb[i0])
    s["segregation"] = trapz((V * V).mean(1) - Vb ** 2, x) / max(W, 1e-300)
    prof = {"Vbar": Vb, "VVbar": VV, "Ybar": Yb, "YYbar": (Y * (1.0 - Y)).mean(1), "rho_bar": rb,
            "p_bar": p.mean(1), "u_bar": u.mean(1), "v_bar": v.mean(1), "ke_bar": ke.mean(1),
            "rhou_bar": (rho * u).mean(1)}
    eta_c = x[-1] - trapz(V, x, axis=0)
    return {k: float(s[k]) for k in SCALAR_KEYS}, prof, eta_c


def mode_spectrum(eta_c):
    """Complex coefficients c_m (eta_c = sum_m |c_m| cos(m k_1 y + arg c_m)); c_0 is the mean."""
    eta_c = np.atleast_2d(eta_c)
    cm = 2.0 * np.fft.rfft(eta_c, axis=-1) / eta_c.shape[-1]
    cm[..., 0] *= 0.5
    return cm


# ---- growth ----
def time_derivative(t, f, win_time: float = 5.0, poly: int = 3):
    """Savitzky-Golay derivative on uniform times, with a window of win_time.
    A flow that starts from rest is even in time, so f is reflected about t = 0."""
    from scipy.signal import savgol_filter

    t = np.asarray(t, float)
    f = np.asarray(f, float)
    dt = np.diff(t)
    if dt.size == 0:
        return np.zeros_like(f)
    if not np.allclose(dt, dt[0], rtol=1e-6, atol=1e-9):
        raise ValueError("time_derivative needs uniformly sampled times")
    dt = dt[0]
    win = max(int(round(win_time / dt)) | 1, (poly + 2) | 1)
    if abs(t[0]) < 1e-12 and f.size > 1:
        ext = np.concatenate([f[:0:-1], f])
        if win > ext.size:
            return np.gradient(f, t)
        return savgol_filter(ext, win, poly, deriv=1, delta=dt, mode="interp")[f.size - 1:]
    if win > f.size:
        return np.gradient(f, t)
    return savgol_filter(f, win, poly, deriv=1, delta=dt, mode="interp")


def growth_series(t, h, At: float, g: float, win_time: float = 5.0, fit=None):
    """hdot, alpha = hdot^2 / (4 At g h), and Fr = hdot / sqrt(At g h).
    With fit = (t0, t1), also alpha_fit and t_virtual of sqrt(h) = sqrt(alpha At g) (t - t_virtual) on that window."""
    g = abs(g)
    h = np.asarray(h, float)
    hd = time_derivative(t, h, win_time)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {"hdot": hd, "alpha": np.where(h > 0, hd ** 2 / (4.0 * At * g * h), np.nan),
               "Fr": np.where(h > 0, hd / np.sqrt(At * g * np.maximum(h, 1e-300)), np.nan)}
    if fit is not None:
        t = np.asarray(t, float)
        sel = (t >= fit[0]) & (t <= fit[1]) & np.isfinite(h) & (h > 0)
        if sel.sum() >= 3:
            s, b = np.polyfit(math.sqrt(At * g) * t[sel], np.sqrt(h[sel]), 1)
            out["alpha_fit"] = float(s * s)
            out["t_virtual"] = float(-b / (s * math.sqrt(At * g)))
    return out


def series_from_arrays(t, S, P, E, c, win_time: float = 5.0, fit=(50.0, 100.0)):
    """All time series from the stacked records S {scalar: [nt]}, P {profile: [nt, nx]}, and E = eta_c [nt, ny].
    Adds the growth coefficients, the tip Froude numbers, the interface modes, and the mass and energy errors."""
    t = np.asarray(t, float)
    out = {"t": t, **{k: np.asarray(v, float) for k, v in S.items()}, **{k: np.asarray(v) for k, v in P.items()}}
    E = np.asarray(E, float)
    out["eta_c"] = E
    At, g = c.At, abs(c.gx)
    use_fit = fit if (fit is not None and t[-1] >= fit[1]) else None
    out.update(growth_series(t, out["h"], At, g, win_time, fit=use_fit))
    out["alpha_C"] = growth_series(t, out["h_C"], At, g, win_time)["alpha"]
    out["alpha_Y4"] = growth_series(t, out["h_Y4"], At, g, win_time)["alpha"]
    v_ref = math.sqrt(At * g * c.lambda0 / (1.0 + At))
    for k, tag in (("a_b", "b"), ("a_s", "s")):
        f = out[k]
        d = time_derivative(t, f, win_time) if np.all(np.isfinite(f)) else np.full_like(f, np.nan)
        out[k + "_dot"] = d
        out["Fr_" + tag] = d / v_ref
    cm = mode_spectrum(E)
    out["mode_amp"] = np.abs(cm)
    out["mode_phase"] = np.angle(cm)
    out["dP"] = out["PE"][0] - out["PE"]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["K_over_dP"] = np.where(out["dP"] > 1e-12 * max(abs(out["PE"][0]), 1e-300), out["K"] / out["dP"], np.nan)
    out["mass_drift"] = out["M"] / out["M"][0] - 1.0
    out["Mh_drift"] = out["Mh"] / out["Mh"][0] - 1.0
    # E_tot(0) is far larger than the kinetic and released potential energies, so the larger of these scales the error
    dyn = max(float(np.nanmax(np.abs(out["dP"]))), float(np.nanmax(out["K"])), 1e-300)
    out["Etot_drift"] = (out["Etot"] - out["Etot"][0]) / dyn
    out["Etot_rel"] = (out["Etot"] - out["Etot"][0]) / abs(out["Etot"][0])
    return out


def series_from_records(t, scalars, profiles, eta_c, c, **kw):
    S = {k: np.array([s[k] for s in scalars], float) for k in SCALAR_KEYS}
    P = {k: np.array([p[k] for p in profiles]) for k in PROFILE_KEYS}
    return series_from_arrays(t, S, P, np.array(eta_c), c, **kw)
