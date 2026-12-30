"""Evaluate a trained network on the pyranda grid and reduce it to the same data as a pyranda simulation.

evaluate_run writes eval.npz, with the time series of rtdiag.series_from_arrays and the field snapshots rho_s, u_s, v_s,
p_s, Y_s, and omega_s [ns, nx, ny] at the times t_s, and eval.json, with the IC and BC errors, the RMS residuals, and
summary values. growth_score compares the growth of the initial modes with linear theory.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from . import diagnostics as D
from .train import load_model


def vorticity(model, t, x, y, batch=32768):
    """Vorticity omega_z = v_x - u_y on the grid at time t, by autograd (x is vertical)."""
    p0 = next(model.parameters())
    X, Yg = np.meshgrid(x, y, indexing="ij")
    pts = torch.tensor(np.stack([np.full(X.size, t), X.ravel(), Yg.ravel()], 1), dtype=p0.dtype, device=p0.device)
    out = []
    for i in range(0, pts.shape[0], batch):
        Xi = pts[i:i + batch].clone().requires_grad_(True)
        _, u, v, _, _ = model.primitives(Xi)
        du = torch.autograd.grad(u.sum(), Xi, retain_graph=True)[0]
        dv = torch.autograd.grad(v.sum(), Xi)[0]
        out.append((dv[:, 1] - du[:, 2]).detach().cpu().double().numpy())
    return np.concatenate(out).reshape(len(x), len(y))


def model_series(model, phys, times, x, y):
    recs = []
    for t in times:
        f = D.evaluate_fields(model, [t], x, y)
        recs.append(D.snapshot_record(x, y, *(f[k][0] for k in ("rho", "u", "v", "p", "Y")), phys))
    S, P, E = zip(*recs)
    return D.series_from_records(times, S, P, E, phys)


def summarize(series):
    t = series["t"]
    late = t >= 0.5 * t[-1]
    pick = lambda k, tt: float(np.interp(tt, t, series[k])) if tt <= t[-1] else float("nan")
    out = {"t_end": float(t[-1]), "h_end": float(series["h"][-1]), "h_C_end": float(series["h_C"][-1]),
           "alpha_late_mean": float(np.nanmean(series["alpha"][late])),
           "Fr_b_late_mean": float(np.nanmean(series["Fr_b"][late])),
           "Theta_end": float(series["Theta"][-1]), "max_mach": float(np.nanmax(series["mach"])),
           "max_mass_drift": float(np.nanmax(np.abs(series["mass_drift"]))),
           "max_Mh_drift": float(np.nanmax(np.abs(series["Mh_drift"]))),
           "max_Etot_drift": float(np.nanmax(np.abs(series["Etot_drift"]))),
           "max_abs_Py": float(np.nanmax(np.abs(series["Py"]))),
           "a4_0": float(series["mode_amp"][0, 4]) if series["mode_amp"].shape[1] > 4 else float("nan")}
    for tt in (5.0, 10.0, 20.0, 25.0, 50.0, 75.0, 100.0):
        if tt <= t[-1] + 1e-9:
            out[f"h_t{int(tt)}"] = pick("h", tt)
    for k in ("alpha_fit", "t_virtual"):
        if k in series:
            out[k] = series[k]
    return out


def evaluate_run(run_dir, n_pts: int = 280, dt: float = 0.5, snapshot_dt: float = 5.0,
                 residual_times=(0.0, 25.0, 50.0, 75.0, 100.0), device: str = "cpu"):
    run_dir = Path(run_dir)
    cfg, model = load_model(run_dir, device)
    phys = cfg.physics
    x, y = D.grid(phys, n_pts)
    times = np.round(np.arange(0.0, phys.t_max + 1e-9, dt), 10)
    series = model_series(model, phys, times, x, y)
    out = {"x": x, "y": y, **{k: v for k, v in series.items() if not np.isscalar(v)}}
    for k in ("alpha_fit", "t_virtual"):
        if k in series:
            out[k] = np.array(series[k])
    t_s = np.round(np.arange(0.0, phys.t_max + 1e-9, snapshot_dt), 10)
    snap = D.evaluate_fields(model, t_s, x, y)
    out.update(t_s=t_s, **{k + "_s": snap[k].astype(np.float32) for k in ("rho", "u", "v", "p", "Y")})
    out["omega_s"] = np.array([vorticity(model, t, x, y) for t in t_s], dtype=np.float32)
    ic = D.initial_condition_errors(model, phys, x, y)
    bc = D.boundary_errors(model, phys, times[::4], y, x)
    res = D.residual_statistics(model, phys, [t for t in residual_times if t <= phys.t_max], x[::2], y[::2])
    info = {"n_pts": n_pts, "dt": dt, "ic_errors": ic, "bc_errors": bc,
            "residual_rms": {str(k): v for k, v in res.items()}, **summarize(series)}
    np.savez_compressed(run_dir / "eval.npz", **out)
    with open(run_dir / "eval.json", "w") as f:
        json.dump(info, f, indent=2)
    return out, info


# ---- growth score ----
GROWTH_DRIFT_WEIGHT = 5.0
_GAMMA = {}


def growth_rate(phys, m):
    """Linear growth rate of mode m (periods per Ly, also fractional) of the diffuse initial interface, cached."""
    key = (float(m), phys.Lx, phys.Ly, float(phys.delta), phys.gx, phys.R_h, phys.R_l, phys.T0, phys.p_ref)
    if key not in _GAMMA:
        from .plotting import rayleigh_growth_rate
        _GAMMA[key] = rayleigh_growth_rate(phys, 2.0 * math.pi * float(m) / phys.Ly)
    return _GAMMA[key]


def initial_modes(phys):
    """[(m, |a_m|)] of the initial modes with a nonzero amplitude."""
    return [(int(m[0]), abs(float(m[1]))) for m in phys.modes if abs(float(m[1])) > 0]


def growth_records(model, phys, times, n_pts: int = 70):
    """Growth data of a model at `times` on the grid of n_pts: column-height amplitudes 'amp' [nt, ny//2 + 1], total and
    heavy-fluid mass 'M' and 'Mh', width 'h', and all snapshot scalars."""
    x, y = D.grid(phys, n_pts)
    f = D.evaluate_fields(model, times, x, y)
    S, amp = [], []
    for i in range(len(times)):
        s, _, eta = D.snapshot_record(x, y, *(f[k][i] for k in ("rho", "u", "v", "p", "Y")), phys)
        S.append(s)
        amp.append(np.abs(D.mode_spectrum(eta)[0]))
    col = lambda k: np.array([s[k] for s in S])
    return {"t": np.asarray(times, float), "amp": np.array(amp), "M": col("M"), "Mh": col("Mh"), "h": col("h"),
            "scalars": S}


def growth_terms(phys, t, amp, M, Mh, score_times=None, drift_weight: float = GROWTH_DRIFT_WEIGHT):
    """Growth score J = sqrt(sum a_m0 e_tm^2 / sum a_m0) + drift_weight max(|M/M(0) - 1|, |Mh/Mh(0) - 1|) over the
    initial modes m and the score times (default: all t > 0), with e_tm = ln[(a_m(t)/a_m(0)) / cosh(gamma_m t)].
    Linear growth without mass drift has J = 0. `t` must start at 0. Returns (J, parts)."""
    t = np.asarray(t, float)
    amp, M, Mh = np.asarray(amp, float), np.asarray(M, float), np.asarray(Mh, float)
    if abs(t[0]) > 1e-12:
        raise ValueError("growth_terms needs t[0] = 0 (the reference amplitudes and masses)")
    if score_times is None:
        sel = np.nonzero(t > 0)[0]
    else:
        sel = np.array([int(np.argmin(np.abs(t - float(s)))) for s in score_times], dtype=int)
        missing = [float(s) for i, s in zip(sel, score_times) if abs(t[i] - float(s)) > 1e-9]
        if missing:
            raise ValueError(f"score times {missing} are not among the probe times")
        sel = np.unique(sel[t[sel] > 0])
    if sel.size == 0:
        raise ValueError("the growth score needs a time t > 0")
    num = den = 0.0
    modes = {}
    for m, a0 in initial_modes(phys):
        g = growth_rate(phys, m)
        ratio = amp[:, m] / max(amp[0, m], 1e-300)
        th = np.cosh(g * t)
        err = np.log(np.maximum(ratio, 1e-12) / th)  # nan stays nan (a diverged model)
        num += a0 * float(np.sum(err[sel] ** 2))
        den += a0 * sel.size
        modes[str(m)] = {"gamma": g, "a0": a0, "ratio": ratio[sel].tolist(), "cosh": th[sel].tolist(),
                         "log_err": err[sel].tolist()}
    rms = math.sqrt(num / den)
    dM, dMh = M / M[0] - 1.0, Mh / Mh[0] - 1.0
    drift = float(np.max(np.abs(np.r_[dM[sel], dMh[sel]])))  # a nan in either stays nan
    J = rms + drift_weight * drift
    parts = {"score": J, "growth_rms": rms, "drift": drift, "drift_weight": drift_weight, "times": t[sel].tolist(),
             "mass_drift": dM[sel].tolist(), "Mh_drift": dMh[sel].tolist(), "modes": modes}
    return J, parts


def growth_score(model, phys, times, n_pts: int = 70, drift_weight: float = GROWTH_DRIFT_WEIGHT):
    """(J, parts) of growth_terms for a model at the positive `times`, on the grid of n_pts."""
    t = np.array([0.0] + sorted({float(v) for v in times if float(v) > 0}))
    rec = growth_records(model, phys, t, n_pts)
    J, parts = growth_terms(phys, t, rec["amp"], rec["M"], rec["Mh"], drift_weight=drift_weight)
    parts["n_pts"] = int(n_pts)
    return J, parts
