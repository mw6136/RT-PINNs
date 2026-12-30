"""Diagnostics of a trained network: grid fields, IC and BC errors, RMS residuals, and the start of the growth.

The macroscopic definitions are those of rtpinn.rtdiag (without torch, shared with the pyranda deck).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .rtdiag import grid, mode_spectrum, series_from_records, snapshot_record, trapz  # noqa: F401


# ---- fields on the grid ----
@torch.no_grad()
def evaluate_fields(model, times, x, y, batch: int = 65536):
    """Fields 'rho', 'u', 'v', 'p', and 'Y' of a model on the grid, each [nt, nx, ny]."""
    p0 = next(model.parameters())
    dev, dt = p0.device, p0.dtype
    X, Y = np.meshgrid(x, y, indexing="ij")
    xy = torch.tensor(np.stack([X.ravel(), Y.ravel()], 1), dtype=dt, device=dev)
    out = {k: np.empty((len(times), len(x), len(y))) for k in ("rho", "u", "v", "p", "Y")}
    for it, t in enumerate(times):
        parts = []
        for i in range(0, xy.shape[0], batch):
            pts = xy[i:i + batch]
            T = torch.full((pts.shape[0], 1), float(t), dtype=dt, device=dev)
            q = model.primitives(torch.cat([T, pts], 1))
            parts.append(torch.cat(q, 1).cpu().double().numpy())
        arr = np.concatenate(parts, 0).reshape(len(x), len(y), 5)
        for j, k in enumerate(("rho", "u", "v", "p", "Y")):
            out[k][it] = arr[..., j]
    return out


# mixing width from the y-averaged mass fraction Ybar(x)
def width_integral(Ybar, x):
    return 4.0 * trapz(Ybar * (1.0 - Ybar), x)


# ---- IC and BC errors, RMS residuals ----
@torch.no_grad()
def initial_condition_errors(model, phys, x, y):
    """Errors at t = 0 on the grid: '<name>_rel' is the RMS error relative to the RMS of the exact field (u, v: to U0),
    and '<name>_max' the largest absolute error."""
    p0 = next(model.parameters())
    X, Yg = np.meshgrid(x, y, indexing="ij")
    xs = torch.tensor(X.reshape(-1, 1), dtype=p0.dtype, device=p0.device)
    ys = torch.tensor(Yg.reshape(-1, 1), dtype=p0.dtype, device=p0.device)
    q = model.primitives(torch.cat([torch.zeros_like(xs), xs, ys], 1))
    exact = phys.initial_state(xs, ys)
    out = {}
    for name, a, b in zip(("rho", "u", "v", "p", "Y"), q, exact):
        a, b = a.double().cpu().numpy(), b.double().cpu().numpy()
        d = a - b
        norm = phys.U0 if name in ("u", "v") else np.sqrt(np.mean(b ** 2))
        out[f"{name}_rel"] = float(np.sqrt(np.mean(d ** 2)) / norm)
        out[f"{name}_max"] = float(np.max(np.abs(d)))
    return out


@torch.no_grad()
def boundary_errors(model, phys, times, y, x=None):
    """RMS errors at the walls (velocities in units of U0) and, with x given, of the periodicity in y."""
    p0 = next(model.parameters())
    dt, dev = p0.dtype, p0.device
    T, Yg = np.meshgrid(times, y, indexing="ij")
    tt = torch.tensor(T.reshape(-1, 1), dtype=dt, device=dev)
    yy = torch.tensor(Yg.reshape(-1, 1), dtype=dt, device=dev)
    zero, Lx = torch.zeros_like(tt), torch.full_like(tt, phys.Lx)
    _, u0, v0, _, Y0 = model.primitives(torch.cat([tt, zero, yy], 1))
    _, u1, v1, _, Y1 = model.primitives(torch.cat([tt, Lx, yy], 1))
    rms = lambda a: float(torch.sqrt(torch.mean(a.double() ** 2)))
    out = {"u_wall": rms(torch.cat([u0, u1])) / phys.U0, "v_wall": rms(torch.cat([v0, v1])) / phys.U0,
           "Y_bottom": rms(Y0), "Y_top": rms(Y1 - 1.0)}
    if x is not None:
        T2, X2 = np.meshgrid(times, x, indexing="ij")
        tt = torch.tensor(T2.reshape(-1, 1), dtype=dt, device=dev)
        xx = torch.tensor(X2.reshape(-1, 1), dtype=dt, device=dev)
        a = torch.cat(model.primitives(torch.cat([tt, xx, torch.zeros_like(xx)], 1)), 1)
        b = torch.cat(model.primitives(torch.cat([tt, xx, torch.full_like(xx, phys.Ly)], 1)), 1)
        out["periodic"] = rms(a - b)
    return out


def residual_statistics(model, phys, times, x, y, batch: int = 16384):
    """{t: {equation: RMS of the residual on the grid}}, normalized with phys.residual_scales()."""
    p0 = next(model.parameters())
    dt, dev = p0.dtype, p0.device
    X, Yg = np.meshgrid(x, y, indexing="ij")
    xy = torch.tensor(np.stack([X.ravel(), Yg.ravel()], 1), dtype=dt, device=dev)
    scales = phys.residual_scales()
    out = {}
    for t in times:
        acc = {}
        for i in range(0, xy.shape[0], batch):
            pts = xy[i:i + batch]
            Xin = torch.cat([torch.full((pts.shape[0], 1), float(t), dtype=dt, device=dev), pts], 1).requires_grad_(True)
            r = phys.residuals(Xin, model.primitives(Xin))
            for k, f in r.items():
                acc[k] = acc.get(k, 0.0) + float(((f.detach() / scales[k]) ** 2).sum())
        n = xy.shape[0]
        out[float(t)] = {k: math.sqrt(v / n) for k, v in acc.items()}
    return out


# ---- frozen initial state and start of the growth ----
class FrozenModel(torch.nn.Module):
    """The initial state held fixed in time, in the place of a network. The anchor parameter only carries the dtype and
    device that the diagnostics read from next(model.parameters())."""

    def __init__(self, phys, dtype=torch.float64, device="cpu"):
        super().__init__()
        self.phys = phys
        self.anchor = torch.nn.Parameter(torch.zeros(1, dtype=dtype, device=device), requires_grad=False)

    def primitives(self, X):
        rho, _, _, p, Y = self.phys.initial_state(X[:, 1:2], X[:, 2:3])
        # 0 |X|^2 instead of 0, so that the first and second derivatives keep an autograd graph
        return rho, 0.0 * (X * X).sum(1, keepdim=True), 0.0 * (X * X).sum(1, keepdim=True), p, Y


_BALANCED = {}


def _balanced_grid(phys):
    """Cells (nx, ny) of balanced_acceleration, finer in y for higher modes and for steep interfaces (k a > 0.5). Steep
    ones take fewer cells in x because the direct solve slows down quickly with ny."""
    m_max = max(int(m[0]) for m in phys.modes)
    ka = max(2.0 * math.pi * int(m[0]) / phys.Ly * abs(float(m[1])) for m in phys.modes)
    return (512, 256) if ka > 0.5 else ((1024, 128) if m_max > 4 else (1024, 64))


def balanced_acceleration(phys):
    """Initial acceleration without acoustics, a = -(f - grad q)/rho with f = (p_x - rho g_x, p_y) at t = 0. The
    pressure correction q solves div((f - grad q)/rho) = 0 without flux through the walls (staggered finite volumes).
    Returns {'xf' [nx-1], 'xc' [nx], 'y' [ny], 'a_x' [nx-1, ny], 'a_y' [nx, ny]}, cached per physics."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    nx, ny = _balanced_grid(phys)
    key = (tuple(tuple(float(v) for v in m) for m in phys.modes), float(phys.delta), phys.Lx, phys.Ly, phys.gx,
           phys.R_h, phys.R_l, phys.T0, phys.p_ref, phys.ic_pressure, nx, ny)
    if key in _BALANCED:
        return _BALANCED[key]
    h, hy = phys.Lx / nx, phys.Ly / ny
    xc, xf, y = (np.arange(nx) + 0.5) * h, np.arange(1, nx) * h, np.arange(ny) * hy

    def state(xs):
        X, Yg = np.meshgrid(xs, y, indexing="ij")
        rho, _, _, p, _ = phys.initial_state(torch.tensor(X.reshape(-1, 1)), torch.tensor(Yg.reshape(-1, 1)))
        return rho.numpy().reshape(X.shape), p.numpy().reshape(X.shape)

    rc, pc = state(xc)
    rf, _ = state(xf)
    fx = (pc[1:] - pc[:-1]) / h - rf * phys.gx                  # x faces i + 1/2 (interior)
    fy = (np.roll(pc, -1, 1) - pc) / hy                          # y faces j + 1/2 (periodic)
    cx, cy = 1.0 / rf, 2.0 / (rc + np.roll(rc, -1, 1))           # 1/rho on the faces
    idx = np.arange(nx * ny).reshape(nx, ny)
    rows, cols, vals, b = [], [], [], np.zeros(nx * ny)

    def face(a, c, w, flux):
        """Add the face from cell a to c, with w = coefficient / spacing^2 and flux = coefficient f.n / spacing."""
        a, c, w, flux = a.ravel(), c.ravel(), w.ravel(), flux.ravel()
        rows.extend([a, a, c, c])
        cols.extend([a, c, c, a])
        vals.extend([-w, w, -w, w])
        np.add.at(b, a, flux)
        np.add.at(b, c, -flux)

    face(idx[:-1], idx[1:], cx / h ** 2, cx * fx / h)  # no wall faces: zero normal flux
    face(idx, np.roll(idx, -1, 1), cy / hy ** 2, cy * fy / hy)
    N = nx * ny
    L = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    # q is free up to a constant, and this sets q_0 = 0
    L = L - sp.csr_matrix(([abs(L[0, 0])], ([0], [0])), shape=(N, N))
    q = spsolve(L.tocsc(), b, permc_spec="MMD_AT_PLUS_A").reshape(nx, ny)  # minimum-degree ordering for symmetric L
    out = {"xf": xf, "y": y, "xc": xc, "a_x": -(fx - (q[1:] - q[:-1]) / h) / rf,
           "a_y": -(fy - (np.roll(q, -1, 1) - q) / hy) * cy}
    if len(_BALANCED) > 8:
        _BALANCED.clear()
    _BALANCED[key] = out
    return out


def interface_points(phys):
    """{'bubble': (x, y), 'spike': (x, y)} on the initial interface, at the crest and the trough of the dominant mode.
    The heavy fluid is on top, so that the light fluid rises at the crest."""
    n, a, ph = max(phys.modes, key=lambda m: abs(float(m[1])))
    k = 2.0 * math.pi * int(n) / phys.Ly
    lam = 2.0 * math.pi / k
    y_hi = (-float(ph) / k) % lam                                # cos(k y + phi) = 1
    y_lo = (y_hi + 0.5 * lam) % lam                              # cos(k y + phi) = -1
    yb, ys = (y_hi, y_lo) if float(a) > 0 else (y_lo, y_hi)
    eta = phys.eta(torch.tensor([[yb], [ys]], dtype=torch.float64)).reshape(-1).tolist()
    return {"bubble": (eta[0], yb), "spike": (eta[1], ys)}


def _u_t(model, X, batch: int = 8192):
    out = []
    for i in range(0, X.shape[0], batch):
        Xi = X[i:i + batch].detach().clone().requires_grad_(True)
        u = model.primitives(Xi)[1]
        out.append(torch.autograd.grad(u.sum(), Xi)[0][:, 0].detach().double().cpu().numpy())
    return np.concatenate(out)


def exact_start(phys, x, y):
    """u_t = -(p_x - rho g_x)/rho of the compressible equations at t = 0 and the points (x, y)."""
    xt = torch.tensor(np.reshape(np.asarray(x, float), (-1, 1)), requires_grad=True)
    yt = torch.tensor(np.reshape(np.asarray(y, float), (-1, 1)))
    rho, _, _, p, _ = phys.initial_state(xt, yt)
    px = torch.autograd.grad(p.sum(), xt)[0]
    return (-(px - rho * phys.gx) / rho).detach().reshape(-1).numpy()


def initial_acceleration(model, phys, band_width: float = 3.0):
    """How a model starts, from u_t at t = 0. c_a projects u_t on the balanced acceleration in |x - eta0(y)| <
    band_width Delta (1: linear theory, 0: frozen, < 0: the stable direction). 'points' compares u_t at the bubble and
    spike points with the compressible start a_ic and the balanced a_bal."""
    bal = balanced_acceleration(phys)
    p0 = next(model.parameters())
    dt, dev = p0.dtype, p0.device
    xf, y, ax = bal["xf"], bal["y"], bal["a_x"]
    eta = phys.eta(torch.tensor(y, dtype=torch.float64)).numpy()
    I, J = np.nonzero(np.abs(xf[:, None] - eta[None, :]) < band_width * phys.delta)
    pts = np.stack([np.zeros(I.size), xf[I], y[J]], 1)
    ut = _u_t(model, torch.tensor(pts, dtype=dt, device=dev))
    a = ax[I, J]
    corr = float(np.corrcoef(ut, a)[0, 1]) if np.std(ut) > 0 else float("nan")
    rms = lambda v: float(np.sqrt(np.mean(v * v)))
    out = {"c_a": float(np.sum(ut * a) / np.sum(a * a)), "corr": corr, "band_width": band_width,
           "u_t_rms_band": rms(ut), "a_bal_rms_band": rms(a), "ic_pressure": phys.ic_pressure, "points": {}}
    hy = phys.Ly / y.size
    for name, (xp, yp) in interface_points(phys).items():
        u_t = float(_u_t(model, torch.tensor([[0.0, xp, yp]], dtype=dt, device=dev))[0])
        a_ic = float(exact_start(phys, [xp], [yp])[0])
        a_b = float(np.interp(xp, xf, ax[:, int(round(yp / hy)) % y.size]))
        out["points"][name] = {"x": xp, "y": yp, "u_t": u_t, "a_ic": a_ic, "a_bal": a_b, "sign_ok": bool(u_t * a_b > 0)}
    return out


def quarter_losses(model, phys, n: int = 8192, seed: int = 12345, parts: int = 4, t_max: float | None = None,
                   batch: int = 4096):
    """Normalized PDE loss of a model in `parts` equal windows of [0, t_max], and that of the frozen initial state at
    the same n points of each window, as rows {t0, t1, loss, frozen, ratio}. A ratio well below 1 means that the model
    follows the equations instead of staying frozen."""
    from scipy.stats import qmc

    from .losses import pde_loss

    p0 = next(model.parameters())
    dt, dev = p0.dtype, p0.device
    frozen = FrozenModel(phys, dtype=dt, device=dev)
    t_max = phys.t_max if t_max is None else float(t_max)
    rows = []
    for q in range(parts):
        t0, t1 = q * t_max / parts, (q + 1) * t_max / parts
        u = qmc.LatinHypercube(d=3, seed=np.random.default_rng([int(seed), q])).random(int(n))
        X = torch.tensor(np.stack([t0 + (t1 - t0) * u[:, 0], phys.Lx * u[:, 1], phys.Ly * u[:, 2]], 1),
                         dtype=dt, device=dev)
        L = Lf = 0.0
        for i in range(0, X.shape[0], batch):
            Xb = X[i:i + batch]
            L += float(pde_loss(model, phys, Xb, True)[0]) * Xb.shape[0]
            Lf += float(pde_loss(frozen, phys, Xb, True)[0]) * Xb.shape[0]
        L, Lf = L / X.shape[0], Lf / X.shape[0]
        rows.append({"t0": t0, "t1": t1, "loss": L, "frozen": Lf, "ratio": L / Lf if Lf > 0 else float("nan")})
    return rows
