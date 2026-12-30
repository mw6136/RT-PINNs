"""Inverse problem: recover the initial interface from observations of Y_h at later times.

The unknowns theta are the Fourier coefficients of eta0(y) = Lx/2 + sum_m [c_m cos(m k1 y) + s_m sin(m k1 y)], with
k1 = 2 pi / Ly, and optionally the thickness Delta. With the soft map, they enter through the IC loss, but the hard map
(model.ansatz = 'hard_ic') holds the initial state of theta for any network. The true interface serves for scoring only.
"""
from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import losses as Lz
from . import rtdiag as R
from . import sampling as S
from .config import RunCfg
from .train import Trainer


@dataclass
class InverseCfg:
    modes: list = field(default_factory=lambda: list(range(1, 9)))
    learn_delta: bool = True
    delta_init_factor: float = 2.0  # initial Delta = factor x physics.delta, if Delta is learned
    coef_scale: float = 0.1  # physical coefficient = coef_scale x parameter
    init_amp: float = 1e-3  # standard deviation of the random initial coefficients
    lr_ic: float = 3e-3  # Adam learning rate of the scaled coefficients
    lr_delta: float = 1e-3  # Adam learning rate of zeta = ln(Delta / Delta_init)
    clip_ic: float = 1.0  # gradient-norm clip of the coefficients (0: none)
    freeze_frac: float = 0.1  # fraction of the epochs, from the start, with theta frozen
    reg: float = 1e-4  # weight of the smoothness prior sum_m m^2 (c~^2 + s~^2) of the scaled coefficients
    data_type: str = "field"  # 'field' | 'contour' | 'profile' | 'width', see Observations
    obs_times: list = field(default_factory=lambda: [5.0, 10.0, 15.0, 20.0])
    n_data: int = 2048  # points (field) or columns (contour) per time
    n_profile: int = 128  # x stations of the profile
    band_frac_data: float = 0.7  # fraction of the field points with 0.02 < Y_h < 0.98
    ny_quad: int = 32  # y points of the averages (profile, width), shifted every epoch
    nx_quad: int = 256  # x points of the width integral
    noise: float = 0.0  # Gaussian noise relative to the standard deviation of the observable (width: to the mean)
    w_data: float = 10.0
    ic_resample_every: int = 500
    truth: str = "twin"  # 'twin' (trained network) | 'pyranda' (iLES fields)
    truth_path: str = ""  # run folder of the twin or of the pyranda simulation
    seed: int = 0
    # for the hard map, the command line changes some of these settings (inverse_setup in __main__.py)
    nominal_mode: int = 4  # mode whose wavelength Ly / nominal_mode sets lambda0, U0, and the residual scales
    theta_init: str = "random"  # 'random' | 'linear' (linear_start) | 'truth' (validation only)
    lr_ic_schedule: str = "constant"  # learning rates of theta after the freeze: 'constant' | 'cosine' (to 0)
    ic_warm_frac: float = 0.0  # fraction of the epochs with a linear ramp of these rates after the freeze
    delta_range: list = None  # [lo, hi]: Delta stays within [lo, hi] x Delta_init (None: no limits)
    p0_nx: int = 4097  # x nodes of the hard map's p0 table
    p0_nq: int = 256  # y points of the average in this table


_PHYS_MUST_MATCH = ("gx", "mw_h", "mw_l", "R_univ", "cp_h", "cv_h", "cp_l", "cv_l", "T0", "p_ref", "Lx", "Ly",
                    "ic_pressure", "viscous", "Re", "Pr", "wall_bc")


class InterfaceParams(nn.Module):
    """The trainable interface theta = (c~, s~, zeta), with c = scale c~, s = scale s~, and Delta = delta_ref exp(zeta).
    For the hard map, it also gives ln p0(x; theta), the 'mean' initial pressure of this interface."""

    def __init__(self, icfg: InverseCfg, phys, dtype):
        super().__init__()
        g = torch.Generator().manual_seed(int(icfg.seed) + 777)
        M = len(icfg.modes)
        self.scale = float(icfg.coef_scale)
        self.register_buffer("m", torch.tensor(icfg.modes, dtype=dtype))
        init = icfg.init_amp / self.scale
        self.c = nn.Parameter(torch.randn(M, generator=g, dtype=dtype) * init)
        self.s = nn.Parameter(torch.randn(M, generator=g, dtype=dtype) * init)
        self.delta_ref = float(phys.delta)  # the initial guess, not the truth
        self.zeta = nn.Parameter(torch.zeros((), dtype=dtype), requires_grad=icfg.learn_delta)
        self.k1 = 2.0 * math.pi / phys.Ly
        self.Lx = phys.Lx
        # p0 table of the hard map, kept out of state_dict
        self.phys = phys
        self.p0_nx = int(icfg.p0_nx)
        self.p0_nq = int(icfg.p0_nq)
        self._tok = 0  # step counter (begin_step)
        self._key = None  # step, theta values, and graph flag of the cached table
        self._tab = None
        self.builds = 0  # tables built so far

    def theta(self):
        """The trainable parameters (c~, s~, zeta)."""
        return self.c, self.s, self.zeta

    def begin_step(self):
        """Start an optimizer step, which needs a new p0 table because backward frees the graph of the last one."""
        self._tok += 1

    def p0_table(self):
        """(lng, f, h) of Physics.mean_log_pressure_table for the current interface, built once per optimizer step.
        While theta is trainable, the table keeps the graph of theta even for callers without grad, so that one table
        serves every evaluation of the step."""
        graph = any(p.requires_grad for p in self.theta())
        key = (self._tok, tuple(torch.cat([p.detach().reshape(-1) for p in self.theta()]).tolist()), graph)
        if key != self._key:
            with torch.enable_grad() if graph else torch.no_grad():
                self._tab = self.phys.mean_log_pressure_table(eta_fn=self.eta, delta=self.delta(), nx=self.p0_nx,
                                                              nq=self.p0_nq, dtype=self.c.dtype, device=self.c.device)
            self._key = key
            self.builds += 1
        return self._tab

    def log_p0(self, x):
        """ln p0(x; theta), interpolated in p0_table."""
        return self.phys.hermite_log_pressure(x, *self.p0_table())

    @torch.no_grad()
    def set_coefficients(self, c, s, delta=None):
        """Set theta from the physical coefficients c_m, s_m and, if given, the thickness Delta."""
        dt, dev = self.c.dtype, self.c.device
        self.c.copy_(torch.as_tensor(np.asarray(c, dtype=float) / self.scale, dtype=dt, device=dev))
        self.s.copy_(torch.as_tensor(np.asarray(s, dtype=float) / self.scale, dtype=dt, device=dev))
        if delta is not None:
            self.zeta.fill_(math.log(float(delta) / self.delta_ref))

    @torch.no_grad()
    def clamp_delta(self, delta_range):
        """Clamp Delta to [lo, hi] x delta_ref (None: no limits)."""
        if delta_range is not None:
            lo, hi = (float(v) for v in delta_range)
            self.zeta.clamp_(math.log(lo), math.log(hi))

    def coefficients(self):
        return self.scale * self.c, self.scale * self.s

    def eta(self, y):
        c, s = self.coefficients()
        ang = y * (self.m * self.k1)  # [N, M]
        return 0.5 * self.Lx + torch.cos(ang) @ c.unsqueeze(1) + torch.sin(ang) @ s.unsqueeze(1)

    def delta(self):
        return self.delta_ref * torch.exp(self.zeta)

    def regularizer(self):
        return ((self.m ** 2) * (self.c ** 2 + self.s ** 2)).sum()

    def numpy(self):
        c, s = self.coefficients()
        return c.detach().cpu().numpy(), s.detach().cpu().numpy(), float(self.delta())


def true_coefficients(phys, modes):
    """(c_m, s_m) of phys.modes, from a cos(n k1 y + phi) = a cos(phi) cos(n k1 y) - a sin(phi) sin(n k1 y)."""
    c, s = np.zeros(len(modes)), np.zeros(len(modes))
    for n, a, phi in phys.modes:
        if n in modes:
            i = list(modes).index(n)
            c[i] += a * math.cos(phi)
            s[i] += -a * math.sin(phi)
    return c, s


def _corr(c_t, s_t, c_r, s_r, modes, k1, shifts):
    """Correlation of eta_t(y) and eta_r(y + s) over the period, divided by Ly / 2, for every shift s."""
    th = np.outer(shifts, np.asarray(modes, float) * k1)  # [ns, M]
    return (np.cos(th) * (c_t * c_r + s_t * s_r) + np.sin(th) * (c_t * s_r - s_t * c_r)).sum(1)


def score(c_rec, s_rec, c_true, s_true, modes, Ly, delta_rec=None, delta_true=None):
    """Errors of a recovered interface. E_eta is the relative L2 error, E_eta_shift the minimum over lateral shifts, and
    E_eta_shift_refl also over the reflection y -> -y (y-averaged data cannot tell these apart). phase_err_shift is None
    for a single true mode, which the best shift always aligns."""
    modes = list(modes)
    c_t, s_t, c_r, s_r = (np.asarray(v, float) for v in (c_true, s_true, c_rec, s_rec))
    k1 = 2.0 * math.pi / Ly
    a_t, a_r = np.hypot(c_t, s_t), np.hypot(c_r, s_r)
    nt2, nr2 = float(np.sum(a_t ** 2)), float(np.sum(a_r ** 2))
    shifts = np.linspace(0.0, Ly, 65536, endpoint=False)

    def best(cr, sr):
        C = _corr(c_t, s_t, cr, sr, modes, k1, shifts)
        j = int(np.argmax(C))
        s0, ds = shifts[j], shifts[1] - shifts[0]
        # parabolic refinement of the maximum
        cm, c0, cp = C[j - 1], C[j], C[(j + 1) % C.size]
        den = cm - 2 * c0 + cp
        s0 = s0 + (0.5 * ds * (cm - cp) / den if den < 0 else 0.0)
        Cb = float(_corr(c_t, s_t, cr, sr, modes, k1, np.array([s0]))[0])
        return math.sqrt(max(nt2 + nr2 - 2 * Cb, 0.0) / max(nt2, 1e-300)), s0 % Ly

    out = {"E_a": float(np.linalg.norm(a_r - a_t) / max(np.linalg.norm(a_t), 1e-30)),
           "a_rec": a_r.tolist(), "a_true": a_t.tolist(),
           "E_eta": float(math.sqrt(max(float(np.sum((c_r - c_t) ** 2 + (s_r - s_t) ** 2)), 0.0) / max(nt2, 1e-300)))}
    true_set = {n for n, a in zip(modes, a_t) if a > 0}
    out["false_mode_energy"] = float(sum(a_r[i] ** 2 for i, m in enumerate(modes) if m not in true_set) / max(nt2, 1e-30))
    e_shift, s_best = best(c_r, s_r)
    e_refl, _ = best(c_r, -s_r)
    out.update(E_eta_shift=e_shift, shift=float(s_best), E_eta_shift_refl=float(min(e_shift, e_refl)))
    i = int(np.argmax(a_t))
    m = modes[i]
    phi_t, phi_r = math.atan2(-s_t[i], c_t[i]), math.atan2(-s_r[i], c_r[i])
    wrap = lambda v: (v + math.pi) % (2 * math.pi) - math.pi
    out.update(mode=m, phase_err=abs(wrap(phi_r - phi_t)), amp_err=float(abs(a_r[i] - a_t[i]) / a_t[i]),
               phase_err_shift=(abs(wrap(phi_r + m * k1 * s_best - phi_t)) if len(true_set) >= 2 else None))
    if delta_rec is not None and delta_true:
        out["delta_rel_err"] = float(abs(delta_rec - delta_true) / delta_true)
    return out


# ---- truth ----
def truth_physics(icfg: InverseCfg, base_phys):
    """Physics of the truth, for scoring only, after checking that it matches base_phys."""
    if icfg.truth == "twin":
        tp = RunCfg.load(Path(icfg.truth_path) / "config.json").physics
        bad = [k for k in _PHYS_MUST_MATCH if getattr(tp, k) != getattr(base_phys, k)]
        if bad:
            raise ValueError(f"twin physics differs from the inverse problem's in {bad}")
        if max(icfg.obs_times) > tp.t_max + 1e-9:
            raise ValueError(f"observation time {max(icfg.obs_times)} beyond the twin's t_max {tp.t_max}")
        return tp
    meta = Path(icfg.truth_path) / "meta.json"
    tp = copy.deepcopy(base_phys)
    tp.modes = [list(mm) for mm in R.IC_CASES["single"]]  # default interface of the pyranda deck
    if meta.exists():
        m = json.loads(meta.read_text())
        tp.delta = float(m["delta"])
        if "modes" in m:  # the interface recorded by the deck
            tp.modes = [[int(mm[0]), float(mm[1]), float(mm[2])] for mm in m["modes"]]
        ic = {"column": "consistent", "mean": "mean"}.get(m.get("ic_pressure", "column"))
        if ic != base_phys.ic_pressure:
            raise ValueError(f"the iLES used ic_pressure {m.get('ic_pressure', 'column')!r}, but the inverse problem "
                             f"uses {base_phys.ic_pressure!r} (pass --set physics.ic_pressure=... or use another iLES)")
        for key, mk in (("Lx", "Lx"), ("Ly", "Ly"), ("gx", "gx"), ("mw_h", "mwH"), ("mw_l", "mwL")):
            if abs(getattr(tp, key) - float(m[mk])) > 1e-9 * max(1.0, abs(float(m[mk]))):
                raise ValueError(f"{key} = {m[mk]} of the iLES differs from the inverse problem's {getattr(tp, key)}")
        if max(icfg.obs_times) > float(m.get("tstop", 1e9)) + 1e-9:
            raise ValueError("observation time beyond the end of the iLES")
    return tp


class Truth:
    """Y_h of the truth at given points, from a trained network or chain ('twin') or interpolated in the pyranda field
    dumps at the observation times ('pyranda')."""

    def __init__(self, icfg: InverseCfg, phys, dtype, device):
        self.kind, self.phys = icfg.truth, phys
        if icfg.truth == "twin":
            from .chain import is_chain, load_chain
            if is_chain(icfg.truth_path):
                self.model = load_chain(icfg.truth_path, device)
                t_end = float(self.model.cfg.physics.t_max)  # end of the trained windows
                if max(icfg.obs_times) > t_end + 1e-9:
                    raise ValueError(f"observation time {max(icfg.obs_times)} beyond the chain's trained windows "
                                     f"(t <= {t_end:g})")
            else:
                from .train import load_model
                _, self.model = load_model(icfg.truth_path, device)
            self.model = self.model.to(dtype)
        elif icfg.truth == "pyranda":
            self.fields = {}
            dumps = {}
            for f in sorted(Path(icfg.truth_path).glob("fields_t*.npz")):
                with np.load(f) as z:
                    dumps[round(float(z["t"]), 6)] = f
            for t in icfg.obs_times:
                k = min(dumps, key=lambda v: abs(v - t)) if dumps else None
                if k is None or abs(k - t) > 1e-6:
                    raise ValueError(f"no pyranda field dump at t = {t}; dumps exist at {sorted(dumps)}")
                with np.load(dumps[k]) as z:
                    self.fields[round(float(t), 6)] = {"x": z["x"], "y": z["y"], "Yh": z["Yh"]}
        else:
            raise ValueError(icfg.truth)

    @torch.no_grad()
    def Y_points(self, X, batch=65536):
        if self.kind == "twin":
            return torch.cat([self.model.primitives(X[i:i + batch])[4] for i in range(0, X.shape[0], batch)])
        out = torch.empty(X.shape[0], 1, dtype=X.dtype)
        for t in torch.unique(X[:, 0]).tolist():
            f = self.fields[round(float(t), 6)]
            x, y, Y = f["x"], f["y"], f["Yh"]
            sel = (X[:, 0] == t).cpu().numpy()
            xi = np.clip(np.interp(X[sel, 1].cpu().numpy(), x, np.arange(x.size)), 0, x.size - 1.000001)
            yi = (X[sel, 2].cpu().numpy() / (y[1] - y[0])) % y.size
            i0, j0 = np.floor(xi).astype(int), np.floor(yi).astype(int)
            fx, fy = xi - i0, yi - j0
            j1 = (j0 + 1) % y.size
            v = ((1 - fx) * (1 - fy) * Y[i0, j0] + fx * (1 - fy) * Y[i0 + 1, j0]
                 + (1 - fx) * fy * Y[i0, j1] + fx * fy * Y[i0 + 1, j1])
            out[torch.as_tensor(sel)] = torch.tensor(v, dtype=X.dtype).reshape(-1, 1)
        return out.to(X.device)

    def Y_grid(self, t, x, y):
        X, Yg = torch.meshgrid(x, y, indexing="ij")
        pts = torch.stack([torch.full_like(X, float(t)).flatten(), X.flatten(), Yg.flatten()], 1)
        return self.Y_points(pts).reshape(len(x), len(y))


# ---- observations ----
# Y_h at scattered points ('field'), points of the Y_h = 1/2 line ('contour'), the y-average of Y_h at x stations
# ('profile'), or the width h = 6 int Vbar (1 - Vbar) dx of the y-averaged volume fraction ('width')
class Observations:
    def __init__(self, icfg: InverseCfg, phys, truth: Truth, dtype, device):
        self.cfg, self.phys = icfg, phys
        self.dtype, self.device = dtype, device
        self.c = R.consts(Lx=phys.Lx, Ly=phys.Ly, gx=phys.gx, mw_h=phys.mw_h, mw_l=phys.mw_l)
        gen = torch.Generator().manual_seed(icfg.seed + 5)
        T = [float(t) for t in icfg.obs_times]
        kind = icfg.data_type
        self.band_fraction = None
        if kind == "field":
            pts, fr = [], []
            n, nb_target = icfg.n_data, int(round(icfg.band_frac_data * icfg.n_data))
            for t in T:
                band, rest = [], []
                for k in range(64):  # draw until the band and the rest are both filled, at most 64 pools
                    pool = S._lhs(4 * n, 2, icfg.seed, "data", int(t * 1000) * 100 + k) * np.array([phys.Lx, phys.Ly])
                    P = torch.tensor(np.concatenate([np.full((pool.shape[0], 1), t), pool], 1), dtype=dtype, device=device)
                    Yp = truth.Y_points(P).ravel()
                    inb = (Yp > 0.02) & (Yp < 0.98)
                    band.append(P[inb])
                    rest.append(P[~inb])
                    if sum(b.shape[0] for b in band) >= nb_target and sum(r.shape[0] for r in rest) >= n - nb_target:
                        break
                band, rest = torch.cat(band), torch.cat(rest)
                nb = min(nb_target, band.shape[0])
                nr = min(n - nb, rest.shape[0])
                nb = min(band.shape[0], n - nr)  # top up with band points when the rest runs short
                pts.append(torch.cat([band[:nb], rest[:nr]]))
                fr.append(nb / max(nb + nr, 1))
            self.X = torch.cat(pts)
            self.values = truth.Y_points(self.X)
            self.band_fraction = fr
        elif kind == "contour":
            x = torch.linspace(0.0, phys.Lx, 1024, dtype=dtype, device=device)
            y = torch.arange(icfg.n_data, dtype=dtype, device=device) * phys.Ly / icfg.n_data
            xn = x.cpu().numpy()
            pts = []
            for t in T:
                xs, ys = [], []
                for j0 in range(0, len(y), 256):  # column blocks keep the memory small
                    Yg = truth.Y_grid(t, x, y[j0:j0 + 256]).cpu().numpy()
                    for j in range(Yg.shape[1]):
                        f = Yg[:, j] - 0.5
                        k = np.nonzero(f[:-1] * f[1:] < 0)[0]
                        xc = xn[k] - f[k] * (xn[k + 1] - xn[k]) / (f[k + 1] - f[k])
                        xs += xc.tolist()
                        ys += [float(y[j0 + j])] * len(xc)
                pts.append(np.stack([np.full(len(xs), t), xs, ys], 1))
            P = np.concatenate(pts)
            if icfg.noise > 0:
                rng = np.random.default_rng(icfg.seed + 6)
                P[:, 1] += rng.normal(0.0, icfg.noise * P[:, 1].std(), P.shape[0])
            self.X = torch.tensor(P, dtype=dtype, device=device)
            self.values = torch.full((self.X.shape[0], 1), 0.5, dtype=dtype, device=device)
        elif kind in ("profile", "width"):
            nx = icfg.n_profile if kind == "profile" else icfg.nx_quad
            self.x = torch.linspace(0.0, phys.Lx, nx, dtype=dtype, device=device)
            y = torch.arange(256, dtype=dtype, device=device) * phys.Ly / 256
            grids = [truth.Y_grid(t, self.x, y) for t in T]
            self.T = torch.tensor(T, dtype=dtype, device=device)
            if kind == "profile":
                self.values = torch.stack([G.mean(1) for G in grids])
            else:
                self.values = self.width(torch.stack([R.vol_frac(G, self.c).mean(1) for G in grids]))
        else:
            raise ValueError(kind)
        if icfg.noise > 0 and kind != "contour":
            ref = float(self.values.abs().mean()) if kind == "width" else float(self.values.std())
            noise = torch.randn(self.values.shape, generator=gen, dtype=self.values.dtype).to(self.values.device)
            self.values = self.values + noise * icfg.noise * ref
        if kind == "contour":
            self.scale = 0.5
        elif kind == "width":
            self.scale = float(self.values.abs().mean())
        else:
            self.scale = float(self.values.std()) + 1e-12

    def _avg_points(self, t, epoch):
        ny = self.cfg.ny_quad
        shift = ((epoch * 0.618034) % 1.0) * self.phys.Ly / ny  # quasi-random shift each epoch
        y = torch.arange(ny, dtype=self.dtype, device=self.device) * self.phys.Ly / ny + shift
        X, Yg = torch.meshgrid(self.x, y, indexing="ij")
        return torch.stack([torch.full_like(X, float(t)).flatten(), X.flatten(), Yg.flatten()], 1), ny

    def _avg(self, model, epoch, volume):
        out = []
        for t in self.T:
            P, ny = self._avg_points(t, epoch)
            Y = model.primitives(P)[4].reshape(len(self.x), ny)
            out.append((R.vol_frac(Y, self.c) if volume else Y).mean(1))
        return torch.stack(out)

    def width(self, Vb):
        return 6.0 * torch.trapezoid(Vb * (1.0 - Vb), self.x, dim=1)

    def loss(self, model, epoch=0):
        kind = self.cfg.data_type
        if kind in ("field", "contour"):
            pred = model.primitives(self.X)[4]
        elif kind == "profile":
            pred = self._avg(model, epoch, volume=False)
        else:
            pred = self.width(self._avg(model, epoch, volume=True))
        return ((pred - self.values) ** 2).mean() / self.scale ** 2


# ---- options ----
THETA_INIT = ("random", "linear", "truth")
LR_IC_SCHEDULES = ("constant", "cosine")


def check_inverse_cfg(icfg: InverseCfg):
    """Raise ValueError for invalid InverseCfg options."""
    bad = []
    if icfg.theta_init not in THETA_INIT:
        bad.append(f"theta_init must be one of {THETA_INIT}, not {icfg.theta_init!r}")
    elif icfg.theta_init == "linear" and icfg.data_type not in ("field", "contour"):
        bad.append(f"theta_init = 'linear' needs field or contour data (an interface position at t1), not "
                   f"{icfg.data_type!r}")
    if icfg.lr_ic_schedule not in LR_IC_SCHEDULES:
        bad.append(f"lr_ic_schedule must be one of {LR_IC_SCHEDULES}, not {icfg.lr_ic_schedule!r}")
    if not 0.0 <= float(icfg.ic_warm_frac) <= 1.0:
        bad.append("ic_warm_frac must lie in [0, 1]")
    if icfg.delta_range is not None:
        dr = icfg.delta_range
        if not (isinstance(dr, (list, tuple)) and len(dr) == 2 and all(math.isfinite(float(v)) for v in dr)
                and 0.0 < float(dr[0]) < float(dr[1])):
            bad.append(f"delta_range must be None or [lo, hi] with 0 < lo < hi (factors on Delta_init), not {dr!r}")
    if int(icfg.nominal_mode) < 1 or int(icfg.nominal_mode) != icfg.nominal_mode:
        bad.append(f"nominal_mode must be a positive integer, not {icfg.nominal_mode!r}")
    if int(icfg.p0_nx) < 3 or int(icfg.p0_nq) < 1:
        bad.append("p0_nx must be >= 3 and p0_nq >= 1")
    if bad:
        raise ValueError("invalid inverse configuration: " + "; ".join(bad))


def check_hard(cfg: RunCfg, icfg: InverseCfg):
    """Raise ValueError for settings that the hard map does not support, and return warnings for discouraged ones."""
    m, tc, ph = cfg.model, cfg.train, cfg.physics
    bad, warn = [], []
    if m.hard_p0 is not True:
        bad.append("model.hard_p0 must be True: p(t = 0) = p0(x; theta) (a free p(0) would need an IC loss with "
                   "the same table)")
    if ph.ic_pressure != "mean":
        bad.append(f"physics.ic_pressure must be 'mean' (p0(x; theta) is the 'mean' IC pressure), not {ph.ic_pressure!r}")
    if float(ph.t_min) != 0.0:
        bad.append("physics.t_min must be 0: chain windows are not supported (theta is the IC of window 0)")
    if tc.weighting != "fixed":
        bad.append(f"train.weighting must be 'fixed', not {tc.weighting!r}")
    if tc.pde_band not in ("ic", "net"):
        bad.append(f"train.pde_band must be 'ic' or 'net', not {tc.pde_band!r}")
    if bad:
        raise ValueError(f"[{cfg.name}] invalid hard inverse configuration: " + "; ".join(bad))
    if not float(tc.pde_t0_weight) > 0:
        warn.append("train.pde_t0_weight = 0: no PDE residual on the t = 0 slice, which ties u_t(0) to p0(x; theta) and "
                    "separates theta from the network's N5")
    if icfg.learn_delta and icfg.data_type != "field":
        warn.append(f"Delta is learned from {icfg.data_type} data, which do not identify it (contour: no first-order "
                    "sensitivity; profile and width: it trades off against the amplitudes); fix it with --fixed-delta")
    if m.iface_features == "psi":
        warn.append("model.iface_features = 'psi' with the hard inverse map: supported but not validated")
    return warn


def inverse_cfg_set(icfg: InverseCfg, sets: dict) -> InverseCfg:
    """A copy of icfg with the fields in `sets`, and KeyError for an unknown field."""
    names = {f.name for f in fields(InverseCfg)}
    bad = sorted(k for k in sets if k not in names)
    if bad:
        raise KeyError(f"unknown InverseCfg field(s) {bad}; the fields are {sorted(names)}")
    return replace(icfg, **sets)


# ---- initial state, linear start, growth check, learning rates ----
def theta_initial_state(phys, iface: InterfaceParams, x, y):
    """(rho, u, v, p, Y_h) at t = 0 for the interface theta, with a newly built p0 table."""
    eta, delta = iface.eta(y), iface.delta()
    Yh = 0.5 * (1.0 + torch.tanh((x - eta) / delta))
    R = Yh * phys.R_h + (1.0 - Yh) * phys.R_l
    p = torch.exp(phys.mean_log_pressure(x, delta=delta, eta_fn=iface.eta, nx=iface.p0_nx, nq=iface.p0_nq))
    zero = torch.zeros_like(x)
    return p / (R * phys.T0), zero, zero.clone(), p, Yh


def linear_start(obs, phys, icfg: InverseCfg, adam_steps: int = 300, lbfgs_iters: int = 50) -> dict:
    """Theta from the observations at the first time t1, assuming linear growth from rest. The interface at t1 is fitted
    with the thickness D (field data) or alone (contour data), and each mode is divided by cosh(gamma_m t1). Returns
    {t1, C, S, D, gamma, c, s}, with C and S at t1, and c and s at t = 0."""
    from .evaluate import growth_rate
    kind = icfg.data_type
    if kind not in ("field", "contour"):
        raise ValueError(f"theta_init = 'linear' needs field or contour data (an interface position at t1), not {kind!r}")
    modes = [int(m) for m in icfg.modes]
    M = len(modes)
    X = obs.X.detach().to(device="cpu", dtype=torch.float64)
    sel = X[:, 0] == X[:, 0].min()
    t1 = float(X[:, 0].min())
    x, y = X[sel, 1:2], X[sel, 2:3]
    k = torch.tensor(modes, dtype=torch.float64) * (2.0 * math.pi / phys.Ly)
    B = torch.cat([torch.cos(y * k), torch.sin(y * k)], 1)  # [n, 2 M]
    if kind == "field":
        Yo = obs.values.detach().to(device="cpu", dtype=torch.float64)[sel]
        th = torch.zeros(2 * M + 1, dtype=torch.float64)
        th[2 * M] = math.log(float(phys.delta))
        th.requires_grad_(True)

        def loss():
            eta = 0.5 * phys.Lx + B @ th[:2 * M].unsqueeze(1)
            return ((torch.sigmoid(2.0 * (x - eta) / torch.exp(th[2 * M])) - Yo) ** 2).mean()

        with torch.enable_grad():
            opt = torch.optim.Adam([th], lr=1e-2)
            for _ in range(int(adam_steps)):
                opt.zero_grad()
                L = loss()
                L.backward()
                opt.step()
            if lbfgs_iters:
                opt = torch.optim.LBFGS([th], max_iter=int(lbfgs_iters), line_search_fn="strong_wolfe")

                def closure():
                    opt.zero_grad()
                    L = loss()
                    L.backward()
                    return L
                opt.step(closure)
        v = th.detach()
        C, S_, D = v[:M].numpy(), v[M:2 * M].numpy(), float(torch.exp(v[2 * M]))
    else:
        coef = np.linalg.lstsq(B.numpy(), (x - 0.5 * phys.Lx).numpy().ravel(), rcond=None)[0]
        C, S_, D = coef[:M], coef[M:], float(phys.delta)
    gamma = np.array([growth_rate(replace(phys, delta=D), m) for m in modes])
    ch = np.cosh(gamma * t1)
    return {"t1": t1, "C": C.tolist(), "S": S_.tolist(), "D": D, "gamma": gamma.tolist(), "c": (C / ch).tolist(),
            "s": (S_ / ch).tolist()}


GATE_KA = 0.3  # largest initial k a for which truth_growth applies (linear regime)
GATE_TOL = 0.10  # largest accepted relative deviation of a_m(t) / a_m(0) from cosh(gamma_m t)


def truth_growth(truth, phys_true, times, n_pts: int = 140) -> dict:
    """Check that the truth grows as linear theory, a_m(t) / a_m(0) = cosh(gamma_m t), at `times`. The entry 'gate' is
    'passed', 'failed', or the reason why the check does not apply. It only informs the report."""
    from .evaluate import growth_rate, growth_records, initial_modes
    modes = initial_modes(phys_true)
    t = [0.0] + sorted({float(v) for v in times if float(v) > 0})
    ka = max((2.0 * math.pi * m / phys_true.Ly * a for m, a in modes), default=0.0)
    out = {"ka_max": ka, "times": t, "ka_limit": GATE_KA, "tol": GATE_TOL}
    if not modes:
        out["gate"] = "flat truth, not gated"
    elif ka > GATE_KA:
        out["gate"] = "nonlinear, not gated"
    elif truth.kind != "twin":
        out["gate"] = "no truth model, not gated"
    else:
        rec = growth_records(truth.model, phys_true, t, n_pts)
        rows, worst = {}, 0.0
        for m, a0 in modes:
            g = growth_rate(phys_true, m)
            r = rec["amp"][:, m] / max(float(rec["amp"][0, m]), 1e-300) / np.cosh(g * np.asarray(t))
            rows[str(m)] = {"gamma": g, "a0": a0, "ratio_over_cosh": r.tolist()}
            worst = max(worst, float(np.max(np.abs(r[1:] - 1.0))))
        out.update(modes=rows, max_dev=worst, gate="passed" if worst <= GATE_TOL else "failed")
    return out


def theta_lr_factor(icfg: InverseCfg, epoch: int, epochs: int, freeze_epochs: int) -> float:
    """Factor on the learning rates of theta: 0 while frozen, then a linear ramp, then 1 or a cosine down to 0."""
    e = int(epoch) - int(freeze_epochs)
    if e < 0:
        return 0.0
    warm = int(round(float(icfg.ic_warm_frac) * epochs))
    if warm and e < warm:
        return (e + 1) / warm
    if icfg.lr_ic_schedule == "cosine":
        span = int(epochs) - 1 - int(freeze_epochs) - warm  # from the end of the ramp to the last epoch
        return 0.5 * (1.0 + math.cos(math.pi * min(e - warm, span) / span)) if span > 0 else 0.0
    return 1.0


# ---- trainer ----
class InverseTrainer(Trainer):
    """Trainer with a trainable interface theta and a data loss. Theta enters through the IC loss with the soft map, and
    through every evaluation of the network with the hard map."""

    def __init__(self, cfg: RunCfg, icfg: InverseCfg, run_dir=None, device="cpu", verbose=True):
        ansatz = cfg.model.ansatz
        self.hard = ansatz == "hard_ic"
        warn = []
        if self.hard:
            warn = check_hard(cfg, icfg)
        else:
            if ansatz != "soft":
                raise ValueError(f"the inverse problem needs model.ansatz = 'soft' or 'hard_ic', not {ansatz!r}")
            if cfg.train.pde_band != "ic":
                raise ValueError(f"the soft inverse problem needs train.pde_band = 'ic', not {cfg.train.pde_band!r}")
        check_inverse_cfg(icfg)
        self.phys_true = truth_physics(icfg, cfg.physics)
        cfg = copy.deepcopy(cfg)
        # scales of the nominal mode with zero amplitude, so that nothing of the true interface enters
        cfg.physics.modes = [[int(icfg.nominal_mode), 0.0, 0.0]]
        if icfg.learn_delta:
            cfg.physics.delta = icfg.delta_init_factor * cfg.physics.delta
        super().__init__(cfg, run_dir=run_dir, device=device, verbose=verbose)
        for msg in warn:
            if verbose:
                print(f"WARNING [{cfg.name}] {msg}", flush=True)
        self.icfg = icfg
        self.iface = InterfaceParams(icfg, self.phys, self.dtype).to(self.device)
        if self.hard:
            self.model.set_ic(self.iface)  # not a submodule, so theta stays out of the network's optimizer
        groups = [{"params": [self.iface.c, self.iface.s], "lr": icfg.lr_ic}]
        if icfg.learn_delta:
            groups.append({"params": [self.iface.zeta], "lr": icfg.lr_delta})
        self.opt_ic = torch.optim.Adam(groups)
        self.truth = Truth(icfg, self.phys, self.dtype, self.device)
        self.obs = Observations(icfg, self.phys, self.truth, self.dtype, self.device)
        self.freeze_epochs = int(round(icfg.freeze_frac * cfg.train.epochs))
        self.hist = []
        self._t0_loss = None  # last PDE loss on the t = 0 slice (hard map)
        self.linear_start_info = None  # result of linear_start, for the report
        self._init_theta()
        t1 = min(float(t) for t in icfg.obs_times)
        self.growth_gate = truth_growth(self.truth, self.phys_true, [f * t1 for f in (0.25, 0.5, 0.75, 1.0)])
        self._resample_ic(0)

    def _init_theta(self):
        """Set theta by theta_init: the random draw, the result of linear_start, or the true interface."""
        ic = self.icfg
        if ic.theta_init == "random":
            self.iface.clamp_delta(ic.delta_range)
            return
        modes = list(ic.modes)
        c_t, s_t = true_coefficients(self.phys_true, modes)
        if ic.theta_init == "truth":
            self.iface.set_coefficients(c_t, s_t, self.phys_true.delta)
        else:
            ls = linear_start(self.obs, self.phys, ic)
            self.iface.set_coefficients(ls["c"], ls["s"], ls["D"] if ic.data_type == "field" and ic.learn_delta else None)
        self.iface.clamp_delta(ic.delta_range)
        if ic.theta_init == "linear":
            c, s, d = self.iface.numpy()
            self.linear_start_info = {**ls, **score(c, s, c_t, s_t, modes, self.phys.Ly, d, self.phys_true.delta)}

    def _start_band(self, X, lo, hi, width, stream, epoch):
        """Hard map: move rows lo:hi of a PDE draw, the band share, to |x - eta0(y; theta)| <= width Delta(theta). Rows
        that the search does not fill keep the nominal band. Trainer.__init__ calls this before theta exists."""
        iface = getattr(self, "iface", None)
        if not self.hard or iface is None or hi <= lo:
            return super()._start_band(X, lo, hi, width, stream, epoch)
        tc = self.cfg.train
        with torch.no_grad():
            w = float(width) * float(iface.delta()) / self.phys.delta  # width in units of phys.delta
        P = S.level_band(self.phys, lambda xy: xy[:, 0:1] - iface.eta(xy[:, 1:2]), hi - lo, w, tc.seed, stream, epoch,
                         self.dtype, self.device, pool=int(tc.pde_band_pool))
        out = X.clone()
        out[lo:lo + P.shape[0], 1:3] = P
        return out

    @torch.no_grad()
    def _resample_ic(self, epoch):
        tc = self.cfg.train
        n_band = int(round(tc.ic_band_frac * tc.n_ic))
        u = S._lhs(tc.n_ic - n_band, 2, tc.seed, "ic", epoch + 1) * np.array([self.phys.Lx, self.phys.Ly])
        pts = [u]
        if n_band:
            v = S._lhs(n_band, 2, tc.seed, "icband", epoch + 1)
            yb = v[:, 1] * self.phys.Ly
            eta = self.iface.eta(torch.tensor(yb, dtype=self.dtype, device=self.device).reshape(-1, 1)).cpu().numpy().ravel()
            half = tc.ic_band_width * float(self.iface.delta())
            xb = np.clip(eta + (2.0 * v[:, 0] - 1.0) * half, 0.0, self.phys.Lx)
            pts.append(np.stack([xb, yb], 1))
        xy = np.concatenate(pts, 0)
        self.X_ic = torch.tensor(np.concatenate([np.zeros((xy.shape[0], 1)), xy], 1), dtype=self.dtype, device=self.device)

    def losses(self, X_pde):
        if self.hard:
            return self._losses_hard(X_pde)
        tc = self.cfg.train
        causal = {"eps": tc.causal_eps, "bins": tc.causal_bins, "t_hi": self.t_hi(self.epoch)} if tc.causal else None
        L_pde, pde_parts, _, info = Lz.pde_loss(self.model, self.phys, X_pde, tc.residual_norm, causal)
        x, y = self.X_ic[:, 1:2], self.X_ic[:, 2:3]
        exact = self.phys.initial_state(x, y, eta=self.iface.eta(y), delta=self.iface.delta(), eta_fn=self.iface.eta)
        L_ic, ic_parts = Lz.ic_loss(self.model, self.phys, self.X_ic, Y_loss=tc.ic_Y_loss, exact=exact)
        L_bc, bc_parts = Lz.bc_loss(self.model, self.phys, self.B)
        L_data = self.obs.loss(self.model, self.epoch)
        info["data"] = float(L_data)
        return [L_pde, L_ic, L_bc, L_data], {"pde": pde_parts, "ic": ic_parts, "bc": bc_parts, "info": info}

    def _losses_hard(self, X_pde):
        """Losses of the hard map. The PDE loss includes the t = 0 slice (the last pde_t0_points rows of X_ic), and the
        IC loss is 0 by construction, with zero parts for the log."""
        tc = self.cfg.train
        causal = {"eps": tc.causal_eps, "bins": tc.causal_bins, "t_hi": self.t_hi(self.epoch)} if tc.causal else None
        L_pde, pde_parts, _, info = Lz.pde_loss(self.model, self.phys, X_pde, tc.residual_norm, causal)
        if tc.pde_t0_weight > 0:
            n0 = min(int(tc.pde_t0_points), self.X_ic.shape[0])
            L0, parts0, _, _ = Lz.pde_loss(self.model, self.phys, self.X_ic[self.X_ic.shape[0] - n0:], tc.residual_norm)
            L_pde = L_pde + tc.pde_t0_weight * L0
            info.update({f"t0_{k}": float(v) for k, v in parts0.items()})
            self._t0_loss = float(L0)
        if tc.pde_band == "net":
            info["band_net"] = float(self.band_net)  # share of the band inside the network's mixing layer
        zero = L_pde.new_zeros(())
        L_ic, ic_parts = zero, {k: zero for k in ("rho", "u", "v", "p", "Y")}
        L_bc, bc_parts = Lz.bc_loss(self.model, self.phys, self.B)
        L_data = self.obs.loss(self.model, self.epoch)
        info["data"] = float(L_data)
        return [L_pde, L_ic, L_bc, L_data], {"pde": pde_parts, "ic": ic_parts, "bc": bc_parts, "info": info}

    def total_loss(self, X_pde, epoch):
        Ls, parts = self.losses(X_pde)
        if self.weights.needs_update(epoch):
            self.weights.update(self.model, Ls[:3])
        w = list(self.weights(epoch)) + [self.icfg.w_data]
        total = sum(wi * Li for wi, Li in zip(w, Ls)) + self.icfg.reg * self.iface.regularizer() + self._extra_terms(parts)
        return total, Ls[:3], w[:3], parts

    def _theta_requires_grad(self, on):
        """Make theta trainable or freeze it, in which case the p0 table needs no graph."""
        self.iface.c.requires_grad_(on)
        self.iface.s.requires_grad_(on)
        self.iface.zeta.requires_grad_(bool(on and self.icfg.learn_delta))

    def fit(self, resume=False, max_wall_s=None, stop_epoch=None):
        """Train to cfg.train.epochs and return the report (inverse_report.json). resume=True continues from ckpt.pt,
        otherwise the old outputs in run_dir are removed. max_wall_s limits the wall time [s], and stop_epoch stops as
        if interrupted and returns None."""
        tc, ic = self.cfg.train, self.icfg
        if resume and self.load():
            if self.verbose:
                print(f"[{self.cfg.name}] resumed at epoch {self.epoch}", flush=True)
        else:
            for f in ("log.csv", "ckpt.pt", "inverse_report.json", "inverse_final.pt"):
                if (self.run_dir / f).exists():
                    (self.run_dir / f).unlink()
        self.cfg.save(self.run_dir / "config.json")
        with open(self.run_dir / "inverse_config.json", "w") as f:
            json.dump(asdict(ic), f, indent=2)
        lr_sched = ic.lr_ic_schedule != "constant" or float(ic.ic_warm_frac) > 0
        lr_base = [float(ic.lr_ic)] + ([float(ic.lr_delta)] if ic.learn_delta else [])
        t_last = time.time()
        while self.epoch < tc.epochs:
            if max_wall_s is not None and self.wall >= max_wall_s:
                break
            if stop_epoch is not None and self.epoch >= stop_epoch:
                self.save()
                return None
            if self.epoch and ic.ic_resample_every and self.epoch % ic.ic_resample_every == 0:
                self._resample_ic(self.epoch)
            released = self.epoch >= self.freeze_epochs
            if self.hard:
                self._theta_requires_grad(released)
                self.iface.begin_step()  # one p0 table for all evaluations of this step
            if lr_sched:
                fac = theta_lr_factor(ic, self.epoch, tc.epochs, self.freeze_epochs)
                for g, lr in zip(self.opt_ic.param_groups, lr_base):
                    g["lr"] = lr * fac
            X = self._points_for_epoch(self.epoch)
            t0 = time.time()
            self.opt.zero_grad(set_to_none=True)
            self.opt_ic.zero_grad(set_to_none=True)
            total, Ls, w, parts = self.total_loss(X, self.epoch)
            if not math.isfinite(float(total)):
                raise FloatingPointError(f"non-finite loss at epoch {self.epoch}")
            total.backward()
            if tc.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), tc.grad_clip)
            self.opt.step()
            if released:
                if ic.clip_ic:
                    torch.nn.utils.clip_grad_norm_([self.iface.c, self.iface.s], ic.clip_ic)
                self.opt_ic.step()
                self.iface.clamp_delta(ic.delta_range)
            if self.sched:
                self.sched.step()
            self.wall += time.time() - t0
            if self.epoch % tc.log_every == 0 or self.epoch == tc.epochs - 1:
                self._log(self.epoch, total.detach(), [L.detach() for L in Ls], w, parts,
                          self.opt.param_groups[0]["lr"], time.time() - t_last)
                c, s, d = self.iface.numpy()
                row = {"epoch": self.epoch, "c": c.tolist(), "s": s.tolist(), "delta": d,
                       "data": parts["info"]["data"], "ic": float(Ls[1]), "pde": float(Ls[0])}
                if self.hard:
                    row.update(t0=self._t0_loss, ic_exact=self.ic_exact())
                self.hist.append(row)
                t_last = time.time()
            self.epoch += 1
            if tc.ckpt_every and self.epoch % tc.ckpt_every == 0:
                self.save()
        self.save()
        torch.save({"model": self.model.state_dict(), "iface": self.iface.state_dict()}, self.run_dir / "inverse_final.pt")
        return self._report()

    # ---- checkpoints ----
    def save(self, name="ckpt.pt"):
        """Write a checkpoint: the state of Trainer, theta with the optimizer, the history, and the IC points."""
        state = {"epoch": self.epoch, "wall": self.wall, "lbfgs_done": self.lbfgs_done,
                 "model": self.model.state_dict(), "opt": self.opt.state_dict(),
                 "sched": self.sched.state_dict() if self.sched else None, "lbfgs": None,
                 "X_pde": self.X_pde, "weights": self.weights.state_dict(), "config": self.cfg.to_dict(),
                 "band_net": self.band_net, "iface": self.iface.state_dict(), "opt_ic": self.opt_ic.state_dict(),
                 "hist": self.hist, "X_ic": self.X_ic, "inverse": asdict(self.icfg)}
        tmp = self.run_dir / (name + ".tmp")
        torch.save(state, tmp)
        os.replace(tmp, self.run_dir / name)

    def load(self, name="ckpt.pt") -> bool:
        """Resume from a checkpoint with the same configurations, and return False if there is none."""
        path = self.run_dir / name
        if not path.exists():
            return False
        state = torch.load(path, map_location=self.device, weights_only=False)
        if "iface" not in state:
            raise RuntimeError(f"{path} is not a checkpoint of the inverse problem")
        self._check_inverse(state.get("inverse"))
        if not super().load(name):
            return False
        self.iface.load_state_dict(state["iface"])
        self.opt_ic.load_state_dict(state["opt_ic"])
        self.hist = list(state["hist"])
        self.X_ic = state["X_ic"]
        return True

    def _check_inverse(self, saved):
        """Raise if a checkpoint has another inverse configuration (only warn if RTPINN_STRICT_RESUME=0). Keys missing
        in the checkpoint count as defaults."""
        if not saved:
            return
        cur, dflt = asdict(self.icfg), asdict(InverseCfg())
        old = lambda k: saved[k] if k in saved else dflt.get(k)
        diff = sorted(k for k in set(saved) | set(cur) if old(k) != cur.get(k))
        if diff:
            msg = f"[{self.cfg.name}] checkpoint inverse config differs from the current one in: {', '.join(diff)}"
            if os.environ.get("RTPINN_STRICT_RESUME", "1") == "1":
                raise RuntimeError(msg + " (use another run folder, or set RTPINN_STRICT_RESUME=0 to resume anyway)")
            print("WARNING " + msg, flush=True)

    # ---- diagnostics and report ----
    @torch.no_grad()
    def ic_exact(self, n: int = 256) -> float:
        """Largest error of the hard map at t = 0 against the initial state of theta, on at most n points. It is
        relative for rho and p, and a stale p0 table would make it large."""
        X0 = self.X_ic[:: max(1, self.X_ic.shape[0] // n)][:n]
        q = self.model.primitives(X0)
        ex = theta_initial_state(self.phys, self.iface, X0[:, 1:2], X0[:, 2:3])
        err = 0.0
        for i, (a, b) in enumerate(zip(q, ex)):
            d = (a - b).abs()
            err = max(err, float((d / b.abs() if i in (0, 3) else d).max()))
        return err

    def _report(self):
        modes = list(self.icfg.modes)
        c_t, s_t = true_coefficients(self.phys_true, modes)
        c, s, d = self.iface.numpy()
        rep = score(c, s, c_t, s_t, modes, self.phys.Ly, d, self.phys_true.delta)
        rep.update(modes=modes, c_true=c_t.tolist(), s_true=s_t.tolist(), c_rec=c.tolist(), s_rec=s.tolist(),
                   delta_true=self.phys_true.delta, delta_init=float(self.phys.delta), delta_rec=d,
                   history=self.hist, inverse=asdict(self.icfg), wall_s=self.wall, epochs=self.epoch,
                   n_obs=int(self.obs.values.numel()), band_fraction=self.obs.band_fraction)
        ex = [h["ic_exact"] for h in self.hist if h.get("ic_exact") is not None]
        rep.update(ansatz=self.cfg.model.ansatz, theta_init=self.icfg.theta_init,
                   p0_table=[self.iface.p0_nx, self.iface.p0_nq] if self.hard else None,
                   nominal_mode=int(self.icfg.nominal_mode), ic_exact_max=max(ex) if ex else None,
                   linear_start=self.linear_start_info, truth_growth=self.growth_gate)
        if self.truth.kind == "twin":
            rep["truth_fit"] = truth_fit(self.model, self.phys, self.truth.model, self.phys_true, self.icfg)
        with open(self.run_dir / "inverse_report.json", "w") as f:
            json.dump(rep, f, indent=2)
        return rep


@torch.no_grad()
def truth_fit(model, phys, twin, twin_phys, icfg, n_pts: int = 140) -> dict:
    """Comparison with the twin at t1/2, midway between the observations, and at the last one: rms(Y - Y_twin) /
    std(Y_twin) and the column-height amplitudes of icfg.modes."""
    from . import diagnostics as D
    T = sorted(float(t) for t in icfg.obs_times)
    times = [0.5 * T[0]] + [0.5 * (a + b) for a, b in zip(T[:-1], T[1:])] + [T[-1]]
    x, y = D.grid(phys, n_pts)
    fi = D.evaluate_fields(model, times, x, y)
    ft = D.evaluate_fields(twin, times, x, y)
    modes = [int(m) for m in icfg.modes]
    rows = []
    for i, t in enumerate(times):
        Yi, Yt = fi["Y"][i], ft["Y"][i]
        amp = []
        for f, ph in ((fi, phys), (ft, twin_phys)):
            _, _, eta = D.snapshot_record(x, y, *(f[k][i] for k in ("rho", "u", "v", "p", "Y")), ph)
            amp.append(np.abs(D.mode_spectrum(eta)[0])[modes].tolist())
        rows.append({"t": t, "Y_err": float(np.sqrt(np.mean((Yi - Yt) ** 2) / max(float(np.var(Yt)), 1e-300))),
                     "amp": amp[0], "amp_twin": amp[1]})
    return {"n_pts": int(n_pts), "modes": modes, "rows": rows}


def load_inverse(run_dir, device="cpu"):
    """(cfg, icfg, model, iface) of a finished training in run_dir, with the model in eval mode and theta frozen."""
    from .model import RTNet
    from .train import _dtype, resolve_device
    run_dir = Path(run_dir)
    device = resolve_device(device)
    cfg = RunCfg.load(run_dir / "config.json")
    icfg = InverseCfg(**json.loads((run_dir / "inverse_config.json").read_text()))
    dt = _dtype(cfg.train.dtype)
    model = RTNet(cfg.model, cfg.physics, dtype=dt, seed=cfg.train.seed)
    iface = InterfaceParams(icfg, cfg.physics, dt)
    st = torch.load(run_dir / "inverse_final.pt", map_location=device, weights_only=True)
    model.load_state_dict(st["model"])
    iface.load_state_dict(st["iface"])
    for p in iface.parameters():
        p.requires_grad_(False)
    model, iface = model.to(device).eval(), iface.to(device)
    if cfg.model.ansatz == "hard_ic":
        model.set_ic(iface)
    return cfg, icfg, model, iface
