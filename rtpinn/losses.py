"""Losses of the PDE residuals, the initial state, and the boundary conditions, and the schemes that weight them."""
from __future__ import annotations

import torch
import torch.nn.functional as F

EQUATIONS = ("mass", "species", "mom_x", "mom_y", "energy")


def pde_residuals(model, phys, X, normalize: bool):
    """The points X with requires_grad and the residual dict there, divided by the residual scales if `normalize`."""
    X = X.detach().requires_grad_(True)
    r = phys.residuals(X, model.primitives(X))
    if normalize:
        s = phys.residual_scales()
        r = {k: v / s[k] for k, v in r.items()}
    return X, r


def squared_residual(r, eq_weights=None):
    """sum_k w_k r_k^2 at every point, [N, 1], with w = eq_weights in the order of EQUATIONS (None: all 1)."""
    if eq_weights is None:
        return sum(v ** 2 for v in r.values())
    return sum(float(w) * r[k] ** 2 for k, w in zip(EQUATIONS, eq_weights))


def causal_bin_losses(t, sq, bins: int, t_hi: float, t_lo: float = 0.0):
    """Bin index per point and mean of sq per bin for `bins` equal time bins on [t_lo, t_hi], with t and sq [N]."""
    b = torch.clamp(((t.detach() - t_lo) / (t_hi - t_lo) * bins).long(), 0, bins - 1)
    sums = torch.zeros(bins, dtype=sq.dtype, device=sq.device).index_add_(0, b, sq)
    cnts = torch.zeros(bins, dtype=sq.dtype, device=sq.device).index_add_(0, b, torch.ones_like(sq))
    return b, sums / cnts.clamp_min(1.0)


def causal_weights(Lb, eps: float):
    """w_i = exp(-eps sum_{j<i} L_j) for the bin losses Lb, without a gradient."""
    with torch.no_grad():
        return torch.exp(-eps * torch.cumsum(torch.cat([Lb.new_zeros(1), Lb[:-1]]), 0))


def pde_loss(model, phys, X, normalize: bool, causal: dict | None = None, eq_weights=None):
    """Mean over X of the summed squared residuals, with the mean per equation, the sum per point, and an info dict.
    `causal` (keys eps, bins, t_hi, t_lo) weights the time bins with causal_weights. eq_weights weights the equations in
    the loss and in the sum per point, but not in the means per equation."""
    X, r = pde_residuals(model, phys, X, normalize)
    sq = squared_residual(r, eq_weights)  # [N, 1]
    parts = {k: (v ** 2).mean() for k, v in r.items()}
    info = {}
    if causal:
        _, Lb = causal_bin_losses(X[:, 0], sq[:, 0], causal["bins"], causal.get("t_hi", phys.t_max),
                                  causal.get("t_lo", phys.t_min))
        w = causal_weights(Lb, causal["eps"])
        loss = (w * Lb).mean()
        info["causal_min_w"] = float(w.min())
    else:
        loss = sq.mean()
    return loss, parts, sq.detach(), info


class _FrozenState:
    """The initial state held fixed in time, in the place of a model. The term 0 |X|^2 keeps an autograd graph to X,
    also for the second derivatives of the viscous terms."""

    def __init__(self, phys):
        self.phys = phys

    def primitives(self, X):
        z = 0.0 * (X * X).sum(1, keepdim=True)
        return tuple(q + z for q in self.phys.initial_state(X[:, 1:2], X[:, 2:3]))


def flat_interface(phys) -> bool:
    """True if each mode has amplitude 0 or wavenumber 0, as in the nominal interface of the inverse problem."""
    return all(float(n) == 0.0 or float(a) == 0.0 for n, a, _ in phys.modes)


def frozen_loss(phys, X, normalize: bool, chunk: int = 8192, eq_weights=None) -> float:
    """PDE loss at X of the initial state held fixed in time, as in pde_loss but without causal weights.
    The causal eps is train.causal_eps_rel divided by it."""
    frozen, total = _FrozenState(phys), 0.0
    with torch.enable_grad():
        for i in range(0, X.shape[0], chunk):
            _, r = pde_residuals(frozen, phys, X[i:i + chunk], normalize)
            total += float(squared_residual({k: v.detach() for k, v in r.items()}, eq_weights).sum())
    return total / max(int(X.shape[0]), 1)


def ic_loss(model, phys, X_ic, Y_loss: str = "mse", exact=None):
    """(sum, parts) of the mean squared errors of the five variables against `exact` (default: the initial state).
    Y_loss = 'bce' takes the cross-entropy of Y_h minus the entropy of the target, which is 0 at a perfect fit and
    has no dead zone where the sigmoid saturates."""
    raw = model(X_ic)
    q = model.primitives(X_ic, raw=raw)
    if exact is None:
        exact = phys.initial_state(X_ic[:, 1:2], X_ic[:, 2:3])
    parts = {n: ((a - b) ** 2).mean() for n, a, b in zip(("rho", "u", "v", "p", "Y"), q, exact)}
    if Y_loss == "bce":
        Yt = exact[4].clamp(1e-7, 1 - 1e-7)
        bce = F.binary_cross_entropy_with_logits(raw[:, 4:5], Yt, reduction="none")
        ent = -(Yt * torch.log(Yt) + (1 - Yt) * torch.log1p(-Yt))
        parts["Y"] = (bce - ent).mean()
    if model.output_scaling:
        # velocities in units of U0, so that all terms are O(1)
        U0 = phys.U0
        parts["u"] = parts["u"] / U0 ** 2
        parts["v"] = parts["v"] / U0 ** 2
    return sum(parts.values()), parts


def bc_loss(model, phys, B):
    """Walls: u = 0 (also v = 0 for no-slip), Y_h = 0 at x = 0, and Y_h = 1 at x = Lx. Periodicity in y is imposed on
    the raw outputs, which is equivalent because the output maps are one-to-one."""
    parts = {}
    if not model.periodic_y:
        parts["periodic"] = ((model(B["per0"]) - model(B["per1"])) ** 2).mean()
    r0, u0, v0, p0, Y0 = model.primitives(B["wall0"])
    r1, u1, v1, p1, Y1 = model.primitives(B["wall1"])
    scale = phys.U0 ** 2 if model.output_scaling else 1.0
    parts["u_wall"] = ((u0 ** 2).mean() + (u1 ** 2).mean()) / scale
    if phys.wall_bc == "noslip":
        parts["v_wall"] = ((v0 ** 2).mean() + (v1 ** 2).mean()) / scale
    parts["Y_wall"] = (Y0 ** 2).mean() + ((Y1 - 1.0) ** 2).mean()
    return sum(parts.values()), parts


class Weights:
    """Weights of the PDE, IC, and BC losses: 'fixed' (w_stage1), 'two_stage' (w_stage2 from switch_epoch on), or
    'gradnorm' (Wang et al. 2023), updated every gradnorm_every epochs with sum_j |grad L_j| / |grad L_i|."""

    def __init__(self, cfg):
        self.scheme = cfg.weighting
        self.s1 = list(cfg.w_stage1)
        self.s2 = list(cfg.w_stage2)
        self.switch = cfg.switch_epoch
        self.every = cfg.gradnorm_every
        self.alpha = cfg.gradnorm_alpha
        self.clip = tuple(cfg.gradnorm_clip)
        self.lam = list(cfg.w_stage1)

    def needs_update(self, epoch):
        return self.scheme == "gradnorm" and epoch % self.every == 0

    def update(self, model, losses):
        """Update the 'gradnorm' weights (moving averages) from the losses [L_pde, L_ic, L_bc]."""
        params = [p for p in model.parameters() if p.requires_grad]
        norms = []
        for L in losses:
            g = torch.autograd.grad(L, params, retain_graph=True, allow_unused=True)
            norms.append(torch.sqrt(sum((gi.detach() ** 2).sum() for gi in g if gi is not None)).item())
        total = sum(norms)
        lo, hi = self.clip
        for i, n in enumerate(norms):
            # clipped because the gradient of a satisfied term vanishes
            lam_hat = min(max(total / max(n, 1e-12), lo), hi)
            self.lam[i] = self.alpha * self.lam[i] + (1.0 - self.alpha) * lam_hat

    def __call__(self, epoch):
        if self.scheme == "two_stage":
            return self.s1 if epoch < self.switch else self.s2
        if self.scheme == "fixed":
            return self.s1
        if self.scheme == "gradnorm":
            return self.lam
        raise ValueError(self.scheme)

    def state_dict(self):
        return {"lam": list(self.lam)}

    def load_state_dict(self, d):
        self.lam = list(d["lam"])
