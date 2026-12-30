"""Collocation points: Latin hypercube sampling (LHS), residual-based adaptive distribution (RAD), and interface bands.

Each draw is seeded by (seed, stream, epoch), so a resumed training gets the same points. The 'ic' band lies around the
initial interface, or in time marching around the interface at the start of the window. The 'net' band follows the
mixing layer of the current network. Times start at physics.t_min.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import qmc

STREAMS = {"pde": 1, "ic": 2, "bc": 3, "pool": 4, "data": 5, "icband": 6, "netband": 7, "netpool": 8,
           "startband": 9, "startpool": 10, "startic": 11}
NET_BAND_Y = (0.01, 0.99)  # limits of Y_h in the 'net' band
NET_BAND_BINS = 16  # time bins of the 'net' band, equally probable for the drawn times
NET_BAND_PASSES = 8  # maximum number of candidate pools per band draw


def _lhs(n, d, seed, stream, epoch):
    rng = np.random.default_rng([int(seed), STREAMS[stream], int(epoch)])
    return qmc.LatinHypercube(d=d, seed=rng).random(n)


def _to_domain(phys, u, t_hi=None, band_frac: float = 0.0, band_width: float = 4.0, t_power: float = 1.0):
    """Map LHS points u in [0, 1)^3 to (t, x, y), with t = t_min + (t_hi - t_min) u_t^t_power (> 1 favors early times).
    The first round(band_frac n) points are uniform across the band |x - eta0(y)| <= band_width Delta. They are a random
    subset because the rows of an LHS draw are in random order."""
    t_hi = phys.t_max if t_hi is None else t_hi
    pts = u * np.array([1.0, phys.Lx, phys.Ly])
    pts[:, 0] = phys.t_min + (t_hi - phys.t_min) * u[:, 0] ** t_power
    n_band = int(round(band_frac * u.shape[0]))
    if n_band:
        yb = pts[:n_band, 2]
        eta = phys.eta(torch.tensor(yb, dtype=torch.float64).reshape(-1, 1)).numpy().ravel()
        pts[:n_band, 1] = np.clip(eta + (2.0 * u[:n_band, 1] - 1.0) * band_width * phys.delta, 0.0, phys.Lx)
    return pts


def interior(phys, n, seed, epoch, dtype, device, t_hi=None, band_frac: float = 0.0, band_width: float = 4.0,
             t_power: float = 1.0):
    """n LHS points (t, x, y) of the domain up to t_hi (default t_max), with the options of _to_domain."""
    u = _lhs(n, 3, seed, "pde", epoch)
    pts = _to_domain(phys, u, t_hi, band_frac, band_width, t_power)
    return torch.tensor(pts, dtype=dtype, device=device)


def pool(phys, n, seed, epoch, dtype, device, t_hi=None, band_frac: float = 0.0, band_width: float = 4.0,
         t_power: float = 1.0):
    """Candidate pool of RAD, as interior but from another random stream."""
    u = _lhs(n, 3, seed, "pool", epoch)
    pts = _to_domain(phys, u, t_hi, band_frac, band_width, t_power)
    return torch.tensor(pts, dtype=dtype, device=device)


def net_band(phys, Yfn, X, band_frac: float, seed, stream, epoch, t_hi=None, t_power: float = 1.0, pool: int = 4,
             batch: int = 8192):
    """Move the first round(band_frac n) rows of X into the mixing layer, NET_BAND_Y[0] < Yfn(points) < NET_BAND_Y[1].
    The layer points come from LHS pools of pool * n candidates and keep the time distribution of the rows they replace.
    Returns (points, number of rows moved), or (X, 0) if fewer than half of the rows can be moved."""
    n = X.shape[0]
    n_band = int(round(band_frac * n))
    if n_band <= 0:
        return X, 0
    t_hi = phys.t_max if t_hi is None else t_hi
    lo, hi = NET_BAND_Y
    nb = NET_BAND_BINS
    edges = phys.t_min + (t_hi - phys.t_min) * (np.arange(nb + 1) / nb) ** t_power

    def bins(t):
        return np.clip(np.searchsorted(edges, t, side="right") - 1, 0, nb - 1)

    rows = bins(X[:n_band, 0].detach().cpu().double().numpy())
    need = np.bincount(rows, minlength=nb)
    have = np.zeros(nb, dtype=np.int64)
    found = [[] for _ in range(nb)]
    m = int(pool) * n
    for k in range(NET_BAND_PASSES):
        if (have >= need).all():
            break
        rng = np.random.default_rng([int(seed), STREAMS[stream], int(epoch), k])
        P = _to_domain(phys, qmc.LatinHypercube(d=3, seed=rng).random(m), t_hi, t_power=t_power)
        Pt = torch.tensor(P, dtype=X.dtype, device=X.device)
        with torch.no_grad():
            Y = torch.cat([Yfn(Pt[i:i + batch]).reshape(-1) for i in range(0, m, batch)])
        idx = np.nonzero(((Y > lo) & (Y < hi)).cpu().numpy())[0]
        b_idx = bins(P[idx, 0])
        for b in range(nb):
            take = int(need[b] - have[b])
            if take > 0:
                sel = idx[b_idx == b][:take]
                if sel.size:
                    found[b].append(Pt[torch.as_tensor(sel, device=X.device)])
                    have[b] += sel.size
    n_net = int(np.minimum(have, need).sum())
    if 2 * n_net < n_band:
        return X, 0
    out = X.clone()
    for b in range(nb):
        if have[b]:
            pos = np.nonzero(rows == b)[0][:have[b]]
            out[torch.as_tensor(pos, device=X.device)] = torch.cat(found[b])
    return out, n_net


def initial(phys, n, seed, dtype, device, band_frac: float = 0.0, band_width: float = 3.0):
    """n LHS points at t = physics.t_min, the last round(band_frac n) of them uniform across the band
    |x - eta0(y)| <= band_width Delta."""
    n_band = int(round(band_frac * n))
    u = _lhs(n - n_band, 2, seed, "ic", 0)
    xy = u * np.array([phys.Lx, phys.Ly])
    if n_band:
        v = _lhs(n_band, 2, seed, "ic", 1)
        yb = v[:, 1] * phys.Ly
        eta = phys.eta(torch.tensor(yb, dtype=torch.float64).reshape(-1, 1)).numpy().ravel()
        xb = np.clip(eta + (2.0 * v[:, 0] - 1.0) * band_width * phys.delta, 0.0, phys.Lx)
        xy = np.concatenate([xy, np.stack([xb, yb], 1)], 0)
    pts = np.concatenate([np.full((n, 1), phys.t_min), xy], 1)
    return torch.tensor(pts, dtype=dtype, device=device)


def level_band(phys, psi_fn, n, band_width: float, seed, stream, epoch, dtype, device, pool: int = 4,
               batch: int = 8192):
    """(x, y) of up to n points, uniform in the band |psi_fn| <= band_width Delta around the zero level set of psi_fn.
    They come from LHS pools of pool * n candidates. psi_fn maps [m, 2] points (x, y) to [m, 1]."""
    found, have = [], 0
    m = max(1, int(pool) * int(n))
    for k in range(NET_BAND_PASSES):
        if have >= n:
            break
        rng = np.random.default_rng([int(seed), STREAMS[stream], int(epoch), k])
        P = torch.tensor(qmc.LatinHypercube(d=2, seed=rng).random(m) * np.array([phys.Lx, phys.Ly]), dtype=dtype,
                         device=device)
        with torch.no_grad():
            s = torch.cat([psi_fn(P[i:i + batch]).reshape(-1) for i in range(0, m, batch)])
        idx = torch.nonzero(s.abs() <= band_width * phys.delta).reshape(-1)[:n - have]
        if idx.numel():
            found.append(P[idx])
            have += int(idx.numel())
    return torch.cat(found) if found else torch.empty(0, 2, dtype=dtype, device=device)


def boundary(phys, n, seed, dtype, device):
    """n points [n, 3] on each wall, 'wall0' (x = 0) and 'wall1' (x = Lx), and on each periodic edge, 'per0' (y = 0)
    and 'per1' (y = Ly), as a dict."""
    u = _lhs(n, 2, seed, "bc", 0)
    t = phys.t_min + u[:, 0:1] * (phys.t_max - phys.t_min)
    s = u[:, 1:2]
    y = s * phys.Ly
    x = s * phys.Lx
    z = np.zeros_like(t)
    f = lambda a: torch.tensor(a, dtype=dtype, device=device)
    return {
        "wall0": f(np.concatenate([t, z, y], 1)),
        "wall1": f(np.concatenate([t, z + phys.Lx, y], 1)),
        "per0": f(np.concatenate([t, x, z], 1)),
        "per1": f(np.concatenate([t, x, z + phys.Ly], 1)),
    }


def rad_select(candidates, residual_sq, n, k: float, c: float, seed, epoch):
    """Draw n candidates without replacement, with weights eps^k / mean(eps^k) + c where eps = sqrt(residual_sq)
    (residual-based adaptive distribution, Wu et al. 2023)."""
    eps = residual_sq.detach().double().clamp_min(0.0).sqrt().flatten()
    w = eps ** k
    w = w / w.mean().clamp_min(1e-300) + c
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 1_000_003 + int(epoch))
    idx = torch.multinomial(w.cpu(), n, replacement=False, generator=gen).to(candidates.device)
    return candidates[idx]
