"""Tests for rtpinn.physics."""
import math

import torch

from rtpinn.physics import Physics


def _random_fields(X, seed=0):
    """Smooth random fields (rho, u, v, p, Y) of X built from a small random network."""
    g = torch.Generator().manual_seed(seed)
    W1 = torch.randn(3, 32, generator=g, dtype=X.dtype)
    W2 = torch.randn(32, 5, generator=g, dtype=X.dtype) * 0.3
    h = torch.tanh(X @ W1) @ W2
    rho = torch.exp(h[:, 0:1]) + 0.5
    u, v = 0.05 * h[:, 1:2], 0.05 * h[:, 2:3]
    p = torch.exp(0.1 * h[:, 3:4])
    Y = torch.sigmoid(h[:, 4:5])
    return rho, u, v, p, Y


def _residuals_reference(physics, X, q):
    """Physics.residuals from the derivative of each conservative flux, an independent and slower way."""
    rho, u, v, p, Y = q
    ones = torch.ones_like(rho)

    def d(f, i):
        return torch.autograd.grad(f, X, ones, create_graph=True)[0][:, i:i + 1]

    _, cp, cv = physics.mixture(Y)
    gamma = cp / cv
    E = p / (gamma - 1.0) + 0.5 * rho * (u ** 2 + v ** 2)
    out = {
        "mass": d(rho, 0) + d(rho * u, 1) + d(rho * v, 2),
        "species": d(rho * Y, 0) + d(rho * u * Y, 1) + d(rho * v * Y, 2),
        "mom_x": d(rho * u, 0) + d(rho * u * u + p, 1) + d(rho * v * u, 2) - rho * physics.gx,
        "mom_y": d(rho * v, 0) + d(rho * u * v, 1) + d(rho * v * v + p, 2),
        "energy": d(E, 0) + d((E + p) * u, 1) + d((E + p) * v, 2) - rho * physics.gx * u,
    }
    return out


def test_residuals_match_bruteforce_inviscid():
    torch.manual_seed(0)
    for cp_h, cv_h in [(1.4, 1.0), (1.67, 1.0)]:  # constant and Y-dependent gamma
        phys = Physics(cp_h=cp_h, cv_h=cv_h)
        X = (torch.rand(200, 3, dtype=torch.float64) * torch.tensor([100.0, 8.8, 6.28], dtype=torch.float64)).requires_grad_(True)
        q = _random_fields(X)
        fast = phys.residuals(X, q)
        ref = _residuals_reference(phys, X, q)
        for k in fast:
            err = (fast[k] - ref[k]).abs().max().item()
            scale = ref[k].abs().max().item() + 1e-30
            assert err <= 1e-12 * max(1.0, scale), (cp_h, k, err, scale)


def test_flat_interface_hydrostatic_is_steady():
    """The hydrostatic initial state of a flat interface has zero residuals."""
    for ic, tol in (("consistent", 1e-13), ("mean", 2e-6)):  # 'mean': O(h^2) error of the tabulated pressure
        _steady_residual(Physics(modes=[[4, 0.0, 0.0]], ic_pressure=ic), tol)


def _steady_residual(phys, tol):
    t = torch.rand(400, 1, dtype=torch.float64) * 100.0
    x = torch.rand(400, 1, dtype=torch.float64) * phys.Lx
    y = torch.rand(400, 1, dtype=torch.float64) * phys.Ly
    X = torch.cat([t, x, y], 1).requires_grad_(True)
    rho, u, v, p, Y = phys.initial_state(X[:, 1:2], X[:, 2:3])
    u = u + 0.0 * X[:, 0:1]
    v = v + 0.0 * X[:, 0:1]
    r = phys.residuals(X, (rho, u, v, p, Y))
    for k, f in r.items():
        assert f.abs().max().item() < tol, (phys.ic_pressure, k, f.abs().max().item())


def test_harmonic_pressure_is_not_hydrostatic():
    """The 'harmonic' pressure violates dp/dx = rho g inside the interface, by about 5e-3."""
    phys = Physics(modes=[[4, 0.0, 0.0]], ic_pressure="harmonic")
    x = torch.linspace(0, phys.Lx, 4001, dtype=torch.float64).reshape(-1, 1).requires_grad_(True)
    y = torch.zeros_like(x)
    rho, _, _, p, _ = phys.initial_state(x, y)
    dpdx = torch.autograd.grad(p.sum(), x)[0]
    err = (dpdx - rho * phys.gx).abs().max().item()
    assert 4e-3 < err < 7e-3, err


def test_derived_constants():
    phys = Physics()
    assert abs(phys.rho_h - 3.0) < 1e-12 and abs(phys.rho_l - 1.0) < 1e-12
    assert abs(phys.At - 0.5) < 1e-12
    assert abs(phys.k_dominant - 4.0) < 1e-12


def test_initial_condition_formulas():
    """The default interface is Lx/2 + 0.5 sin(4 y), with p = p_ref and Y_h = 1/2 on it."""
    phys = Physics(ic_pressure="consistent")
    y = torch.linspace(0, phys.Ly, 50, dtype=torch.float64).reshape(-1, 1)
    eta = phys.eta(y)
    assert torch.allclose(eta, 1.4 * math.pi + 0.5 * torch.sin(4 * y), atol=1e-12)
    rho, u, v, p, Y = phys.initial_state(eta, y)
    assert torch.allclose(p, torch.ones_like(p), atol=1e-12)
    assert torch.allclose(Y, 0.5 * torch.ones_like(Y), atol=1e-12)
    # the density there is p / (R T) with R = (R_h + R_l)/2
    assert torch.allclose(rho, torch.full_like(rho, 1.0 / (0.5 * (1 / 3 + 1))), atol=1e-12)


def test_mean_initial_pressure():
    """With ic_pressure = 'mean', p depends on x only and dp/dx = rho_bar g, also in the numpy version of rtdiag."""
    import numpy as np
    from rtpinn import rtdiag as R
    ph = Physics(ic_pressure="mean")
    pc = Physics(ic_pressure="consistent", modes=[[4, 0.0, 0.0]])
    pf = Physics(ic_pressure="mean", modes=[[4, 0.0, 0.0]])
    x = torch.linspace(0.0, ph.Lx, 3001, dtype=torch.float64).reshape(-1, 1)
    y = torch.full_like(x, 0.3)
    # a flat interface has the same pressure as with 'consistent'
    pm, pc_ = pf.initial_state(x, y)[3], pc.initial_state(x, y)[3]
    assert (torch.log(pm) - torch.log(pc_)).abs().max() < 1e-5
    # a perturbed interface gives no lateral variation and dp/dx = mean_y(rho) g
    ys = torch.arange(256, dtype=torch.float64).reshape(1, -1) * ph.Ly / 256
    X, Yg = torch.broadcast_tensors(x, ys)
    rho, _, _, p, _ = ph.initial_state(X.reshape(-1, 1), Yg.reshape(-1, 1))
    p, rho = p.reshape(X.shape), rho.reshape(X.shape)
    assert (p - p[:, :1]).abs().max() < 1e-14
    xs = x.ravel().numpy()
    dpdx = np.gradient(p[:, 0].numpy(), xs)
    rbar = rho.mean(1).numpy()
    assert np.max(np.abs(dpdx - rbar * ph.gx)) / np.max(np.abs(rbar * ph.gx)) < 2e-3
    # the numpy version, which the pyranda deck uses
    xg, lnp, dlnp = R.mean_hydrostatic_log_pressure(ph.Lx, ph.Ly, R.eta_of(ph.modes, ph.Lx), ph.delta,
                                                    ph.R_h, ph.R_l, ph.gx)
    lnp_t = ph.mean_log_pressure(torch.tensor(xg).reshape(-1, 1)).ravel().numpy()
    assert np.max(np.abs(lnp - lnp_t)) < 1e-12
    xq = np.random.default_rng(0).uniform(0, ph.Lx, 500)
    lnq = ph.mean_log_pressure(torch.tensor(xq).reshape(-1, 1)).ravel().numpy()
    assert np.max(np.abs(R.hermite(xq, xg, lnp, dlnp) - lnq)) < 1e-12
    # the presets start from the interfaces of rtdiag.IC_CASES
    from rtpinn.config import preset
    assert preset("mm_twin", "smoke").physics.modes == [list(m) for m in R.IC_CASES["mm"]]
    assert Physics().modes == [list(m) for m in R.IC_CASES["single"]]
