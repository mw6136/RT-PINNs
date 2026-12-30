"""Tests for the inverse problem with the hard map (model.ansatz = 'hard_ic'), which satisfies the initial state of the
trainable interface theta for any weights. Checks on trained networks are skipped if results/growth lacks them.
"""
import csv
import json
import math
import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from rtpinn import losses as Lz
from rtpinn import sampling as S
from rtpinn.__main__ import build_parser, inverse_setup, main
from rtpinn.config import HARD_INVERSE, RunCfg, override, preset
from rtpinn.evaluate import growth_rate
from rtpinn.inverse import (InterfaceParams, InverseCfg, InverseTrainer, Observations, Truth, inverse_cfg_set,
                            linear_start, load_inverse, score, theta_lr_factor, true_coefficients,
                            truth_growth, truth_physics)
from rtpinn.model import RTNet
from rtpinn.physics import Physics
from rtpinn.train import Trainer, check_options

F64 = torch.float64
ROOT = Path(__file__).resolve().parents[1]
GROWTH = Path(os.environ.get("RTPINN_DATA") or ROOT) / "results" / "growth"  # trained networks
MM = [[2, 0.08, 0.7], [3, 0.06, -2.1], [5, 0.05, 1.3], [7, 0.04, -0.4]]
A005 = [[4, 0.05, -math.pi / 2]]
SMALL = {"model.width": 32, "model.depth": 3}  # a small network keeps the trainer tests fast
MODES8 = list(range(1, 9))


def _tmp():
    return Path(tempfile.mkdtemp(prefix="rtpinn_test_"))


def _raises(fn, exc, words=None):
    try:
        fn()
    except exc as e:
        if words is not None:
            assert words in str(e), (words, str(e))
        return
    raise AssertionError(f"{exc.__name__} not raised")


def _rows(path):
    """log.csv rows without the timing columns."""
    with open(path, newline="") as fh:
        return [{k: v for k, v in r.items() if k not in ("wall_s", "dt_s")} for r in csv.DictReader(fh)]


def _nominal_phys():
    """Physics of the hard inverse problem: a flat interface, Delta_init = 2 Delta, and nopenetration walls."""
    ph = Physics()
    return replace(ph, modes=[[4, 0.0, 0.0]], delta=2.0 * ph.delta, wall_bc="nopenetration")


def _inv_base(scale="smoke", t_max=6.0, **extra):
    """Configuration of `python -m rtpinn inverse --ansatz hard` at `scale`."""
    cfg = override(preset("enhanced", scale), **{"physics.t_max": t_max, "model.fourier_scales": [2.0, 2.0, 5.0],
                                                 "model.periodic_modes": 8, "train.horizon": [], "train.lbfgs_iters": 0})
    return override(cfg, **{**HARD_INVERSE, **extra})


def _twin(root, modes=A005, t_max=12.0, out_init=1.0, **extra):
    """Run folder of a twin (the forward network that serves as the truth): small, untrained, and with the hard map."""
    cfg = override(preset("enhanced", "smoke"), **{**HARD_INVERSE, "physics.modes": [list(m) for m in modes],
                                                   "physics.t_max": t_max, "model.out_init": out_init,
                                                   "model.width": 32, "model.depth": 2, **extra})
    d = Path(root) / "twin"
    t = Trainer(cfg, run_dir=d, verbose=False)
    t.cfg.save(d / "config.json")
    torch.save(t.model.state_dict(), d / "model_final.pt")
    return d


def _hard_icfg(twin, **kw):
    """Inverse settings of --ansatz hard for a small problem, with theta frozen for a quarter of the epochs."""
    base = dict(truth="twin", truth_path=str(twin), obs_times=[3.0, 6.0], n_data=64, ic_resample_every=3, lr_ic=5e-3,
                freeze_frac=0.25, lr_ic_schedule="cosine", ic_warm_frac=0.05, delta_range=[0.125, 4.0])
    base.update(kw)
    return InverseCfg(**base)


def _band_points(iface, n, seed, half_width):
    """n points at t = 0, half of them uniform and half within half_width of eta0(y; theta)."""
    ph = iface.phys
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(n, 3, generator=g, dtype=F64)
    y = u[:, 2:3] * ph.Ly
    x = u[:, 1:2] * ph.Lx
    with torch.no_grad():
        xb = (iface.eta(y) + (2.0 * u[:, 0:1] - 1.0) * half_width).clamp(0.0, ph.Lx)
    x = torch.where(torch.arange(n).reshape(-1, 1) < n // 2, x, xb)
    return torch.cat([torch.zeros_like(x), x, y], 1)


# ---- reference implementations ----
def _reference_mean_log_pressure(ph, x, delta=None, eta_fn=None, nx=4097, nq=256):
    """Reference for Physics.mean_log_pressure, in one function and without a cache."""
    delta = ph.delta if delta is None else delta
    dt, dev = x.dtype, x.device
    h = ph.Lx / (nx - 1)
    xg = torch.linspace(0.0, ph.Lx, nx, dtype=dt, device=dev)
    yq = torch.arange(nq, dtype=dt, device=dev) * (ph.Ly / nq)
    etaq = (eta_fn(yq.reshape(-1, 1)) if eta_fn is not None else ph.eta(yq)).reshape(1, -1)
    Yg = 0.5 * (1.0 + torch.tanh((xg.reshape(-1, 1) - etaq) / delta))
    f = ph.gx * (1.0 / (Yg * ph.R_h + (1.0 - Yg) * ph.R_l)).mean(1) / ph.T0
    cum = torch.cat([f.new_zeros(1), torch.cumsum(0.5 * (f[1:] + f[:-1]) * h, 0)])
    lng = math.log(ph.p_ref) + cum - cum[(nx - 1) // 2]
    s = (x / h).clamp(0.0, nx - 1.0)
    i = torch.floor(s).long().clamp(max=nx - 2)
    w = s - i.to(dt)
    w2, w3 = w * w, w * w * w
    return ((2 * w3 - 3 * w2 + 1) * lng[i] + (w3 - 2 * w2 + w) * h * f[i]
            + (-2 * w3 + 3 * w2) * lng[i + 1] + (w3 - w2) * h * f[i + 1])


REPORT_KEYS = {"E_a", "a_rec", "a_true", "E_eta", "false_mode_energy", "E_eta_shift", "shift", "E_eta_shift_refl",
                   "mode", "phase_err", "amp_err", "phase_err_shift", "delta_rel_err", "modes", "c_true", "s_true",
                   "c_rec", "s_rec", "delta_true", "delta_init", "delta_rec", "history", "inverse", "wall_s", "epochs",
                   "n_obs", "band_fraction", "ansatz", "theta_init", "p0_table", "nominal_mode",
                   "ic_exact_max", "linear_start", "truth_growth", "truth_fit"}


# ---- the hard map and the p0 table ----
def test_mean_log_pressure_matches_the_reference():
    g = torch.Generator().manual_seed(1)
    for modes in (MM, [[4, 0.5, -math.pi / 2]], A005, [[4, 0.0, 0.0]]):
        for fac in (1.0, 2.0):
            ph = replace(Physics(), modes=[list(m) for m in modes])
            ph.delta = fac * ph.delta
            for dt in (F64, torch.float32):
                x = torch.cat([torch.linspace(-0.1, ph.Lx + 0.1, 801, dtype=F64),
                               torch.rand(400, generator=g, dtype=F64) * ph.Lx]).reshape(-1, 1).to(dt)
                ref = _reference_mean_log_pressure(ph, x)
                for _ in range(2):  # a fresh table, then the cached one
                    assert torch.equal(ph.mean_log_pressure(x), ref), (modes, fac, dt)
                assert torch.equal(ph.hermite_log_pressure(x, *ph.mean_log_pressure_table(dtype=dt)), ref)
                assert torch.equal(ph.mean_log_pressure(x, eta_fn=ph.eta), ref)  # the same interface as a function
                assert torch.equal(ph.mean_log_pressure(x, nx=1025, nq=64), _reference_mean_log_pressure(ph, x, nx=1025, nq=64))
    # the trainable interface: eta0(y; theta) and Delta(theta), with the autograd graph
    ph = _nominal_phys()
    iface = InterfaceParams(InverseCfg(), ph, F64)
    iface.set_coefficients(*true_coefficients(replace(ph, modes=MM), MODES8), 1.3 * iface.delta_ref)
    x = torch.linspace(0.0, ph.Lx, 500, dtype=F64).reshape(-1, 1)
    a = ph.mean_log_pressure(x, delta=iface.delta(), eta_fn=iface.eta)
    assert torch.equal(a, _reference_mean_log_pressure(ph, x, delta=iface.delta(), eta_fn=iface.eta)) and a.requires_grad
    iface.begin_step()
    assert torch.equal(iface.log_p0(x), a)


def test_the_map_holds_the_initial_state_of_any_theta():
    g = torch.Generator().manual_seed(2)
    phys = _nominal_phys()
    worst = {"rho_p": 0.0, "Y": 0.0}
    for feats in ("ic", "none", "psi"):
        for q in (1.0, 2.0):
            cfg = _inv_base(**{"model.iface_features": feats, "model.scalar_phi_power": q, "model.out_init": 1.0})
            m = RTNet(cfg.model, phys, dtype=F64, seed=4)
            iface = InterfaceParams(InverseCfg(), phys, F64)
            m.set_ic(iface)
            for _ in range(3):
                c, s = (0.2 * torch.rand(8, generator=g, dtype=F64) - 0.1 for _ in range(2))
                zeta = 1.4 * float(torch.rand(1, generator=g, dtype=F64)) - 0.7
                iface.set_coefficients(c.numpy(), s.numpy(), iface.delta_ref * math.exp(zeta))
                with torch.no_grad():
                    for p in m.parameters():  # a random network
                        p.add_(0.05 * torch.randn(p.shape, generator=g, dtype=F64))
                iface.begin_step()
                X0 = _band_points(iface, 600, int(1000 * zeta) % 997, 3.0 * float(iface.delta()))
                x, y = X0[:, 1:2], X0[:, 2:3]
                with torch.no_grad():
                    rho, u, v, p, Y = m.primitives(X0)
                    ex = phys.initial_state(x, y, eta=iface.eta(y), delta=iface.delta(), eta_fn=iface.eta)
                assert torch.equal(u, torch.zeros_like(u)) and torch.equal(v, torch.zeros_like(v))
                worst["rho_p"] = max(worst["rho_p"], float(((rho - ex[0]) / ex[0]).abs().max()),
                                     float(((p - ex[3]) / ex[3]).abs().max()))
                worst["Y"] = max(worst["Y"], float((Y - ex[4]).abs().max()))
    assert worst["rho_p"] <= 1e-13 and worst["Y"] <= 1e-14, worst


def test_theta_map_at_the_truth_is_the_twin():
    """With theta at the truth, the map gives the primitives and residuals of a trained twin."""
    for name in ("lin05_hardp0", "mm_hardp0"):
        rd = GROWTH / name
        if not ((rd / "config.json").exists() and (rd / "model_final.pt").exists()):
            print(f"  {rd} absent, skipped")
            continue
        cfg = RunCfg.load(rd / "config.json")
        ph = cfg.physics
        state = torch.load(rd / "model_final.pt", map_location="cpu", weights_only=True)
        fwd, inv = (RTNet(cfg.model, ph, dtype=F64, seed=cfg.train.seed) for _ in range(2))
        fwd.load_state_dict(state)
        inv.load_state_dict(state)
        iface = InterfaceParams(InverseCfg(), ph, F64)
        iface.set_coefficients(*true_coefficients(ph, MODES8))
        inv.set_ic(iface)
        iface.begin_step()
        g = torch.Generator().manual_seed(3)
        Xd = torch.cat([torch.cat([torch.full((256, 1), t, dtype=F64), torch.rand(256, 2, generator=g, dtype=F64)
                                   * torch.tensor([ph.Lx, ph.Ly], dtype=F64)], 1) for t in (3.0, 6.0)])
        X = torch.cat([S.interior(ph, 1024, 0, 3, F64, "cpu", band_frac=0.5, band_width=4.0, t_power=1.5),
                       S.initial(ph, 512, 0, F64, "cpu", band_frac=0.5), Xd])
        with torch.no_grad():
            d_prim = max(float((a - b).abs().max()) for a, b in zip(fwd.primitives(X), inv.primitives(X)))
        _, ra = Lz.pde_residuals(fwd, ph, X[::4], True)
        _, rb = Lz.pde_residuals(inv, ph, X[::4], True)
        d_res = max(float((ra[k] - rb[k]).abs().max()) for k in ra)
        print(f"  {name}: primitives {d_prim:.2e}, residuals {d_res:.2e}")
        assert d_prim <= 1e-12 and d_res <= 1e-11, (name, d_prim, d_res)


def test_theta_gradient_matches_finite_differences():
    """Gradient of L_pde + L_t0 + 10 L_data with respect to theta against central differences."""
    phys = _nominal_phys()
    cfg = _inv_base(**{"model.out_init": 1.0, "model.width": 64, "model.depth": 3})
    m = RTNet(cfg.model, phys, dtype=F64, seed=5)
    for p in m.parameters():
        p.requires_grad_(False)
    iface = InterfaceParams(InverseCfg(), phys, F64)
    m.set_ic(iface)
    g = torch.Generator().manual_seed(4)
    c_t, s_t = true_coefficients(replace(phys, modes=MM), MODES8)
    iface.set_coefficients(c_t + 0.02 * torch.randn(8, generator=g, dtype=F64).numpy(),
                           s_t + 0.02 * torch.randn(8, generator=g, dtype=F64).numpy(), 1.2 * iface.delta_ref)
    Xp = S.interior(phys, 256, 0, 9, F64, "cpu", band_frac=0.5, band_width=4.0, t_power=1.5)
    X0 = S.initial(phys, 128, 0, F64, "cpu", band_frac=0.5, band_width=3.0)
    Xd = torch.cat([torch.full((256, 1), 3.0, dtype=F64),
                    torch.rand(256, 2, generator=g, dtype=F64) * torch.tensor([phys.Lx, phys.Ly], dtype=F64)], 1)
    vd = torch.rand(256, 1, generator=g, dtype=F64)

    def loss():
        iface.begin_step()
        with torch.no_grad():
            m.primitives(Xp[:32])  # a caller without grad builds the table first
        return (Lz.pde_loss(m, phys, Xp, True)[0] + Lz.pde_loss(m, phys, X0, True)[0]
                + 10.0 * ((m.primitives(Xd)[4] - vd) ** 2).mean())

    params = list(iface.theta())
    b0 = iface.builds
    ga = torch.cat([v.reshape(-1) for v in torch.autograd.grad(loss(), params)])
    assert iface.builds == b0 + 1
    fd, eps = [], 1e-5
    for p in params:
        flat = p.data.view(-1)
        for i in range(flat.numel()):
            v0 = float(flat[i])
            flat[i] = v0 + eps
            Lp = float(loss())
            flat[i] = v0 - eps
            Lm = float(loss())
            flat[i] = v0
            fd.append((Lp - Lm) / (2.0 * eps))
    fd = torch.tensor(fd, dtype=F64)
    big = ga.abs() > 1e-3 * ga.abs().max()
    rel = float(((ga - fd).abs()[big] / ga.abs()[big]).max())
    print(f"  max |g| {float(ga.abs().max()):.3e}, max rel err {rel:.2e} over {int(big.sum())} components")
    assert int(big.sum()) >= 12 and rel <= 1e-6, rel


def test_p0_table_gradient():
    ph = _nominal_phys()
    iface = InterfaceParams(InverseCfg(), ph, F64)
    with torch.no_grad():
        iface.c.zero_()
        iface.s.zero_()
        iface.zeta.zero_()
    iface.begin_step()
    x = torch.linspace(0.0, ph.Lx, 1001, dtype=F64).reshape(-1, 1)
    gflat = torch.autograd.grad(iface.log_p0(x).sum(), [iface.c, iface.s])
    assert float(torch.cat(gflat).abs().max()) <= 1e-14  # around a flat interface, p0 responds at second order only
    # a general interface: the gradient of sum ln p0 + sum d ln p0/dx against central differences
    g = torch.Generator().manual_seed(5)
    c_t, s_t = true_coefficients(replace(ph, modes=MM), MODES8)
    iface.set_coefficients(c_t + 0.02 * torch.randn(8, generator=g, dtype=F64).numpy(),
                           s_t + 0.02 * torch.randn(8, generator=g, dtype=F64).numpy(), 1.2 * iface.delta_ref)
    xs = torch.rand(600, 1, generator=g, dtype=F64) * ph.Lx

    def F():
        iface.begin_step()
        xg = xs.clone().requires_grad_(True)
        L = iface.log_p0(xg)
        dx = torch.autograd.grad(L.sum(), xg, create_graph=True)[0]
        return L.sum() + dx.sum()

    params = list(iface.theta())
    ga = torch.cat([v.reshape(-1) for v in torch.autograd.grad(F(), params)])
    fd, eps = [], 1e-4  # a smaller step loses accuracy to round-off
    for p in params:
        flat = p.data.view(-1)
        for i in range(flat.numel()):
            v0 = float(flat[i])
            flat[i] = v0 + eps
            Fp = float(F())
            flat[i] = v0 - eps
            Fm = float(F())
            flat[i] = v0
            fd.append((Fp - Fm) / (2.0 * eps))
    fd = torch.tensor(fd, dtype=F64)
    big = ga.abs() > 1e-3 * ga.abs().max()
    rel = float(((ga - fd).abs()[big] / ga.abs()[big]).max())
    print(f"  max rel err {rel:.2e} over {int(big.sum())} components")
    assert rel <= 1e-5, rel


# ---- the soft inverse problem ----
def test_soft_inverse_problem():
    root = _tmp()
    try:
        twin = root / "twin"
        t = Trainer(override(preset("enhanced", "smoke"), **{"physics.t_max": 20.0}), run_dir=twin, verbose=False)
        t.cfg.save(twin / "config.json")
        torch.save(t.model.state_dict(), twin / "model_final.pt")
        inv = override(preset("enhanced", "smoke"), **{"physics.t_max": 10.0, "model.fourier_scales": [2.0, 2.0, 5.0],
                                                       "model.periodic_modes": 8, "train.horizon": [],
                                                       "train.lbfgs_iters": 0, "train.epochs": 10, "train.log_every": 2,
                                                       "train.resample_every": 4, **SMALL})
        runs = {"field": (inv, InverseCfg(truth="twin", truth_path=str(twin), obs_times=[5.0, 10.0], n_data=64,
                                          ic_resample_every=4, freeze_frac=0.25)),
                "profile_fd": (override(inv, **{"train.epochs": 6}),
                               InverseCfg(truth="twin", truth_path=str(twin), data_type="profile", obs_times=[5.0, 10.0],
                                          n_profile=32, ny_quad=8, ic_resample_every=3, freeze_frac=0.25,
                                          learn_delta=False))}
        for name, (cfg, icfg) in runs.items():
            d = root / name
            rep = json.loads(json.dumps(InverseTrainer(cfg, icfg, run_dir=d, verbose=False).fit()))
            assert len(_rows(d / "log.csv")) >= 3 and (d / "inverse_final.pt").exists(), name
            assert set(rep) == REPORT_KEYS, (name, set(rep) ^ REPORT_KEYS)
            assert rep["ansatz"] == "soft" and rep["ic_exact_max"] is None and rep["p0_table"] is None
            assert rep["theta_init"] == "random" and rep["nominal_mode"] == 4 and rep["linear_start"] is None
            assert rep["truth_growth"]["gate"] == "nonlinear, not gated" and len(rep["truth_fit"]["rows"]) == 3
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---- the trainer ----
def test_table_cache_through_freeze_release_rad_net_band_and_logging():
    root = _tmp()
    try:
        twin = _twin(root)
        cfg = _inv_base(**SMALL, **{"train.epochs": 7, "train.log_every": 1, "train.resample_every": 2,
                                    "train.pde_band": "net", "train.pde_band_warm": 2})
        tr = InverseTrainer(cfg, _hard_icfg(twin, freeze_frac=0.3), run_dir=root / "inv", verbose=False)
        assert tr.freeze_epochs == 2
        builds, graph = {}, {}

        def spy(name, phase):
            f = getattr(tr, name)

            def g(*a, **k):
                b0 = tr.iface.builds
                out = f(*a, **k)
                d = builds.setdefault(tr.epoch, {})
                d[phase] = d.get(phase, 0) + tr.iface.builds - b0
                if phase == "loss":
                    graph[tr.epoch] = tr.iface._tab[0].requires_grad
                return out
            setattr(tr, name, g)
        for name, phase in (("_points_for_epoch", "points"), ("total_loss", "loss"), ("ic_exact", "log")):
            spy(name, phase)
        rep = tr.fit()
        for e in range(7):
            b = builds[e]
            assert b.get("points", 0) + b.get("loss", 0) == 1, (e, b)  # one table per step serves every caller
            assert b.get("log", 0) <= (1 if e >= 2 else 0), (e, b)  # logging builds one only after a step of theta
            assert graph[e] is (e >= 2), (e, graph)  # while theta is frozen, the table has no graph
        assert any(b.get("points", 0) == 1 for e, b in builds.items() if e >= 2)  # built by the draw of the points
        H = rep["history"]
        assert len(H) == 7 and max(h["ic_exact"] for h in H) <= 1e-13, [h["ic_exact"] for h in H]
        assert H[0]["c"] == H[1]["c"] and H[1]["c"] != H[2]["c"]
        assert rep["ic_exact_max"] <= 1e-13 and float(_rows(root / "inv" / "log.csv")[-1]["band_net"]) > 0
        # a second backward pass through the same table fails, so every step starts with begin_step
        X = tr._points_for_epoch(tr.epoch - 1)
        tr.iface.begin_step()
        tr.total_loss(X, tr.epoch - 1)[0].backward()
        _raises(lambda: tr.total_loss(X, tr.epoch - 1)[0].backward(), RuntimeError, "second time")
        tr.iface.begin_step()
        tr.total_loss(X, tr.epoch - 1)[0].backward()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_hard_smoke_training_end_to_end():
    root = _tmp()
    try:
        twin = _twin(root)
        cfg = _inv_base(**SMALL, **{"train.epochs": 10, "train.log_every": 1, "train.resample_every": 3})
        tr = InverseTrainer(cfg, _hard_icfg(twin, freeze_frac=0.3), run_dir=root / "inv", verbose=False)
        assert tr.hard and tr.model.ic is tr.iface and tr.freeze_epochs == 3
        assert float(tr.iface.zeta) == 0.0  # delta_range = [1/8, 4] contains Delta_init
        assert not any(p is q for p in tr.iface.parameters() for q in tr.model.parameters())
        assert set(tr.model.state_dict()) == set(RTNet(cfg.model, tr.phys, dtype=F64).state_dict())
        assert tr.growth_gate["gate"] in ("passed", "failed") and len(tr.growth_gate["times"]) == 5
        theta0 = [p.detach().clone() for p in tr.iface.theta()]
        rep = tr.fit()
        rows = _rows(root / "inv" / "log.csv")
        assert len(rows) == 10 and all(float(r["ic"]) == 0.0 and "t0_mass" in r for r in rows)
        H = rep["history"]
        assert all(h["ic"] == 0.0 and h["t0"] > 0 for h in H)
        for h in H[:3]:  # theta is frozen in epochs 0 to 2
            assert h["c"] == (tr.iface.scale * theta0[0]).tolist() and h["delta"] == H[0]["delta"]
        assert H[3]["c"] != H[2]["c"] and H[3]["delta"] != H[2]["delta"]  # and released at epoch 3
        assert REPORT_KEYS <= set(rep)
        assert rep["ansatz"] == "hard_ic" and rep["p0_table"] == [4097, 256]
        assert rep["ic_exact_max"] <= 1e-12 and rep["epochs"] == 10 and rep["theta_init"] == "random"
        assert [r["t"] for r in rep["truth_fit"]["rows"]] == [1.5, 4.5, 6.0]
        assert json.loads((root / "inv" / "inverse_report.json").read_text())["ic_exact_max"] == rep["ic_exact_max"]
        # load_inverse rebuilds the final network and theta bit for bit
        cfg2, icfg2, m2, if2 = load_inverse(root / "inv")
        assert icfg2 == tr.icfg and m2.ic is if2 and not any(p.requires_grad for p in if2.parameters())
        X = torch.cat([_band_points(tr.iface, 200, 1, 0.5)[:, :3] + torch.tensor([t, 0.0, 0.0], dtype=F64)
                       for t in (0.0, 1.5, 6.0)])
        with torch.no_grad():
            for a, b in zip(m2.primitives(X), tr.model.primitives(X)):
                assert torch.equal(a, b)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_hard_inverse_resume_is_exact():
    """A training stopped at epoch 5 and resumed equals the uninterrupted one in theta, weights, draws, and logs."""
    root = _tmp()
    try:
        twin = _twin(root)
        cfg = _inv_base(**SMALL, **{"train.epochs": 8, "train.log_every": 1, "train.resample_every": 2,
                                    "train.ckpt_every": 1000})
        icfg = _hard_icfg(twin)
        a = InverseTrainer(cfg, icfg, run_dir=root / "a", verbose=False)
        ra = a.fit()
        b = InverseTrainer(cfg, icfg, run_dir=root / "b", verbose=False)
        assert b.fit(stop_epoch=5) is None and (root / "b" / "ckpt.pt").exists()
        assert not (root / "b" / "inverse_report.json").exists()
        b2 = InverseTrainer(cfg, icfg, run_dir=root / "b", verbose=False)
        rb = b2.fit(resume=True)
        assert b2.epoch == 8
        for p, q in zip(list(a.model.parameters()) + list(a.iface.theta()), list(b2.model.parameters()) + list(b2.iface.theta())):
            assert torch.equal(p, q)
        assert ra["history"] == rb["history"] and _rows(root / "a" / "log.csv") == _rows(root / "b" / "log.csv")
        assert torch.equal(a.X_ic, b2.X_ic) and torch.equal(a.X_pde, b2.X_pde)
        # a checkpoint of another inverse configuration is refused
        _raises(lambda: InverseTrainer(cfg, replace(icfg, lr_ic=1e-2), run_dir=root / "b", verbose=False).fit(resume=True),
                RuntimeError, "lr_ic")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_theta_learning_rate_schedule():
    ic = InverseCfg(lr_ic_schedule="cosine", ic_warm_frac=0.05)
    f = [theta_lr_factor(ic, e, 100, 10) for e in range(100)]
    assert f[:10] == [0.0] * 10 and f[10:15] == [0.2, 0.4, 0.6, 0.8, 1.0] and f[15] == 1.0 and f[99] == 0.0
    assert all(a >= b for a, b in zip(f[15:], f[16:])) and abs(f[57] - 0.5) < 1e-12
    assert [theta_lr_factor(InverseCfg(), e, 100, 10) for e in (5, 10, 99)] == [0.0, 1.0, 1.0]
    assert [theta_lr_factor(replace(ic, lr_ic_schedule="constant"), e, 100, 10) for e in (10, 14, 50)] == [0.2, 1.0, 1.0]


def test_delta_range_clamps_every_theta_start():
    """delta_range applies before the first step of theta too. The twin has Delta = Delta_init / 2."""
    root = _tmp()
    try:
        twin = _twin(root)
        cfg = _inv_base(**SMALL, **{"train.epochs": 4, "train.log_every": 1})
        for ti, want in (("random", 0.6), ("truth", 0.5)):
            tr = InverseTrainer(cfg, _hard_icfg(twin, freeze_frac=0.5, theta_init=ti, delta_range=[0.4, 0.6]),
                                run_dir=root / ti, verbose=False)
            assert abs(float(tr.iface.delta()) / tr.iface.delta_ref - want) <= 1e-12, (ti, float(tr.iface.delta()))
            assert tr.fit(stop_epoch=2) is None and tr.freeze_epochs == 2  # theta is frozen in epochs 0 and 1
            assert len(tr.hist) == 2 and all(abs(h["delta"] / tr.iface.delta_ref - want) <= 1e-12 for h in tr.hist), \
                (ti, [h["delta"] for h in tr.hist])
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_guards():
    root = _tmp()
    try:
        twin = _twin(root)
        inv = _inv_base(**SMALL)
        icfg = _hard_icfg(twin)
        mk = lambda c, i: InverseTrainer(c, i, run_dir=root / "x", verbose=False)
        for bad in ({"model.hard_p0": False}, {"physics.t_min": 2.0}, {"train.weighting": "gradnorm"},
                    {"physics.ic_pressure": "consistent"}):
            _raises(lambda: mk(override(inv, **bad), icfg), ValueError, "hard inverse")
        for bad in ({"theta_init": "flat"}, {"lr_ic_schedule": "step"}, {"delta_range": [2.0, 1.0]},
                    {"ic_warm_frac": 1.5}, {"nominal_mode": 0}, {"theta_init": "linear", "data_type": "profile"}):
            _raises(lambda: mk(inv, replace(icfg, **bad)), ValueError, "invalid inverse configuration")
        # with the soft map, the 'net' band and an unknown ansatz are refused
        soft = override(preset("enhanced", "smoke"), **{"physics.t_max": 6.0, "physics.wall_bc": "nopenetration"})
        sicfg = InverseCfg(truth="twin", truth_path=str(twin), obs_times=[3.0], n_data=16)
        _raises(lambda: mk(override(soft, **{"train.pde_band": "net"}), sicfg), ValueError, "pde_band")
        _raises(lambda: mk(override(soft, **{"model.ansatz": "hard"}), sicfg), ValueError, "ansatz")
        # three warnings: Delta learned from contours, no t = 0 slice, and 'psi' features
        from rtpinn.inverse import check_hard
        w = check_hard(override(inv, **{"train.pde_t0_weight": 0.0, "model.iface_features": "psi"}),
                       replace(icfg, data_type="contour"))
        assert len(w) == 3, w
        assert check_hard(inv, icfg) == [] and check_options(_inv_base(scale="local")) == []
        # --inv-set refuses unknown fields
        _raises(lambda: inverse_cfg_set(icfg, {"lr_theta": 1.0}), KeyError, "lr_theta")
        assert inverse_cfg_set(icfg, {"nominal_mode": 2}).nominal_mode == 2
        # set_ic needs the hard map with hard_p0 (otherwise p(0) depends on the network) and belongs to window 0
        ph = _nominal_phys()
        iface = InterfaceParams(InverseCfg(), ph, F64)
        _raises(lambda: RTNet(preset("enhanced", "smoke").model, ph, dtype=F64).set_ic(iface), ValueError, "hard_ic")
        _raises(lambda: RTNet(override(inv, **{"model.hard_p0": False}).model, ph, dtype=F64).set_ic(iface), ValueError,
                "hard_p0")
        c0 = replace(ph, t_max=10.0)
        w0 = RTNet(inv.model, c0, dtype=F64, seed=1)
        w1 = RTNet(inv.model, replace(ph, t_min=10.0, t_max=20.0), dtype=F64, seed=2)
        w2 = RTNet(inv.model, replace(ph, t_min=20.0, t_max=30.0), dtype=F64, seed=3)
        _raises(lambda: w1.set_ic(iface), ValueError, "window 0")  # a chain window without a start
        w1.set_start(w0)
        w2.set_start(w1)
        _raises(lambda: w1.set_ic(iface), ValueError, "window 0")  # a chain window with a start
        g = torch.Generator().manual_seed(10)
        xy = torch.rand(64, 2, generator=g, dtype=F64) * torch.tensor([ph.Lx, ph.Ly], dtype=F64)
        X1, X2 = (torch.cat([torch.full((64, 1), t, dtype=F64), xy], 1) for t in (15.0, 25.0))
        with torch.no_grad():
            Y2 = w2.primitives(X2)[4]  # caches the start states of w2 and w1
        w0.set_ic(iface)
        assert w0.ic is iface and not any(p is q for p in iface.parameters() for q in w0.parameters())
        _raises(lambda: w0.set_start(w1), ValueError, "IC source")  # a network with an IC source takes no start
        # a chain window cannot start from it, and one chained earlier is refused (its cached start ignores theta)
        _raises(lambda: RTNet(inv.model, replace(ph, t_min=10.0, t_max=20.0), dtype=F64, seed=2).set_start(w0),
                ValueError, "IC source")
        _raises(lambda: w1.primitives(X1), RuntimeError, "IC source")
        _raises(lambda: w2.primitives(X2), RuntimeError, "IC source")
        w0.set_ic(None)
        assert w0.ic is None
        with torch.no_grad():
            assert torch.equal(w2.primitives(X2)[4], Y2)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_theta_band():
    root = _tmp()
    try:
        twin = _twin(root)
        cfg = _inv_base(**SMALL, **{"train.n_pde": 512})
        tr = InverseTrainer(cfg, _hard_icfg(twin), run_dir=root / "hard", verbose=False)
        c, s = np.zeros(8), np.zeros(8)
        c[2], s[5] = 0.3, -0.1  # modes 3 and 6
        tr.iface.set_coefficients(c, s, 0.6 * tr.iface.delta_ref)
        tc = tr.cfg.train
        nb = int(round(tc.pde_band_frac * tc.n_pde))
        width = tc.pde_band_width * float(tr.iface.delta())

        def in_band(X):
            with torch.no_grad():
                return (X[:, 1:2] - tr.iface.eta(X[:, 2:3])).abs().le(width * (1.0 + 1e-12)).all()
        X0 = tr._draw_pde(0)
        assert bool(in_band(X0[:nb])) and not bool(in_band(X0[nb:]))
        base = S.interior(tr.phys, tc.n_pde, tc.seed, 0, tr.dtype, "cpu", band_frac=tc.pde_band_frac,
                          band_width=tc.pde_band_width, t_power=tc.pde_t_power)
        assert torch.equal(X0[:, 0], base[:, 0]) and torch.equal(X0[nb:], base[nb:])  # times and uniform share stay
        cand = S.pool(tr.phys, tc.rad_pool * tc.n_pde, tc.seed, 1, tr.dtype, "cpu", band_frac=tc.pde_band_frac,
                      band_width=tc.pde_band_width, t_power=tc.pde_t_power)
        nbp = int(round(tc.pde_band_frac * cand.shape[0]))
        moved = tr._start_band(cand, 0, nbp, tc.pde_band_width, "startpool", 1)
        assert bool(in_band(moved[:nbp])) and torch.equal(moved[nbp:], cand[nbp:])
        assert tr._draw_pde(1).shape == X0.shape  # RAD selects from the moved pool
        # the soft map draws the points of the base Trainer
        soft = override(preset("enhanced", "smoke"), **{"physics.t_max": 6.0, "physics.wall_bc": "nopenetration",
                                                         "train.pde_band_frac": 0.5, **SMALL})
        trs = InverseTrainer(soft, InverseCfg(truth="twin", truth_path=str(twin), obs_times=[3.0, 6.0], n_data=32),
                             run_dir=root / "soft", verbose=False)
        ref = Trainer(trs.cfg, run_dir=root / "base", verbose=False)
        for e in (0, 1, 3):
            assert torch.equal(trs._draw_pde(e), ref._draw_pde(e)), e
        assert torch.equal(trs._start_band(X0, 0, nb, 4.0, "startband", 0), X0)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---- the linear start and the truth ----
def test_linear_start():
    ph = _nominal_phys()  # the fit starts from Delta_init = 2 Delta
    D = Physics().delta
    C = np.array([0.0, 0.02, 0.0, 0.06, 0.0, 0.0, 0.01, 0.0])
    Sv = np.array([0.0, 0.0, -0.03, 0.02, 0.0, 0.015, 0.0, 0.0])
    k = np.arange(1, 9) * (2.0 * math.pi / ph.Ly)
    g = torch.Generator().manual_seed(12)
    t1, n = 3.0, 4096
    y = torch.rand(n, 1, generator=g, dtype=F64) * ph.Ly
    eta1 = 0.5 * ph.Lx + torch.tensor(np.cos(np.outer(y.numpy(), k)) @ C + np.sin(np.outer(y.numpy(), k)) @ Sv).reshape(-1, 1)
    x = torch.where(torch.arange(n).reshape(-1, 1) < int(0.7 * n),
                    eta1 + (2.0 * torch.rand(n, 1, generator=g, dtype=F64) - 1.0) * 6.0 * D,
                    torch.rand(n, 1, generator=g, dtype=F64) * ph.Lx)
    X1 = torch.cat([torch.full_like(x, t1), x, y], 1)
    X2 = torch.cat([torch.full_like(x, 6.0), x, y], 1)  # a later time, which the fit ignores
    obs = SimpleNamespace(X=torch.cat([X2, X1]), values=torch.cat([torch.rand(n, 1, generator=g, dtype=F64),
                                                                    torch.sigmoid(2.0 * (x - eta1) / D)]))
    icfg = InverseCfg(data_type="field", obs_times=[6.0, 3.0])
    ls = linear_start(obs, ph, icfg)
    gam = np.array([growth_rate(replace(ph, delta=D), m) for m in range(1, 9)])
    assert ls["t1"] == 3.0 and abs(ls["D"] / D - 1.0) <= 1e-3, ls["D"]
    assert np.abs(np.array(ls["C"]) - C).max() <= 1e-3 and np.abs(np.array(ls["S"]) - Sv).max() <= 1e-3
    assert np.abs(np.array(ls["c"]) - C / np.cosh(gam * t1)).max() <= 1e-3
    assert np.abs(np.array(ls["s"]) - Sv / np.cosh(gam * t1)).max() <= 1e-3
    assert np.allclose(ls["gamma"], [growth_rate(replace(ph, delta=ls["D"]), m) for m in range(1, 9)], rtol=0, atol=0)
    # contour data: a linear fit of x = eta1(y), with D = physics.delta
    obs_c = SimpleNamespace(X=torch.cat([X1[:, :1], eta1, y], 1), values=torch.full((n, 1), 0.5, dtype=F64))
    lc = linear_start(obs_c, ph, replace(icfg, data_type="contour"))
    assert np.abs(np.array(lc["C"]) - C).max() <= 1e-12 and lc["D"] == ph.delta
    _raises(lambda: linear_start(obs, ph, replace(icfg, data_type="profile")), ValueError, "field or contour")
    # field data of a trained twin at t1 = 3
    rd = GROWTH / "lin05_hardp0"
    if not ((rd / "config.json").exists() and (rd / "model_final.pt").exists()):
        print(f"  {rd} absent, skipped")
        return
    tp = RunCfg.load(rd / "config.json").physics
    phys = replace(tp, modes=[[4, 0.0, 0.0]], delta=2.0 * tp.delta)
    icfg = InverseCfg(truth="twin", truth_path=str(rd), data_type="field", obs_times=[3.0])
    obs = Observations(icfg, phys, Truth(icfg, phys, F64, "cpu"), F64, "cpu")
    ls = linear_start(obs, phys, icfg)
    c_t, s_t = true_coefficients(tp, MODES8)
    sc = score(ls["c"], ls["s"], c_t, s_t, MODES8, tp.Ly)
    print(f"  lin05: E_eta {sc['E_eta']:.2e}, D / Delta {ls['D'] / tp.delta:.4f}")
    assert sc["E_eta"] <= 0.01 and abs(ls["D"] / tp.delta - 1.0) <= 0.02, (sc["E_eta"], ls["D"])


def test_truth_growth_gate_on_the_twins():
    """On the trained twins, the linear case passes, the multi-mode case fails, and the nonlinear case is not gated."""
    for name, t1, want in (("lin05_hardp0", 3.0, "passed"), ("mm_hardp0", 5.0, "failed"),
                           ("nl05_hardp0_unif_t20", 5.0, "nonlinear, not gated")):
        rd = GROWTH / name
        if not ((rd / "config.json").exists() and (rd / "model_final.pt").exists()):
            print(f"  gate: {rd} absent, skipped")
            continue
        tp = RunCfg.load(rd / "config.json").physics
        truth = Truth(InverseCfg(truth="twin", truth_path=str(rd), obs_times=[t1]), tp, F64, "cpu")
        gate = truth_growth(truth, tp, [f * t1 for f in (0.25, 0.5, 0.75, 1.0)])
        print(f"  gate {name}: {gate['gate']}, max dev {gate.get('max_dev')}")
        assert gate["gate"] == want, (name, gate)


def test_a_time_marching_chain_as_the_twin_truth():
    """A chain folder serves as the truth, and observation times after the trained windows are refused."""
    from rtpinn import chain as C
    root = _tmp()
    try:
        base = override(preset("enhanced", "smoke"), **{
            "physics.wall_bc": "nopenetration", "physics.modes": [list(m) for m in A005], "physics.t_max": 6.0,
            "model.ansatz": "hard_ic", "model.hard_p0": True, "model.p_background": "mean", "model.out_init": 0.0,
            "model.ic_tau": 2.0, "model.iface_features": "psi", "model.periodic_modes": 8, "model.width": 32,
            "model.depth": 2, "model.pressure_scale": 0.05, "model.temp_scale": 0.05, "train.pde_band": "net",
            "train.pde_band_warm": 1, "train.epochs": 2, "train.weighting": "fixed", "train.w_stage1": [1.0, 1.0, 0.0],
            "train.ic_Y_loss": "mse", "train.lr_schedule": "cosine", "train.lr_warmup": 1})
        assert C.train_chain(base, [0.0, 3.0, 6.0], root / "chain", device="cpu", verbose=False)["complete"]
        icfg = _hard_icfg(root / "chain", obs_times=[3.0, 6.0])
        truth = Truth(icfg, _nominal_phys(), F64, "cpu")
        ref = C.load_chain(root / "chain")
        assert isinstance(truth.model, C.ChainModel) and len(truth.model.windows) == 2
        g = torch.Generator().manual_seed(3)
        X = torch.cat([torch.stack([torch.full((50,), t, dtype=F64),
                                    torch.rand(50, generator=g, dtype=F64) * truth.phys.Lx,
                                    torch.rand(50, generator=g, dtype=F64) * truth.phys.Ly], 1)
                       for t in (0.0, 1.5, 3.0, 4.5, 6.0)])
        Y = truth.Y_points(X)
        with torch.no_grad():
            assert torch.equal(Y, ref.primitives(X)[4])
            late = X[:, 0] >= 3.0  # window 1 starts at t = 3
            assert torch.equal(Y[late], ref.windows[1].primitives(X[late])[4])
            assert torch.equal(Y[~late], ref.windows[0].primitives(X[~late])[4])
        gate = truth_growth(truth, truth_physics(icfg, _nominal_phys()), [0.75, 1.5, 2.25, 3.0])
        assert gate["gate"] in ("passed", "failed") and len(gate["times"]) >= 2
        cfg = _inv_base(**SMALL, **{"train.epochs": 3, "train.log_every": 1, "train.resample_every": 3})
        rep = InverseTrainer(cfg, icfg, run_dir=root / "inv", verbose=False).fit()
        assert rep["epochs"] == 3 and [r["t"] for r in rep["truth_fit"]["rows"]] == [1.5, 4.5, 6.0]
        # without the last window, the chain ends at t = 3
        for f in ("model_final.pt", "ckpt.pt"):
            (root / "chain" / "w01" / f).unlink(missing_ok=True)
        _raises(lambda: Truth(icfg, _nominal_phys(), F64, "cpu"), ValueError, "beyond the chain's trained windows")
        short = Truth(_hard_icfg(root / "chain", obs_times=[3.0]), _nominal_phys(), F64, "cpu")
        assert len(short.model.windows) == 1
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---- the command line ----
def test_inverse_command_line_names_defaults_skip_and_resume():
    p = build_parser()
    soft_argv = ["inverse", "--truth", "results/growth/nl05_hardp0_unif_t20", "--data", "field"]
    cfg, icfg, name = inverse_setup(p.parse_args(soft_argv))
    assert name == "inv_field_n0_s0_local_twin-nl05_hardp0_unif_t20" and cfg.model.ansatz == "soft"
    assert icfg == InverseCfg(data_type="field", obs_times=[5.0, 10.0, 15.0, 20.0],
                              truth_path="results/growth/nl05_hardp0_unif_t20", ic_resample_every=100)
    hard_argv = ["inverse", "--ansatz", "hard", "--truth", "results/growth/lin05_hardp0", "--data", "field",
                 "--times", "3,6,9,12", "--theta-init", "truth", "--inv-set", "freeze_frac=1"]
    cfg, icfg, name = inverse_setup(p.parse_args(hard_argv))
    assert name == "inv_field_n0_s0_local_twin-lin05_hardp0_t3-6-9-12_hard_ti-truth_fixed", name
    assert (icfg.lr_ic, icfg.freeze_frac, icfg.lr_ic_schedule, icfg.ic_warm_frac, icfg.delta_range) == \
        (5e-3, 1, "cosine", 0.05, [0.125, 4.0])
    assert icfg.learn_delta and icfg.theta_init == "truth" and icfg.ic_resample_every == 100 and cfg.train.epochs == 4000
    for k, v in HARD_INVERSE.items():
        obj = cfg
        for part in k.split("."):
            obj = getattr(obj, part)
        assert obj == v, k
    assert cfg.physics.t_max == 12.0 and cfg.train.lr == 1e-3 and cfg.train.optimizer == "soap"
    _, icfg, name = inverse_setup(p.parse_args(["inverse", "--ansatz", "hard", "--truth", "x/mm_hardp0", "--data",
                                                "contour", "--inv-set", "nominal_mode=2", "theta_init='linear'"]))
    assert name == "inv_contour_n0_s0_local_twin-mm_hardp0_hard_ti-linear_nm2" and not icfg.learn_delta, name
    _raises(lambda: inverse_setup(p.parse_args(soft_argv + ["--inv-set", "lr_theta=1"])), KeyError, "lr_theta")
    # in a temporary folder, an interrupted training resumes, and a finished one is skipped
    root, cwd = _tmp(), os.getcwd()
    try:
        twin = _twin(root)
        os.chdir(root)
        argv = ["inverse", "--ansatz", "hard", "--truth", str(twin), "--times", "3,6", "--scale", "smoke", "--threads",
                "2", "--device", "cpu", "--set", "train.epochs=4", "train.log_every=1", "model.width=32", "model.depth=2",
                "--inv-set", "n_data=32"]
        cfg, icfg, name = inverse_setup(p.parse_args(argv))
        rd = root / "results" / "inverse" / name
        tr = InverseTrainer(cfg, icfg, run_dir=rd, verbose=False)
        assert tr.fit(stop_epoch=2) is None  # interrupted
        main(argv)  # resumes
        rep = json.loads((rd / "inverse_report.json").read_text())
        assert name.endswith("_hard") and rep["ansatz"] == "hard_ic" and rep["epochs"] == 4
        assert [h["epoch"] for h in rep["history"]] == [0, 1, 2, 3] and len(_rows(rd / "log.csv")) == 4
        stamp = (rd / "inverse_report.json").stat().st_mtime_ns
        main(argv)  # finished, so skipped
        assert (rd / "inverse_report.json").stat().st_mtime_ns == stamp
        # --redo first removes the old outputs, also when the new training is killed before its first checkpoint
        epochs = lambda: [int(r["epoch"]) for r in _rows(rd / "log.csv")]
        total_loss = InverseTrainer.total_loss

        class Killed(Exception):
            pass

        def killed(self, X, epoch):
            if epoch == 2:
                raise Killed()
            return total_loss(self, X, epoch)
        InverseTrainer.total_loss = killed
        try:
            _raises(lambda: main(argv + ["--redo"]), Killed)
        finally:
            InverseTrainer.total_loss = total_loss
        assert epochs() == [0, 1] and not any((rd / f).exists() for f in ("ckpt.pt", "inverse_report.json",
                                                                           "inverse_final.pt"))
        # the next call starts afresh, and a stop by --max-wall writes a report and a checkpoint
        main(argv + ["--max-wall", "1e-9"])  # stops after epoch 0
        rep = json.loads((rd / "inverse_report.json").read_text())
        assert rep["epochs"] == 1 and epochs() == [0] and torch.load(rd / "ckpt.pt", weights_only=False)["epoch"] == 1
        # the call after that resumes instead of skipping
        main(argv)
        rep = json.loads((rd / "inverse_report.json").read_text())
        assert rep["epochs"] == 4 and [h["epoch"] for h in rep["history"]] == [0, 1, 2, 3] and epochs() == [0, 1, 2, 3]
        # without a checkpoint to resume, the report of an unfinished training is kept and nothing is trained
        (rd / "ckpt.pt").unlink()
        (rd / "inverse_report.json").write_text(json.dumps({**rep, "epochs": 2}))
        stamp = (rd / "inverse_report.json").stat().st_mtime_ns
        main(argv)
        assert (rd / "inverse_report.json").stat().st_mtime_ns == stamp and (rd / "inverse_final.pt").exists()
        assert not (rd / "ckpt.pt").exists()
    finally:
        os.chdir(cwd)
        shutil.rmtree(root, ignore_errors=True)
