"""Tests for resuming with missing configuration keys, interface-band and early-time sampling, the t = 0 residual slice,
the 'mean' pressure background, the interface features, and the hard-IC output map.
"""
import math
import os
import shutil
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from rtpinn import losses as Lz
from rtpinn import physics as P
from rtpinn import sampling as S
from rtpinn.__main__ import _cfg, _parse_set
from rtpinn.config import ModelCfg, override, preset
from rtpinn.inverse import InverseCfg, InverseTrainer
from rtpinn.model import RTNet
from rtpinn.physics import Physics
from rtpinn.train import Trainer, check_options

OPTIONAL_KEYS = {"train": ["pde_band_frac", "pde_band_width", "pde_t_power", "pde_t0_weight", "pde_t0_points"],
            "model": ["iface_features", "ansatz", "ic_tau", "out_init", "hard_p0", "temp_scale"]}

# settings of a training with the hard-IC map
HARD = {"physics.wall_bc": "nopenetration", "model.ansatz": "hard_ic", "model.out_init": 0, "model.ic_tau": 2,
        "model.hard_p0": False, "model.temp_scale": 0.02, "model.p_background": "mean",
        "model.pressure_scale": 0.0157, "train.weighting": "fixed", "train.w_stage1": [1, 1, 0],
        "train.ic_Y_loss": "mse"}
F64 = torch.float64


def _tmp():
    return Path(tempfile.mkdtemp(prefix="rtpinn_test_"))


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


class _Frozen(torch.nn.Module):
    """The initial state held fixed in time (u, v = 0 * t keep the autograd graph)."""

    def __init__(self, phys):
        super().__init__()
        self.phys = phys

    def primitives(self, X):
        z = 0.0 * X[:, 0:1]
        return tuple(q + z for q in self.phys.initial_state(X[:, 1:2], X[:, 2:3]))


def _loss_parts(model, phys, X, w=None, chunk=4000):
    """Squared normalized residual of each equation at X, averaged, or summed with the weights w."""
    w = torch.full((X.shape[0],), 1.0 / X.shape[0], dtype=X.dtype) if w is None else w
    out = {}
    for i in range(0, X.shape[0], chunk):
        _, r = Lz.pde_residuals(model, phys, X[i:i + chunk], True)
        for k, v in r.items():
            out[k] = out.get(k, 0.0) + float((v.detach().reshape(-1) ** 2 * w[i:i + chunk]).sum())
    return out


def _short(name, **extra):
    """A short schedule for the resume tests."""
    return override(preset(name, "smoke"), **{"train.epochs": 24, "train.ckpt_every": 12, "train.log_every": 6,
                                              "train.resample_every": 5, "train.gradnorm_every": 4,
                                              "train.switch_epoch": 10, "train.lr_step": 7, **extra})


def _resume_diff(cfg):
    """Largest parameter difference between an uninterrupted training and one stopped at epoch 13 and resumed."""
    d1, d2 = _tmp(), _tmp()
    try:
        full = Trainer(cfg, run_dir=d1, verbose=False).fit()
        Trainer(cfg, run_dir=d2, verbose=False).fit(stop_epoch=13)
        resumed = Trainer(cfg, run_dir=d2, verbose=False).fit(resume=True)
        a = torch.cat([p.detach().flatten() for p in full.model.parameters()])
        b = torch.cat([p.detach().flatten() for p in resumed.model.parameters()])
        return (a - b).abs().max().item()
    finally:
        shutil.rmtree(d1, ignore_errors=True)
        shutil.rmtree(d2, ignore_errors=True)


def _hard_cfg(**kw):
    base = dict(input_norm=True, output_scaling=True, init="xavier", fourier=True, periodic_y=True,
                p_background="mean", pressure_scale=0.0157, ansatz="hard_ic", iface_features="ic")
    base.update(kw)
    return ModelCfg(**base)


def _rand_pts(n, phys, t_hi, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, generator=g, dtype=F64) * torch.tensor([t_hi, phys.Lx, phys.Ly], dtype=F64)


# ---- resuming with missing configuration keys ----
def test_resume_with_missing_configuration_keys():
    d = _tmp()
    env = os.environ.get("RTPINN_STRICT_RESUME")
    os.environ["RTPINN_STRICT_RESUME"] = "1"
    try:
        cfg = override(preset("baseline", "smoke"), **{"train.epochs": 6, "train.ckpt_every": 3})
        Trainer(cfg, run_dir=d, verbose=False).fit(stop_epoch=3)
        ck = d / "ckpt.pt"
        state = torch.load(ck, weights_only=False)
        for grp, keys in OPTIONAL_KEYS.items():
            for k in keys:
                del state["config"][grp][k]
        torch.save(state, ck)
        # a missing key counts as different unless the current value is the default
        cfg_t0 = override(cfg, **{"train.pde_t0_weight": 1.0})
        _raises(lambda: Trainer(cfg_t0, run_dir=d, verbose=False).load(), RuntimeError)
        # with the missing keys at their defaults, the training resumes and finishes
        tr = Trainer(cfg, run_dir=d, verbose=False).fit(resume=True)
        assert tr.epoch == 6
        # a changed key raises
        state = torch.load(ck, weights_only=False)
        state["config"]["train"]["lr"] = 2.0 * cfg.train.lr
        torch.save(state, ck)
        _raises(lambda: Trainer(cfg, run_dir=d, verbose=False).load(), RuntimeError)
    finally:
        if env is None:
            os.environ.pop("RTPINN_STRICT_RESUME", None)
        else:
            os.environ["RTPINN_STRICT_RESUME"] = env
        shutil.rmtree(d, ignore_errors=True)


# ---- interface band and early times ----
def test_pde_sampler_defaults_are_the_uniform_draws():
    phys = Physics()
    for seed, epoch, t_hi in ((0, 0, None), (3, 7, 25.0), (1, 40, 12.0)):
        th = phys.t_max if t_hi is None else t_hi
        for fn, stream in ((S.interior, "pde"), (S.pool, "pool")):
            ref = torch.tensor(S._lhs(500, 3, seed, stream, epoch) * np.array([th, phys.Lx, phys.Ly]), dtype=F64)
            assert torch.equal(fn(phys, 500, seed, epoch, F64, "cpu", t_hi=t_hi), ref)
            assert torch.equal(fn(phys, 500, seed, epoch, F64, "cpu", t_hi=t_hi, band_frac=0.0, band_width=4.0,
                                  t_power=1.0), ref)
    d = _tmp()
    try:
        tr = Trainer(preset("enhanced", "smoke"), run_dir=d, verbose=False)
        n = tr.cfg.train.n_pde
        ref = torch.tensor(S._lhs(n, 3, 0, "pde", 0) * np.array([phys.t_max, phys.Lx, phys.Ly]), dtype=F64)
        assert torch.equal(tr._points_for_epoch(0), ref)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_pde_sampler_band_and_time_power():
    phys = Physics(modes=[[4, 0.05, -math.pi / 2]], t_max=12.0)
    n, frac, w = 4000, 0.5, 4.0
    nb = int(round(frac * n))
    for fn, epoch, t_hi in ((S.interior, 0, None), (S.pool, 5, None), (S.interior, 1, 3.0)):
        th = phys.t_max if t_hi is None else t_hi
        X = fn(phys, n, 0, epoch, F64, "cpu", t_hi=t_hi, band_frac=frac, band_width=w, t_power=2.0)
        dist = ((X[:, 1:2] - phys.eta(X[:, 2:3])).abs() / phys.delta).ravel()
        assert bool((dist[:nb] <= w + 1e-9).all())  # the band share, by construction
        inside = float((dist <= w + 1e-9).double().mean())
        expect = frac + (1.0 - frac) * 2.0 * w * phys.delta / phys.Lx  # plus the uniform points in the band
        assert abs(inside - expect) < 0.02, (inside, expect)
        early = float((X[:, 0] < th / 16.0).double().mean())  # t = t_hi u^2: P(t < t_hi/16) = 1/4
        assert abs(early - 0.25) < 0.02, early
        assert float(X[:, 0].min()) >= 0.0 and float(X[:, 0].max()) <= th
        assert float(X[:, 1].min()) >= 0.0 and float(X[:, 1].max()) <= phys.Lx
        assert float(X[:, 2].min()) >= 0.0 and float(X[:, 2].max()) <= phys.Ly
    # RAD selects from the concentrated pool
    d = _tmp()
    try:
        cfg = override(preset("c5_rad", "smoke"), **{"train.pde_band_frac": frac, "train.pde_t_power": 2.0})
        tr = Trainer(cfg, run_dir=d, verbose=False)
        tc = cfg.train
        sel = tr._draw_pde(1)
        cand = S.pool(tr.phys, tc.rad_pool * tc.n_pde, tc.seed, 1, tr.dtype, "cpu", t_hi=tr.t_hi(1),
                      band_frac=frac, band_width=tc.pde_band_width, t_power=2.0)
        assert sel.shape == (tc.n_pde, 3)
        assert bool((sel[:, None, :] == cand[None, :, :]).all(2).any(1).all())
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_resume_is_exact_with_band_sampling_and_rad():
    cfg = _short("c5_rad", **{"train.pde_band_frac": 0.5, "train.pde_t_power": 2.0})
    assert cfg.train.sampler == "rad"
    diff = _resume_diff(cfg)
    assert diff < 1e-6, diff


# ---- PDE residual on the t = 0 slice ----
def test_t0_slice_is_off_by_default_and_adds_the_slice_loss():
    d = _tmp()
    try:
        cfg = preset("enhanced", "smoke")
        tr = Trainer(cfg, run_dir=d, verbose=False)
        X = tr._points_for_epoch(0)
        Ls, parts = tr.losses(X)
        L_ref, _, _, _ = Lz.pde_loss(tr.model, tr.phys, X, True)
        assert float(Ls[0]) == float(L_ref)
        assert not any(k.startswith("t0_") for k in parts["info"])
        tr.cfg = override(cfg, **{"train.pde_t0_weight": 0.5, "train.pde_t0_points": 64})
        Ls1, parts1 = tr.losses(X)
        X0 = tr.X_ic[-64:]
        assert bool((X0[:, 0] == 0).all())
        L0, p0, _, _ = Lz.pde_loss(tr.model, tr.phys, X0, True)
        assert abs(float(Ls1[0]) - (float(L_ref) + 0.5 * float(L0))) <= 1e-12 * float(Ls1[0])
        for k, v in p0.items():
            assert abs(parts1["info"][f"t0_{k}"] - float(v)) <= 1e-12 * float(L0), k
        assert float(Ls1[1]) == float(Ls[1]) and float(Ls1[2]) == float(Ls[2])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_t0_slice_of_the_zero_hard_map_is_the_frozen_residual():
    """With zero output, the slice loss is the frozen-state loss at these points, 20.6 times the domain average."""
    cfg = override(preset("linear_enhanced", "local"), **HARD, **{
        "physics.modes": [[4, 0.05, -math.pi / 2]], "physics.t_max": 12.0,
        "train.pde_t0_weight": 1.0, "train.pde_t0_points": 1024})
    d = _tmp()
    try:
        tr = Trainer(cfg, run_dir=d, verbose=False)
        phys = tr.phys
        _, parts = tr.losses(S.interior(phys, 32, 0, 0, F64, "cpu"))
        L0 = sum(parts["info"][f"t0_{k}"] for k in Lz.EQUATIONS)
        ref = sum(_loss_parts(_Frozen(phys), phys, tr.X_ic[-1024:]).values())
        assert abs(L0 - ref) <= 1e-10 * ref, (L0, ref)
        assert abs(L0 / 0.0129851123933406 - 1.0) < 1e-8, L0
        Lf = sum(_loss_parts(_Frozen(phys), phys, S.interior(phys, 8192, 7, 0, F64, "cpu")).values())
        assert abs(L0 / Lf - 20.58) < 0.01, L0 / Lf
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_resume_is_exact_with_t0_slice():
    diff = _resume_diff(_short("enhanced", **{"train.pde_t0_weight": 1.0, "train.pde_t0_points": 64}))
    assert diff < 1e-6, diff


# ---- 'mean' pressure background of the soft map ----
def test_mean_background_is_the_ic_pressure():
    phys = Physics(modes=[[4, 0.05, -math.pi / 2]], t_max=12.0)
    mc = ModelCfg(input_norm=True, output_scaling=True, init="xavier", fourier=True, periodic_y=True,
                  p_background="mean", pressure_scale=0.0157, out_init=0.0)
    m = RTNet(mc, phys, dtype=F64)
    X = _rand_pts(2000, phys, 12.0, seed=3).requires_grad_(True)
    rho, u, v, p, Y = m.primitives(X)
    p_ic = phys.initial_state(X[:, 1:2], X[:, 2:3])[3]
    assert float((p - p_ic).abs().max()) < 1e-12
    # the slope in x is that of the IC pressure and of central differences
    px = torch.autograd.grad(p.sum(), X, create_graph=True)[0][:, 1]
    px_ic = torch.autograd.grad(p_ic.sum(), X)[0][:, 1]
    assert float((px - px_ic).abs().max()) < 1e-12
    h = 1e-5
    e = torch.tensor([0.0, h, 0.0], dtype=F64)
    with torch.no_grad():
        fd = (m.primitives(X + e)[3] - m.primitives(X - e)[3]).ravel() / (2 * h)
    assert float((fd - px).abs().max()) < 1e-4 * float(px.abs().max())
    gb = torch.autograd.grad(px.sum(), m.out.bias)[0]  # second-order graph through p_b
    assert bool(torch.isfinite(gb).all()) and float(gb[3].abs()) > 0
    # further calls reuse the cached table
    n = len(P._MEAN_P_CACHE)
    m.primitives(X.detach())
    assert len(P._MEAN_P_CACHE) == n


def test_soft_map_matches_the_explicit_formulas():
    """The soft map matches the explicit formulas bit for bit, and p_background = 'mean' changes p only."""
    for name in ("enhanced", "linear_enhanced"):
        cfg = preset(name, "smoke")
        ph, mc = cfg.physics, cfg.model
        m = RTNet(mc, ph, dtype=F64)
        X = _rand_pts(500, ph, ph.t_max, seed=1)
        with torch.no_grad():
            N = m(X)
            rho, u, v, p, Y = m.primitives(X)
            assert torch.equal(rho, torch.exp(N[:, 0:1])) and torch.equal(Y, torch.sigmoid(N[:, 4:5]))
            assert torch.equal(u, ph.U0 * N[:, 1:2]) and torch.equal(v, ph.U0 * N[:, 2:3])
            assert torch.equal(p, ph.smooth_background_pressure(X[:, 1:2]) * torch.exp(mc.pressure_scale * N[:, 3:4]))
            m2 = RTNet(override(cfg, **{"model.p_background": "mean"}).model, ph, dtype=F64)
            q2 = m2.primitives(X)
            for a, b in zip((rho, u, v, Y), (q2[0], q2[1], q2[2], q2[4])):
                assert torch.equal(a, b)
            p_mean = torch.exp(ph.mean_log_pressure(X[:, 1:2])) * torch.exp(mc.pressure_scale * N[:, 3:4])
            assert torch.equal(q2[3], p_mean)
    _raises(lambda: RTNet(ModelCfg(p_background="Mean"), Physics()), ValueError)


# ---- interface features ----
def test_interface_features():
    phys = Physics()
    assert RTNet(ModelCfg(), phys).n_params() == 116_741
    enh = preset("enhanced", "smoke")
    assert RTNet(enh.model, phys).n_params() == 133_253
    ic = override(enh, **{"model.iface_features": "ic"})
    assert RTNet(ic.model, phys).n_params() == 133_253 + 2 * enh.model.width
    # periodic in y with the 'ic' features
    m = RTNet(ModelCfg(input_norm=True, periodic_y=True, fourier=True, iface_features="ic"), phys, dtype=F64)
    X0 = torch.rand(100, 3, dtype=F64) * torch.tensor([100.0, phys.Lx, 0.0], dtype=F64)
    X1 = X0.clone()
    X1[:, 2] = phys.Ly
    assert torch.allclose(m(X0), m(X1), atol=1e-12)
    # tanh(s) and sech^2(s) come last, and are 0 and 1 on the initial interface
    m0 = RTNet(ModelCfg(input_norm=True, periodic_y=True, fourier=True), phys, dtype=F64)
    X = _rand_pts(300, phys, 100.0, seed=2)
    E, E0 = m.embed(X), m0.embed(X)
    assert E.shape[1] == E0.shape[1] + 2 and torch.equal(E[:, :-2], E0)
    s = (X[:, 1] - phys.eta(X[:, 2:3]).ravel()) / phys.delta
    assert torch.allclose(E[:, -2], torch.tanh(s), atol=1e-14)
    assert torch.allclose(E[:, -1], 1.0 / torch.cosh(s) ** 2, atol=1e-14)
    y = torch.rand(50, 1, dtype=F64) * phys.Ly
    Ei = m.embed(torch.cat([torch.rand(50, 1, dtype=F64) * 100.0, phys.eta(y), y], 1))
    assert float(Ei[:, -2].abs().max()) < 1e-12 and float((Ei[:, -1] - 1.0).abs().max()) < 1e-12
    _raises(lambda: RTNet(ModelCfg(iface_features="psi"), phys), ValueError)


# ---- hard-IC output map ----
def test_hard_ic_map_is_exact_at_t0_and_on_the_walls():
    phys = Physics(modes=[[4, 0.05, -math.pi / 2]], t_max=12.0, wall_bc="nopenetration")
    X0 = _rand_pts(3000, phys, 0.0, seed=5)
    ex = phys.initial_state(X0[:, 1:2], X0[:, 2:3])
    for hard_p0 in (False, True):
        m = RTNet(_hard_cfg(hard_p0=hard_p0), phys, dtype=F64, seed=1)  # random network (out_init = 1)
        with torch.no_grad():
            N = m(X0)
            q = m.primitives(X0)
        assert float(N.abs().max()) > 0.1
        err = {k: float((a - b).abs().max()) for k, a, b in zip(("rho", "u", "v", "p", "Y"), q, ex)}
        T = q[3] / (q[0] * phys.mixture(q[4])[0])
        err["T"] = float((T - phys.T0).abs().max())
        assert max(err[k] for k in ("u", "v", "Y", "T")) < 1e-12, (hard_p0, err)
        if hard_p0:
            assert max(err["rho"], err["p"]) < 1e-12, err
        else:
            assert err["p"] > 1e-6, err  # p(0) is free
        # equation of state and the map at t > 0
        X = _rand_pts(2000, phys, 12.0, seed=6)
        with torch.no_grad():
            N = m(X)
            rho, u, v, p, Y = m.primitives(X)
        t, x = X[:, 0:1], X[:, 1:2]
        phi = 1.0 - torch.exp(-t / 2.0)
        assert torch.allclose(p / (rho * phys.mixture(Y)[0]), phys.T0 * torch.exp(0.02 * phi * N[:, 0:1]), rtol=1e-13)
        assert torch.allclose(u, phys.U0 * phi * 4 * x * (phys.Lx - x) / phys.Lx ** 2 * N[:, 1:2], rtol=1e-12, atol=1e-18)
        assert torch.allclose(v, phys.U0 * phi * N[:, 2:3], rtol=1e-12, atol=1e-18)
        psi = x - phys.eta(X[:, 2:3]) - phys.lambda0 * phi * N[:, 4:5]
        assert torch.allclose(Y, 0.5 * (1.0 + torch.tanh(psi / phys.delta)), rtol=1e-12, atol=1e-15)
        assert float(u.abs().max()) > 0
        # u = 0 on both walls
        for xw in (0.0, phys.Lx):
            Xw = X.clone()
            Xw[:, 1] = xw
            with torch.no_grad():
                assert bool((m.primitives(Xw)[1] == 0).all())


def test_hard_ic_zero_output_is_the_frozen_state():
    """With zero output, the map is the frozen initial state (loss on points stratified in time)."""
    phys = Physics(modes=[[4, 0.03, -math.pi / 2]], t_max=20.0)
    m = RTNet(_hard_cfg(out_init=0.0), phys, dtype=F64)
    assert float(m.out.weight.abs().max()) == 0.0 and float(m.out.bias.abs().max()) == 0.0
    edges = np.array([0, 0.25, 0.5, 1, 2, 4, 6, 8, 10], dtype=float)
    rng = np.random.default_rng(7)
    pts, w = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        pts.append(np.stack([rng.uniform(a, b, 1500), rng.uniform(0, phys.Lx, 1500), rng.uniform(0, phys.Ly, 1500)], 1))
        w.append(np.full(1500, (b - a) / (edges[-1] - edges[0]) / 1500))
    X, W = torch.tensor(np.concatenate(pts), dtype=F64), torch.tensor(np.concatenate(w), dtype=F64)
    pz = _loss_parts(m, phys, X, W)
    pf = _loss_parts(_Frozen(phys), phys, X, W)
    Lzero, Lf = sum(pz.values()), sum(pf.values())
    assert abs(Lzero - Lf) <= 1e-10 * Lf, (Lzero, Lf)
    assert abs(Lzero / 2.2161758647353474e-4 - 1.0) < 1e-8, Lzero
    assert all(pz[k] == 0.0 for k in ("mass", "species", "mom_y", "energy")), pz  # only (rho_bar - rho) g in mom_x


def test_hard_ic_keeps_the_network_and_out_init_scales_only_the_output_layer():
    for name in ("baseline", "enhanced"):
        cfg = preset(name, "smoke")
        soft = RTNet(cfg.model, cfg.physics)
        hard = RTNet(override(cfg, **{"model.ansatz": "hard_ic"}).model, cfg.physics)
        assert soft.n_params() == hard.n_params() == (116_741 if name == "baseline" else 133_253)
        for a, b in zip(soft.parameters(), hard.parameters()):
            assert torch.equal(a, b)
        half = RTNet(override(cfg, **{"model.out_init": 0.5}).model, cfg.physics)
        for (k, a), (_, b) in zip(soft.named_parameters(), half.named_parameters()):
            assert torch.equal(b, 0.5 * a) if k.startswith("out.") else torch.equal(a, b), k
        for (k, a), (_, b) in zip(soft.named_buffers(), half.named_buffers()):
            assert torch.equal(a, b), k


def test_hard_ic_guards():
    d = _tmp()
    try:
        ok = override(preset("linear_enhanced", "smoke"), **HARD)
        Trainer(ok, run_dir=d, verbose=False)  # these settings pass
        for bad in ({"train.weighting": "gradnorm"}, {"train.weighting": "two_stage"}, {"train.w_stage1": [1, 1, 1]},
                    {"train.ic_Y_loss": "bce"}, {"physics.ic_pressure": "consistent"},
                    {"model.output_scaling": False}, {"model.ic_tau": 0.0},
                    {"train.w_stage1": [1, 0, 0]}, {"train.w_stage1": [1, -1.0, 0]},  # a free p(0) needs the IC term
                    {"model.hard_p0": "false"}, {"model.hard_p0": "False"}, {"model.hard_p0": 0}):
            _raises(lambda: Trainer(override(ok, **bad), run_dir=d, verbose=False), ValueError)
        _raises(lambda: Trainer(override(ok, **{"model.ansatz": "hard"}), run_dir=d, verbose=False), ValueError)
        _raises(lambda: InverseTrainer(ok, InverseCfg()), ValueError)  # the inverse problem needs hard_p0 = True
        # with a hard p(0), the IC term vanishes by construction, so the weight may be 0
        assert check_options(override(ok, **{"train.w_stage1": [1, 0, 0], "model.hard_p0": True})) == []
        # a non-boolean hard_p0 raises with the soft map too
        _raises(lambda: check_options(override(preset("enhanced", "smoke"), **{"model.hard_p0": "false"})), ValueError)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_hard_ic_free_p0_is_fixed_by_the_ic_term_only():
    """A uniform shift of N4 scales p and rho and can lower the PDE loss toward 0, so only the IC term fixes p(0)."""
    ok = override(preset("linear_enhanced", "smoke"), **HARD)
    d = _tmp()
    try:
        tr = Trainer(ok, run_dir=d, verbose=False)
        X = tr._points_for_epoch(0)
        L = {}
        for c in (0.0, -100.0):
            with torch.no_grad():
                tr.model.out.bias.zero_()
                tr.model.out.bias[3] = c  # out_init = 0: N = (0, 0, 0, c, 0)
            Ls, _ = tr.losses(X)
            L[c] = (float(Ls[0]), float(Ls[1]))
        assert abs(L[-100.0][0] / (L[0.0][0] * math.exp(-200.0 * ok.model.pressure_scale)) - 1.0) < 1e-9, L
        assert L[0.0][1] < 1e-20 and L[-100.0][1] > 0.1, L  # only the IC term penalizes the shift
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_command_line_spelling_of_booleans():
    """--set reads Python literals, then JSON, then strings, so that `false` is a boolean and not a true string."""
    v = _parse_set(["a=false", "b=true", "c=null", "d=[1, true, null]", "e=False", "f=[[4, 0.05, -1.5707963267948966]]",
                    "g=mean", "h=results/growth", "i=1e-3", "j='quoted'"])
    assert v == {"a": False, "b": True, "c": None, "d": [1, True, None], "e": False,
                 "f": [[4, 0.05, -1.5707963267948966]], "g": "mean", "h": "results/growth", "i": 1e-3, "j": "quoted"}
    assert v["a"] is False and v["b"] is True and v["e"] is False
    hard = {**{k: x for k, x in HARD.items() if k != "model.hard_p0"}, "model.out_init": 1.0}  # random network
    sets = [f"{k}={x}" if isinstance(x, str) else f"{k}={x!r}" for k, x in hard.items()]
    for spelling, hard_p0 in (("false", False), ("False", False), ("true", True)):
        cfg = _cfg(Namespace(config=None, preset="linear_enhanced", scale="smoke",
                             set=sets + [f"model.hard_p0={spelling}"], threads=0))
        assert cfg.model.hard_p0 is hard_p0 and cfg.model.ansatz == "hard_ic" and cfg.train.w_stage1 == [1, 1, 0]
        d = _tmp()
        try:
            tr = Trainer(cfg, run_dir=d, verbose=False)
            with torch.no_grad():
                p = tr.model.primitives(tr.X_ic)[3]
            err = float((p - tr.phys.initial_state(tr.X_ic[:, 1:2], tr.X_ic[:, 2:3])[3]).abs().max())
            assert (err < 1e-12) if hard_p0 else (err > 1e-6), (spelling, err)
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_resume_is_exact_with_the_hard_ic_map():
    cfg = _short("linear_enhanced", **HARD, **{"model.iface_features": "ic", "train.pde_t0_weight": 1.0,
                                               "train.pde_t0_points": 64, "train.pde_band_frac": 0.5,
                                               "train.pde_t_power": 2.0})
    diff = _resume_diff(cfg)
    assert diff < 1e-6, diff
