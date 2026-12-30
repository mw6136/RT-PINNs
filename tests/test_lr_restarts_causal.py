"""Tests for learning-rate restarts at the horizon stages, the causal eps set from the frozen-state loss, and
the residual-based adaptive distribution (RAD) with causal weights.
"""
import io
import json
import math
import shutil
import tempfile
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from rtpinn import losses as Lz
from rtpinn import sampling as S
from rtpinn.config import PRESETS, RunCfg, TrainCfg, override, preset
from rtpinn.model import RTNet
from rtpinn.optim import _LRFactor, build_scheduler, lr_restarts
from rtpinn.train import Trainer, check_options

F64 = torch.float64
A05 = [[4, 0.05, -1.5707963267948966]]
# settings of a small-amplitude training (t <= 12): shared, for the hard-IC map, and for the ordering in time
COMMON = {"physics.modes": A05, "physics.t_max": 12, "physics.wall_bc": "nopenetration", "train.epochs": 2500,
          "train.n_pde": 3072, "train.ckpt_every": 250, "train.lr_schedule": "cosine", "train.lr_warmup": 50,
          "train.pde_band_frac": 0.5, "train.pde_band_width": 4, "train.pde_t_power": 2, "train.pde_t0_weight": 1,
          "train.pde_t0_points": 1024, "model.p_background": "mean", "model.pressure_scale": 0.0157,
          "model.iface_features": "ic", "model.periodic_modes": 8, "train.gradnorm_clip": [0.1, 100]}
HARD = {"model.ansatz": "hard_ic", "model.out_init": 0, "model.ic_tau": 2, "model.hard_p0": False,
        "model.temp_scale": 0.02, "train.weighting": "fixed", "train.w_stage1": [1, 1, 0], "train.ic_Y_loss": "mse"}
TIME = {"train.horizon": [[0, 3], [0.25, 6], [0.5, 9], [0.75, 12]], "train.lr_restart": True,
        "train.lr_restart_decay": 0.8, "train.causal": True, "train.causal_eps_rel": 0.25, "train.causal_bins": 16,
        "train.rad_causal": True}
SMOKE_POINTS = ("train.epochs", "train.n_pde", "train.ckpt_every")  # not applied at the smoke scale


def _tmp():
    return Path(tempfile.mkdtemp(prefix="rtpinn_test_"))


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


def _case(hard: bool, scale="local", time=True, **extra):
    """linear_enhanced at `scale` with COMMON, HARD (if hard), TIME (if time), and the overrides `extra`."""
    common = {k: v for k, v in COMMON.items() if scale == "local" or k not in SMOKE_POINTS}
    return override(preset("linear_enhanced", scale), **common, **(HARD if hard else {}), **(TIME if time else {}), **extra)


def _short(cfg, **extra):
    """A short schedule for the resume tests."""
    return override(cfg, **{"train.epochs": 24, "train.ckpt_every": 12, "train.log_every": 6, "train.resample_every": 5,
                            "train.gradnorm_every": 4, "train.switch_epoch": 10, "train.lr_step": 7, **extra})


def _resume(cfg):
    """Parameter difference (max), causal eps, and lr of a full training and one stopped at epoch 13 and resumed."""
    d1, d2 = _tmp(), _tmp()
    try:
        full = Trainer(cfg, run_dir=d1, verbose=False).fit()
        Trainer(cfg, run_dir=d2, verbose=False).fit(stop_epoch=13)
        resumed = Trainer(cfg, run_dir=d2, verbose=False).fit(resume=True)
        a = torch.cat([p.detach().flatten() for p in full.model.parameters()])
        b = torch.cat([p.detach().flatten() for p in resumed.model.parameters()])
        lr = (full.opt.param_groups[0]["lr"], resumed.opt.param_groups[0]["lr"])
        return (a - b).abs().max().item(), (full.causal_eps, resumed.causal_eps), lr
    finally:
        shutil.rmtree(d1, ignore_errors=True)
        shutil.rmtree(d2, ignore_errors=True)


def _lrs(tc, n=None):
    """Learning rates of epochs 0..n-1 under build_scheduler(tc), and the scheduler."""
    p = [torch.nn.Parameter(torch.zeros(1))]
    opt = torch.optim.SGD(p, lr=tc.lr)
    sch = build_scheduler(opt, tc)
    out = []
    for _ in range(tc.epochs if n is None else n):
        out.append(opt.param_groups[0]["lr"])
        opt.step()
        if sch:
            sch.step()
    return out, sch


def _reference_factor(kind, epochs, step, gamma, warmup, e):
    """Reference learning-rate factor of a schedule without restarts."""
    E, step = max(1, epochs), max(1, step)
    f = 1.0
    if warmup and e < warmup:
        f = (e + 1) / warmup
    if kind == "step":
        return f * gamma ** (e // step)
    if kind == "exp":
        return f * gamma ** (min(e, E) / E)
    if kind == "cosine":
        c = 0.5 * (1.0 + math.cos(math.pi * min(e, E) / E))
        return f * (1e-3 + (1.0 - 1e-3) * c)
    return f


def _t_hi_changes(cfg):
    """Epochs at which Trainer.t_hi changes (no network is built)."""
    me = SimpleNamespace(cfg=cfg, phys=cfg.physics)
    th = [Trainer.t_hi(me, e) for e in range(cfg.train.epochs)]
    return tuple(e for e in range(1, len(th)) if th[e] != th[e - 1])


# ---- learning-rate restarts ----
def test_lr_factor_without_restarts():
    for kind in ("step", "exp", "cosine", "none"):
        for E, st, g, w in ((100, 10, 0.5, 5), (2500, 80, 0.9, 50), (60, 1, 0.9, 0), (1, 1, 0.3, 3), (24, 7, 0.9, 1)):
            for f in (_LRFactor(kind, E, st, g, w), _LRFactor(kind, E, st, g, w, (), 0.8)):
                assert all(f(e) == _reference_factor(kind, E, st, g, w, e) for e in range(E + 3)), (kind, E)
                # the attributes that LambdaLR saves in the checkpoint
                assert sorted(f.__dict__) == ["E", "gamma", "kind", "step", "warm"], f.__dict__
    # lr_restart off with a horizon, or on without one, gives the plain schedule
    for kind, warm in (("step", 0), ("step", 5), ("cosine", 0), ("cosine", 5), ("exp", 3), ("none", 0), ("none", 4)):
        plain = TrainCfg(lr=1.0, lr_schedule=kind, lr_step=10, lr_gamma=0.5, lr_warmup=warm, epochs=100)
        ref, sch0 = _lrs(plain)
        for tc in (TrainCfg(**{**plain.__dict__, "horizon": [[0.0, 5.0], [0.5, 10.0]]}),
                   TrainCfg(**{**plain.__dict__, "lr_restart": True}),
                   TrainCfg(**{**plain.__dict__, "lr_restart": True, "horizon": [[0.0, 5.0]]})):
            assert lr_restarts(tc) == ()
            lrs, sch = _lrs(tc)
            assert type(sch) is type(sch0) and lrs == ref, (kind, warm, type(sch))
    # step schedule with warm-up, lr_restart on, and no horizon
    lrs, _ = _lrs(TrainCfg(lr=1.0, lr_schedule="step", lr_step=10, lr_gamma=0.5, lr_warmup=5, epochs=100,
                           lr_restart=True), 25)
    assert abs(lrs[0] - 0.2) < 1e-12 and abs(lrs[4] - 1.0) < 1e-12
    assert abs(lrs[9] - 1.0) < 1e-12 and abs(lrs[10] - 0.5) < 1e-12 and abs(lrs[20] - 0.25) < 1e-12
    # no preset restarts
    for name in PRESETS:
        assert lr_restarts(preset(name, "smoke").train) == (), name


def test_lr_restarts_at_the_horizon_stages():
    # cosine, warm-up 50, 2500 epochs, stages at 0.25, 0.5, and 0.75, decay 0.8
    cfg = _case(hard=True)
    tc = cfg.train
    assert lr_restarts(tc) == (625, 1250, 1875) == _t_hi_changes(cfg)
    lrs, sch = _lrs(tc)
    assert isinstance(sch, torch.optim.lr_scheduler.LambdaLR)
    starts, ends = (0, 625, 1250, 1875), (625, 1250, 1875, 2500)
    for k, (s, e) in enumerate(zip(starts, ends)):
        assert abs(lrs[s] / (tc.lr * 0.8 ** k / 50) - 1.0) < 1e-12, (k, lrs[s])           # decay^k / warm-up
        assert abs(lrs[e - 1] / (tc.lr * 1e-3 * 0.8 ** k) - 1.0) < 0.01, (k, lrs[e - 1])  # cosine floor 1e-3 decay^k
        for i in range(s, e):  # warm-up and cosine between two restarts
            el = i - s
            f = min(1.0, (el + 1) / 50) * (1e-3 + (1 - 1e-3) * 0.5 * (1 + math.cos(math.pi * el / (e - s))))
            assert abs(lrs[i] / (tc.lr * 0.8 ** k) - f) < 1e-12, (i, lrs[i])
    # the restarts are the epochs at which t_hi changes, also when frac * epochs is not an integer
    for epochs, horizon in ((10, [[0, 4], [1 / 3, 8], [2 / 3, 12]]), (60, [[0, 3], [0.25, 6], [0.5, 9], [0.75, 12]]),
                            (3, [[0, 3], [0.25, 6], [0.5, 9], [0.75, 12]]), (7, [[0.0, 2.0], [0.3, 4.0]])):
        c = override(cfg, **{"train.epochs": epochs, "train.horizon": horizon})
        assert lr_restarts(c.train) == _t_hi_changes(c), (epochs, lr_restarts(c.train), _t_hi_changes(c))
    # 'step' and 'exp' count epochs from the last restart, and restarts use a LambdaLR even without a warm-up
    st = TrainCfg(lr=1.0, lr_schedule="step", lr_step=10, lr_gamma=0.5, lr_warmup=0, epochs=100,
                  horizon=[[0.0, 1.0], [0.5, 2.0]], lr_restart=True, lr_restart_decay=0.25)
    lrs, sch = _lrs(st)
    assert isinstance(sch, torch.optim.lr_scheduler.LambdaLR)
    assert lrs[49] == 0.5 ** 4 and lrs[50] == 0.25 and lrs[59] == 0.25 and lrs[60] == 0.125 and lrs[99] == 0.25 * 0.5 ** 4
    ex = TrainCfg(lr=1.0, lr_schedule="exp", lr_gamma=0.1, lr_warmup=0, epochs=100, horizon=[[0.0, 1.0], [0.6, 2.0]],
                  lr_restart=True, lr_restart_decay=0.5)
    lrs, _ = _lrs(ex)
    assert abs(lrs[59] - 0.1 ** (59 / 60)) < 1e-15 and lrs[60] == 0.5 and abs(lrs[99] - 0.5 * 0.1 ** (39 / 40)) < 1e-15
    lrs, _ = _lrs(TrainCfg(**{**ex.__dict__, "lr_schedule": "none", "lr_warmup": 4}))
    assert lrs[0] == 0.25 and lrs[3] == 1.0 and lrs[59] == 1.0 and lrs[60] == 0.125 and lrs[63] == 0.5 and lrs[99] == 0.5


def test_lr_restart_scheduler_state_roundtrip():
    """A scheduler with restarts that is rebuilt from a checkpoint continues with the same rates."""
    tc = _case(hard=False).train
    p = [torch.nn.Parameter(torch.zeros(1))]
    opt = torch.optim.SGD(p, lr=tc.lr)
    sch = build_scheduler(opt, tc)
    for _ in range(700):
        opt.step()
        sch.step()
    buf = io.BytesIO()
    torch.save({"sched": sch.state_dict(), "opt": opt.state_dict()}, buf)
    saved = sch.state_dict()["lr_lambdas"][0]
    assert saved["restarts"] == (625, 1250, 1875) and saved["decay"] == 0.8
    buf.seek(0)
    state = torch.load(buf, weights_only=False)
    opt2 = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=tc.lr)
    sch2 = build_scheduler(opt2, tc)
    opt2.load_state_dict(state["opt"])
    sch2.load_state_dict(state["sched"])
    for _ in range(1300):
        assert opt.param_groups[0]["lr"] == opt2.param_groups[0]["lr"]
        opt.step(); sch.step(); opt2.step(); sch2.step()


def test_resume_is_exact_with_lr_restarts():
    cfg = _short(preset("enhanced", "smoke"), **{
        "train.horizon": [[0.0, 25.0], [0.25, 50.0], [0.5, 75.0], [0.75, 100.0]], "train.lr_restart": True,
        "train.lr_restart_decay": 0.8})
    assert lr_restarts(cfg.train) == (6, 12, 18)
    diff, _, lr = _resume(cfg)
    assert diff == 0.0 and lr[0] == lr[1], (diff, lr)


# ---- causal eps and causal RAD ----
def test_frozen_loss_at_a005():
    """At a0 = 0.05, the frozen-state loss is 6.2e-4 to within 5 %, on two random draws and by the midpoint rule."""
    phys = override(preset("enhanced", "local"), **{"physics.modes": A05, "physics.t_max": 12.0}).physics
    X = S.interior(phys, 8192, 7, 0, F64, "cpu")  # Latin hypercube draw
    Lf = Lz.frozen_loss(phys, X, True)
    assert abs(Lf / 6.30990209952214e-04 - 1.0) < 1e-9, Lf
    assert abs(Lf / 6.2e-4 - 1.0) < 0.05, Lf
    rng = np.random.default_rng(1)  # uniform random draw
    t, y, x = 12.0 * rng.uniform(0, 1, 16384), rng.uniform(0, phys.Ly, 16384), rng.uniform(0, phys.Lx, 16384)
    Lj = Lz.frozen_loss(phys, torch.tensor(np.stack([t, x, y], 1), dtype=F64), True)
    assert abs(Lj - 6.19e-4) < 0.005e-4 and abs(Lj / 6.2e-4 - 1.0) < 0.05, Lj
    nx, ny = 2000, 32  # midpoint rule
    xg, yg = torch.meshgrid((torch.arange(nx, dtype=F64) + 0.5) * phys.Lx / nx,
                            (torch.arange(ny, dtype=F64) + 0.5) * phys.Ly / ny, indexing="ij")
    G = torch.stack([torch.full_like(xg, 6.0).flatten(), xg.flatten(), yg.flatten()], 1)
    Lq = Lz.frozen_loss(phys, G, True)
    assert abs(Lq / 6.2e-4 - 1.0) < 0.05 and abs(Lq / 6.4014e-4 - 1.0) < 1e-3, Lq
    # the residual of the frozen state is (rho_bar - rho) g in mom_x only, and it does not depend on t
    _, r = Lz.pde_residuals(Lz._FrozenState(phys), phys, X[:2000], True)
    assert all(float(r[k].abs().max()) == 0.0 for k in ("mass", "species", "mom_y", "energy"))
    Xt = X.clone()
    Xt[:, 0] = 12.0 - X[:, 0]
    assert Lz.frozen_loss(phys, Xt, True) == Lf
    assert abs(Lz.frozen_loss(phys, X, False) / (Lf * phys.residual_scales()["mom_x"] ** 2) - 1.0) < 1e-12
    assert abs(Lz.frozen_loss(phys, X, True, chunk=1000) / Lf - 1.0) < 1e-12
    # the hard-IC map with zero output is the frozen state, so the PDE loss is frozen_loss
    cfg = _case(hard=True, scale="smoke", time=False)
    m = RTNet(cfg.model, cfg.physics, dtype=F64)
    Xs = S.interior(cfg.physics, 2048, 3, 0, F64, "cpu", band_frac=0.5, band_width=4.0, t_power=2.0)
    L0, _, _, _ = Lz.pde_loss(m, cfg.physics, Xs, True)
    assert abs(float(L0) / Lz.frozen_loss(cfg.physics, Xs, True) - 1.0) < 1e-12


def test_causal_eps_from_the_frozen_loss():
    d = _tmp()
    try:
        # causal_eps_rel = 0 leaves causal_eps unchanged
        c0 = override(preset("enhanced", "smoke"), **{"train.causal": True})
        tr = Trainer(c0, run_dir=d, verbose=False)
        assert c0.train.causal_eps_rel == 0.0 and tr.causal_eps is c0.train.causal_eps and tr.frozen_L is None
        X = tr._points_for_epoch(0)
        ref, _, _, _ = Lz.pde_loss(tr.model, tr.phys, X, True, {"eps": 1.0, "bins": c0.train.causal_bins,
                                                                  "t_hi": c0.physics.t_max})
        assert float(tr.losses(X)[0][0]) == float(ref)
        # eps = 0.25 / L_f, where L_f is the frozen-state loss on the first PDE draw of the trainer (t_hi = 3)
        cfg = _case(hard=True)
        tr = Trainer(cfg, run_dir=d, verbose=False)
        tc = cfg.train
        X0 = S.interior(tr.phys, tc.n_pde, tc.seed, 0, F64, "cpu", t_hi=3.0, band_frac=tc.pde_band_frac,
                        band_width=tc.pde_band_width, t_power=tc.pde_t_power)
        assert tc.n_pde == 3072 and torch.equal(tr._points_for_epoch(0), X0)
        assert tr.frozen_L == Lz.frozen_loss(tr.phys, X0, True) and tr.causal_eps == 0.25 / tr.frozen_L
        assert 40.0 < tr.causal_eps < 60.0, tr.causal_eps  # the band raises L_f about 8 times over a uniform draw
        # zero output is the frozen state, so the last of the 16 time bins gets the weight exp(-15 kappa) = exp(-3.75)
        Lu, _, _, _ = Lz.pde_loss(tr.model, tr.phys, X0, True)
        assert abs(float(Lu) / tr.frozen_L - 1.0) < 1e-12
        Ls, parts = tr.losses(X0)
        Lc, _, _, info = Lz.pde_loss(tr.model, tr.phys, X0, True, {"eps": tr.causal_eps, "bins": 16, "t_hi": 3.0})
        assert abs(math.log(parts["info"]["causal_min_w"]) + 3.75) < 0.3, parts["info"]["causal_min_w"]
        assert parts["info"]["causal_min_w"] == info["causal_min_w"]
        L0, _, _, _ = Lz.pde_loss(tr.model, tr.phys, tr.X_ic[-1024:], True)
        assert float(Ls[0]) == float(Lc + 1.0 * L0)  # plus the t = 0 slice (weight 1)
        # eps does not depend on the network, so the soft map gets the same
        assert Trainer(_case(hard=False), run_dir=d, verbose=False).causal_eps == tr.causal_eps
        # a flat interface (as in the inverse problem) keeps causal_eps for every IC pressure, although the frozen-state
        # loss of 'harmonic' is not 0
        L05 = tr.frozen_L
        flat = override(cfg, **{"physics.modes": [[4, 0.0, 0.0]]})
        tr = Trainer(flat, run_dir=d, verbose=False)
        assert tr.frozen_L == 0.0 and tr.causal_eps is flat.train.causal_eps
        assert 0.0 < Lz.frozen_loss(flat.physics, X0, True) < 1e-6 * L05  # only the error of the ln p0 table
        soft_flat = override(_case(hard=False), **{"physics.modes": [[4, 0.0, 0.0]], "model.p_background": "smooth"})
        for ic in ("mean", "consistent", "harmonic"):
            c = override(soft_flat, **{"physics.ic_pressure": ic})
            tr = Trainer(c, run_dir=d, verbose=False)
            assert Lz.flat_interface(c.physics) and tr.frozen_L == 0.0 and tr.causal_eps == c.train.causal_eps == 1.0, ic
        assert Lz.frozen_loss(override(soft_flat, **{"physics.ic_pressure": "harmonic"}).physics, X0, True) > 1e-3
        assert not Lz.flat_interface(cfg.physics)
        assert Lz.flat_interface(override(cfg, **{"physics.modes": [[0, 0.3, 0.0], [4, 0.0, 1.0]]}).physics)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_frozen_loss_with_viscous_physics():
    """With viscous terms, the frozen-state loss still evaluates and equals the inviscid one (no stress, no heat flux).
    Zeros that depend on t alone (`TimeOnly`) leave no graph for the second derivatives."""

    class TimeOnly(Lz._FrozenState):
        def primitives(self, X):
            z = 0.0 * X[:, 0:1]
            return tuple(q + z for q in self.phys.initial_state(X[:, 1:2], X[:, 2:3]))

    cfg = _case(hard=False)
    cv = override(cfg, **{"physics.viscous": True})
    X0 = S.interior(cfg.physics, 3072, 0, 0, F64, "cpu", t_hi=3.0, band_frac=0.5, band_width=4.0, t_power=2.0)
    Li = Lz.frozen_loss(cfg.physics, X0, True)
    for X in (X0, X0.float()):
        _, r = Lz.pde_residuals(TimeOnly(cfg.physics), cfg.physics, X, True)
        assert Lz.frozen_loss(cfg.physics, X, True) == float(sum(v.detach() ** 2 for v in r.values()).sum()) / 3072
        _raises(lambda: Lz.pde_residuals(TimeOnly(cv.physics), cv.physics, X[:64], True), RuntimeError)
        assert abs(Lz.frozen_loss(cv.physics, X, True) / Li - 1.0) < (1e-12 if X.dtype == F64 else 1e-4), X.dtype
    Xg = X0[:64].clone().requires_grad_(True)
    u = Lz._FrozenState(cv.physics).primitives(Xg)[1]
    du = torch.autograd.grad(u, Xg, torch.ones_like(u), create_graph=True)[0]
    assert du.requires_grad and float(du.abs().max()) == 0.0
    d = _tmp()
    try:
        tr = Trainer(cv, run_dir=d, verbose=False)
        assert tr.frozen_L == Lz.frozen_loss(cv.physics, X0, True) and tr.causal_eps == 0.25 / tr.frozen_L
        assert abs(tr.causal_eps / (0.25 / Li) - 1.0) < 1e-12
        Ls, parts = tr.losses(tr._points_for_epoch(0))
        assert math.isfinite(float(Ls[0])) and "causal_min_w" in parts["info"]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_inverse_problem_keeps_one_causal_eps():
    """In the inverse problem, the causal PDE loss and causal RAD both use train.causal_eps, for every IC pressure."""
    from rtpinn.inverse import InverseCfg, InverseTrainer
    root, seen, weights = _tmp(), [], Lz.causal_weights
    try:
        for ic in ("mean", "harmonic"):
            base = override(preset("enhanced", "smoke"), **{"physics.ic_pressure": ic, "physics.t_max": 20.0})
            twin = root / f"twin_{ic}"
            t = Trainer(base, run_dir=twin, verbose=False)  # an untrained twin is enough
            t.cfg.save(twin / "config.json")
            torch.save(t.model.state_dict(), twin / "model_final.pt")
            cfg = override(base, **{"train.epochs": 2, "train.causal": True, "train.causal_eps_rel": 0.25,
                                    "train.rad_causal": True})
            icfg = InverseCfg(truth="twin", truth_path=str(twin), obs_times=[5.0, 10.0], n_data=64)
            tr = InverseTrainer(cfg, icfg, run_dir=root / f"inv_{ic}", verbose=False)
            assert Lz.flat_interface(tr.phys) and tr.frozen_L == 0.0, (ic, tr.frozen_L)
            assert tr.causal_eps == tr.cfg.train.causal_eps == 1.0, (ic, tr.causal_eps)
            Lz.causal_weights = lambda Lb, eps: (seen.append(eps), weights(Lb, eps))[1]
            try:
                X = tr._draw_pde(1)  # causal RAD
                tr.losses(X)  # causal PDE loss
            finally:
                Lz.causal_weights = weights
            assert seen == [1.0, 1.0], (ic, seen)
            seen.clear()
        assert tr.fit()["epochs"] == 2
    finally:
        Lz.causal_weights = weights
        shutil.rmtree(root, ignore_errors=True)


def test_causal_rad():
    cfg = _case(hard=True, scale="smoke")  # RAD, horizon stages at epochs 15, 30, and 45
    tc = cfg.train
    assert tc.sampler == "rad" and tc.epochs == 60
    d = _tmp()
    seen, rad_select = {}, S.rad_select

    def spy(cand, sq, *args):
        seen["cand"], seen["sq"] = cand, sq
        return rad_select(cand, sq, *args)

    try:
        # with eps = 0, causal RAD selects the points of plain RAD
        zero = override(cfg, **{"train.causal_eps_rel": 0.0, "train.causal_eps": 0.0})
        on, off = (Trainer(override(zero, **{"train.rad_causal": v}), run_dir=d, verbose=False) for v in (True, False))
        assert on.causal_eps == 0.0
        for e in (1, 31):
            assert torch.equal(on._draw_pde(e), off._draw_pde(e)), e
        # with eps > 0, the squared residuals of the pool are multiplied by causal weights, with the time bins over the
        # horizon of the epoch (t_hi = 9 at epoch 31)
        tr = Trainer(cfg, run_dir=d, verbose=False)
        plain = Trainer(override(cfg, **{"train.rad_causal": False}), run_dir=d, verbose=False)
        assert tr.causal_eps == plain.causal_eps and tr.causal_eps > 10
        for e in (1, 31):
            th = tr.t_hi(e)
            assert th == (3.0 if e == 1 else 9.0)
            cand = S.pool(tr.phys, tc.rad_pool * tc.n_pde, tc.seed, e, tr.dtype, "cpu", t_hi=th,
                          band_frac=tc.pde_band_frac, band_width=tc.pde_band_width, t_power=tc.pde_t_power)
            _, r = Lz.pde_residuals(tr.model, tr.phys, cand, True)
            sq = sum(v.detach() ** 2 for v in r.values()).numpy().ravel()
            b = np.clip(np.floor(cand[:, 0].numpy() / th * 16).astype(int), 0, 15)
            Lb = np.array([sq[b == i].mean() if (b == i).any() else 0.0 for i in range(16)])
            w = np.exp(-tr.causal_eps * np.concatenate([[0.0], np.cumsum(Lb)[:-1]]))
            S.rad_select = spy
            try:
                got = tr._draw_pde(e)
            finally:
                S.rad_select = rad_select
            assert torch.equal(seen["cand"], cand), e
            ref = sq * w[b]
            assert np.abs(seen["sq"].numpy().ravel() - ref).max() <= 1e-12 * ref.max(), e
            assert w[-1] < 0.1 and torch.equal(got, rad_select(cand, seen["sq"], tc.n_pde, tc.rad_k, tc.rad_c, tc.seed, e))
            # the residual of the frozen state does not depend on t, so the causal weights favor early times
            ref_t = plain._draw_pde(e)[:, 0]
            assert float(got[:, 0].mean()) < 0.95 * float(ref_t.mean()), e
            assert float((got[:, 0] > th / 2).double().mean()) < float((ref_t > th / 2).double().mean()), e
    finally:
        S.rad_select = rad_select
        shutil.rmtree(d, ignore_errors=True)


def test_resume_is_exact_with_causal_eps_and_rad():
    """Horizon stages, learning-rate restarts, causal eps, and causal RAD together."""
    cfg = _short(_case(hard=False, scale="smoke"))
    assert lr_restarts(cfg.train) == (6, 12, 18) and cfg.train.sampler == "rad"
    diff, eps, lr = _resume(cfg)
    assert diff == 0.0 and eps[0] == eps[1] and lr[0] == lr[1], (diff, eps, lr)


def test_summary_records_the_frozen_loss_and_lbfgs_is_unaffected():
    d = _tmp()
    try:
        cfg = override(_case(hard=True, scale="smoke"), **{"train.epochs": 8, "train.lbfgs_iters": 6})
        tr = Trainer(cfg, run_dir=d, verbose=False).fit()
        assert tr.epoch == 8 and tr.lbfgs_done == 6
        s = json.loads((d / "summary.json").read_text())
        assert s["causal_eps_rel"] == 0.25 and s["frozen_loss"] == tr.frozen_L and s["causal_eps"] == tr.causal_eps
        assert s["lbfgs_iters"] == 6 and 10.0 < s["causal_eps"] < 100.0
        rows = (d / "log.csv").read_text().splitlines()
        head, last = rows[0].split(","), rows[-1].split(",")
        assert float(last[0]) == 14 and math.isnan(float(last[head.index("lr")]))  # the L-BFGS row
        # with the defaults, the summary has no causal keys
        shutil.rmtree(d, ignore_errors=True)
        Trainer(override(preset("baseline", "smoke"), **{"train.epochs": 2}), run_dir=d, verbose=False).fit()
        s = json.loads((d / "summary.json").read_text())
        assert sorted(s) == ["description", "epochs", "final", "lbfgs_iters", "n_params", "name", "wall_s", "weights"]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_options_of_restarts_and_causal_eps():
    ok = _case(hard=True, scale="smoke")
    assert check_options(ok) == [] and check_options(_case(hard=False, scale="smoke")) == []
    for bad in ({"train.lr_restart_decay": 0.0}, {"train.lr_restart_decay": -0.5}, {"train.causal_eps_rel": -0.25},
                {"train.lr_restart": "false"}, {"train.rad_causal": "true"}, {"train.rad_causal": 1}):
        _raises(lambda: check_options(override(ok, **bad)), ValueError)
    for extra, word in (({"train.horizon": []}, "lr_restart"), ({"train.causal": False, "train.rad_causal": False}, "eps"),
                        ({"train.sampler": "lhs"}, "rad_causal")):
        w = check_options(override(ok, **extra))
        assert len(w) == 1 and word in w[0], w
    # the command line accepts true and false (JSON) as well as True and False (Python)
    from rtpinn.__main__ import _cfg, _parse_set
    v = _parse_set(["train.lr_restart=true", "train.rad_causal=False", "train.lr_restart_decay=0.8",
                    "train.causal_eps_rel=0.25"])
    assert v == {"train.lr_restart": True, "train.rad_causal": False, "train.lr_restart_decay": 0.8,
                 "train.causal_eps_rel": 0.25} and v["train.lr_restart"] is True and v["train.rad_causal"] is False
    sets = [f"{k}={json.dumps(x)}" for k, x in {**COMMON, **HARD, **TIME}.items()]
    cli = _cfg(Namespace(config=None, preset="linear_enhanced", scale="local", set=sets, threads=0))
    assert cli.to_dict() == _case(hard=True).to_dict()
    # keys that a saved configuration lacks load at their defaults
    d = preset("enhanced", "smoke").to_dict()
    for k in ("lr_restart", "lr_restart_decay", "causal_eps_rel", "rad_causal"):
        del d["train"][k]
    tc = RunCfg.from_dict(d).train
    assert (tc.lr_restart, tc.lr_restart_decay, tc.causal_eps_rel, tc.rad_causal) == (False, 1.0, 0.0, False)
