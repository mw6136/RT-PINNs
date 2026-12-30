"""Tests for time marching (rtpinn.chain) and for the per-equation weights of the PDE loss (train.eq_weights)."""
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from rtpinn import chain as C
from rtpinn import losses as Lz
from rtpinn import sampling as S
from rtpinn.__main__ import _cfg, build_parser, main
from rtpinn.config import PRESETS, RunCfg, TrainCfg, override, preset
from rtpinn.evaluate import evaluate_run
from rtpinn.inverse import InverseCfg, InverseTrainer
from rtpinn.model import RTNet
from rtpinn.physics import Physics
from rtpinn.train import Trainer, check_options, load_model

F64 = torch.float64
ROOT = Path(__file__).resolve().parents[1]
A05 = [[4, 0.5, -math.pi / 2]]
# settings of the hard map for the single mode a0 = 0.5, as overrides and as arguments of --set
HARD = {"physics.wall_bc": "nopenetration", "train.ckpt_every": 250, "train.lr_schedule": "cosine",
        "train.lr_warmup": 50, "train.pde_band": "net", "train.pde_band_frac": 0.25, "train.pde_band_width": 4,
        "train.pde_t_power": 1.5, "train.pde_t0_weight": 1, "train.pde_t0_points": 2048, "model.p_background": "mean",
        "model.pressure_scale": 0.05, "model.temp_scale": 0.05, "model.iface_features": "psi", "model.periodic_modes": 8,
        "model.ansatz": "hard_ic", "model.out_init": 0, "model.ic_tau": 2, "model.hard_p0": True,
        "model.scalar_phi_power": 2, "train.weighting": "fixed", "train.w_stage1": [1, 1, 0], "train.ic_Y_loss": "mse",
        "physics.modes": A05}
HARD_SET = ['physics.wall_bc="nopenetration"', "train.ckpt_every=250", 'train.lr_schedule="cosine"',
            "train.lr_warmup=50", 'train.pde_band="net"', "train.pde_band_frac=0.25", "train.pde_band_width=4",
            "train.pde_t_power=1.5", "train.pde_t0_weight=1", "train.pde_t0_points=2048", 'model.p_background="mean"',
            "model.pressure_scale=0.05", "model.temp_scale=0.05", 'model.iface_features="psi"', "model.periodic_modes=8",
            'model.ansatz="hard_ic"', "model.out_init=0", "model.ic_tau=2", "model.hard_p0=True",
            "model.scalar_phi_power=2", 'train.weighting="fixed"', "train.w_stage1=[1,1,0]", 'train.ic_Y_loss="mse"',
            "physics.modes=[[4,0.5,-1.5707963267948966]]"]
NAMES = ("rho", "u", "v", "p", "Y")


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


def _hard(scale="smoke", **extra):
    return override(preset("enhanced", scale), **{**HARD, **extra})


def _models(base, edges, seed=10, dtype=F64):
    """Window networks of a chain with random weights, each started from the one before."""
    out = []
    for k, c in enumerate(C.window_configs(base, edges)):
        m = RTNet(c.model, c.physics, dtype=dtype, seed=seed + k)
        if out:
            m.set_start(out[-1])
        out.append(m)
    return out


def _trainable(base, ms, k, seed=10):
    """Trainable copy of window k of the chain `ms`, started from window k - 1."""
    c = C.window_configs(base, [m.t_min for m in ms] + [ms[-1].phys.t_max])[k]
    m = RTNet(c.model, c.physics, dtype=ms[k].lo.dtype, seed=seed + k)
    m.load_state_dict(ms[k].state_dict())
    if k:
        m.set_start(ms[k - 1])
    return m


def _grid(phys, t, nx=36, ny=28, dtype=F64):
    xs = torch.linspace(0.0, phys.Lx, nx, dtype=dtype)
    ys = torch.arange(ny, dtype=dtype) * (phys.Ly / ny)
    X, Y = torch.meshgrid(xs, ys, indexing="ij")
    return torch.stack([torch.full_like(X, t).ravel(), X.ravel(), Y.ravel()], 1)


def _rand_pts(n, phys, t_lo, t_hi, seed=0):
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(n, 3, generator=g, dtype=F64)
    return torch.stack([t_lo + (t_hi - t_lo) * u[:, 0], phys.Lx * u[:, 1], phys.Ly * u[:, 2]], 1)


def _set_cache(ms, on):
    for m in ms:
        m.start_cache = on
        m.clear_start_cache()


def _log_rows(path):
    """Header and rows of log.csv without the timing columns."""
    lines = Path(path).read_text().splitlines()
    head = lines[0].split(",")
    keep = [i for i, k in enumerate(head) if k not in ("wall_s", "dt_s")]
    return [[head[i] for i in keep]] + [[ln.split(",")[i] for i in keep] for ln in lines[1:]]


def _params(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


# ---- the window map ----
def test_two_windows_are_continuous_at_t_k():
    """Window k starts from the state of window k - 1, so the primitives and their x and y derivatives agree at t_k."""
    base = _hard(**{"model.out_init": 1.0})
    edges = [0.0, 2.0, 5.0, 6.0]
    ms = _models(base, edges)
    assert [m.cfg.scalar_phi_power for m in ms] == [2, 1.0, 1.0]  # phi^q with q = 1 in windows k >= 1
    for k in (1, 2):
        X = _grid(base.physics, edges[k])
        for cache in (True, False):
            _set_cache(ms, cache)
            with torch.no_grad():
                a, b = ms[k - 1].primitives(X), ms[k].primitives(X)
            for n, qa, qb in zip(NAMES, a, b):
                err = float((qa - qb).abs().max())
                assert err <= 1e-12 * max(float(qa.abs().max()), 1e-300), (k, cache, n, err)
                assert torch.equal(qa, qb), (k, cache, n)
        _set_cache(ms, True)
        Xg = X.clone().requires_grad_(True)
        qa, qb = ms[k - 1].primitives(Xg), ms[k].primitives(Xg)
        for n, fa, fb in zip(NAMES, qa, qb):
            ga = torch.autograd.grad(fa.sum(), Xg, retain_graph=True)[0]
            gb = torch.autograd.grad(fb.sum(), Xg, retain_graph=True)[0]
            scale = float(ga[:, 1:].abs().max()) + 1e-300
            assert float((ga[:, 1:] - gb[:, 1:]).abs().max()) <= 1e-10 * scale, (k, n)
        # start_primitives gives the same state
        with torch.no_grad():
            for qa, qb in zip(ms[k].primitives(X), ms[k].start_primitives(X)):
                assert torch.equal(qa, qb)
    # inside the window, the network moves the state away from the start
    with torch.no_grad():
        X = _grid(base.physics, 3.5)
        assert float((ms[1].primitives(X)[1] - ms[1].start_primitives(X)[1]).abs().max()) > 1e-4 * base.physics.U0


def test_start_cache_equals_the_recursion():
    """The cached start state gives the losses and gradients of the recursion. Viscous physics, which needs second
    derivatives, bypasses the cache."""
    base = _hard(**{"model.out_init": 1.0})
    edges = [0.0, 2.0, 4.0, 6.0]
    ms = _models(base, edges)
    top = _trainable(base, ms, 2)
    X = S.interior(top.phys, 300, 0, 1, F64, "cpu", band_frac=0.5, band_width=4.0, t_power=1.5)
    assert 4.0 <= float(X[:, 0].min()) and float(X[:, 0].max()) <= 6.0
    calls, hs = [], ms[1].hard_state
    ms[1].hard_state = lambda Xs: (calls.append(int(Xs.shape[0])), hs(Xs))[1]
    res = {}
    try:
        for cache in (True, False):
            _set_cache(ms + [top], cache)
            for rep in range(2):
                calls.clear()
                top.zero_grad()
                L, parts, sq, _ = Lz.pde_loss(top, top.phys, X, True)
                L.backward()
                res[cache, rep] = (float(L), sq, torch.cat([p.grad.flatten() for p in top.parameters()]), list(calls))
        assert res[True, 0][3] == [300] and res[True, 1][3] == []  # one fill, then cache hits only
        assert res[False, 0][3] == res[False, 1][3] == [300]  # without the cache, one evaluation per call
        (La, sqa, ga, _), (Lb, sqb, gb, _) = res[True, 1], res[False, 1]
        assert abs(La / Lb - 1.0) < 1e-13, (La, Lb)
        assert float((sqa - sqb).abs().max()) <= 1e-12 * float(sqb.abs().max())
        assert float((ga - gb).abs().max()) <= 1e-11 * float(gb.abs().max())
        assert float(ga.abs().max()) > 0
        # without grad, the cache holds the values only
        _set_cache(ms + [top], True)
        Xv = _rand_pts(200, top.phys, 4.0, 6.0, seed=3)
        with torch.no_grad():
            qv = top.primitives(Xv)
        assert len(top._start_cache) == 1 and top._start_cache[0][2] is None
        _set_cache(ms + [top], False)
        with torch.no_grad():
            for a, b in zip(qv, top.primitives(Xv)):
                assert torch.equal(a, b)
    finally:
        del ms[1].hard_state
    # with viscous physics, the cache stays empty
    vb = _hard(**{"model.out_init": 1.0, "physics.viscous": True})
    vs = _models(vb, edges)
    vtop = _trainable(vb, vs, 2)
    assert vtop.phys.viscous
    Lc = Lz.pde_loss(vtop, vtop.phys, X[:64], True)[0]
    assert vtop._start_cache == []
    _set_cache(vs + [vtop], False)
    assert float(Lz.pde_loss(vtop, vtop.phys, X[:64], True)[0]) == float(Lc)


def test_warm_start_and_the_frozen_continuation():
    """warm_start copies the previous network, except for the time normalization, and scales the output layers by
    out_init. With out_init = 0, the window continues the start state frozen in time."""
    base = _hard(**{"model.out_init": 1.0})
    edges = [0.0, 2.0, 4.0]
    prev = _models(base, edges)[0]
    c1 = C.window_configs(base, edges)[1]
    for k_out in (0.0, 0.5, 1.0):
        m = RTNet(c1.model, c1.physics, dtype=F64, seed=77)
        m.set_start(prev)
        C.warm_start(m, prev, k_out)
        src = dict(prev.named_parameters())
        for name, p in m.named_parameters():
            ref = src[name] * k_out if name.split(".")[0] in ("out", "psi_out") else src[name]
            assert torch.equal(p.detach(), ref.detach()), (k_out, name)
            assert p.requires_grad and not src[name].requires_grad
        bufs = dict(prev.named_buffers())
        for name, b in m.named_buffers():
            if name in ("lo", "hi"):
                assert float(b[0]) == (2.0 if name == "lo" else 4.0) and float(bufs[name][0]) == (0.0 if name == "lo" else 2.0)
            else:
                assert torch.equal(b, bufs[name]), name
        assert m.n_params() == 157_125  # the start is not counted
        if k_out == 0.0:
            X = _rand_pts(400, m.phys, 2.0, 4.0, seed=1)
            with torch.no_grad():
                assert float(m(X).abs().max()) == 0.0
                for a, b in zip(m.primitives(X), m.start_primitives(X)):
                    assert torch.equal(a, b)
    # a network of another width is refused
    other = RTNet(override(c1, **{"model.width": 64}).model, c1.physics, dtype=F64)
    _raises(lambda: C.warm_start(other, prev, 0.0), ValueError)


def test_features_and_level_set_of_a_window():
    """The 'psi' features follow the level set of the window, and the 'ic' features follow the start interface.
    The PDE loss reaches both nets of the window and nothing of the start."""
    base = _hard(**{"model.out_init": 1.0})
    edges = [0.0, 2.0, 4.0]
    ms = _models(base, edges)
    m = _trainable(base, ms, 1)
    d = base.physics.delta
    X = _rand_pts(300, m.phys, 2.0, 4.0, seed=2)
    with torch.no_grad():
        E, psi, Y = m.embed(X), m.level_set(X), m.primitives(X)[4]
        psi_s = m.start_level_set(X)
        assert torch.allclose(E[:, -2:-1], torch.tanh(psi / d), rtol=0, atol=1e-13)
        assert torch.allclose(E[:, -1:], 1.0 - torch.tanh(psi / d) ** 2, rtol=0, atol=1e-13)
        assert torch.allclose(Y, torch.sigmoid(2.0 * psi / d), rtol=0, atol=1e-14)
        assert torch.allclose(m.mass_fraction(X), Y, rtol=0, atol=1e-14)
        assert float((psi - psi_s).abs().max()) > 1e-3  # the window moves the interface
        assert torch.allclose(psi_s, ms[0].level_set(torch.cat([torch.full_like(X[:, :1], 2.0), X[:, 1:]], 1)),
                              rtol=0, atol=1e-13)
        X0 = X.clone()
        X0[:, 0] = 2.0
        assert torch.equal(m.level_set(X0), m.start_level_set(X0))
    # 'ic' features of the start interface
    ic = override(base, **{"model.iface_features": "ic"})
    mi = _models(ic, edges)
    with torch.no_grad():
        Ei = mi[1].embed(X)
        s = mi[1].start_level_set(X)
        assert torch.allclose(Ei[:, -2:-1], torch.tanh(s / d), rtol=0, atol=1e-13)
        eta = (X[:, 1:2] - base.physics.eta(X[:, 2:3])) / d
        assert float((Ei[:, -2:-1] - torch.tanh(eta)).abs().max()) > 0.1  # not those of the initial interface
    L = Lz.pde_loss(m, m.phys, X[:128], True)[0]
    L.backward()
    for k, p in m.named_parameters():
        assert p.grad is not None and float(p.grad.abs().max()) > 0, k
    assert all(p.grad is None for p in ms[0].parameters())


# ---- sampling and training of a window ----
def test_window_time_domain():
    """The draws, the time strata, the causal bins, and the time input are relative to the window [t_min, t_max]."""
    ph = Physics(modes=A05, t_min=20.0, t_max=40.0)
    ph0 = Physics(modes=A05, t_max=20.0)
    for p in (1.0, 1.5):
        for fn in (S.interior, S.pool):
            X = fn(ph, 4000, 0, 3, F64, "cpu", band_frac=0.25, band_width=4.0, t_power=p)
            X0 = fn(ph0, 4000, 0, 3, F64, "cpu", band_frac=0.25, band_width=4.0, t_power=p)
            assert torch.equal(X[:, 1:], X0[:, 1:])  # the same LHS draw, shifted in time
            assert torch.allclose(X[:, 0], X0[:, 0] + 20.0, rtol=0, atol=1e-12)
            t = X[:, 0].numpy()
            assert t.min() >= 20.0 and t.max() <= 40.0
            for s in (0.1, 0.5):
                assert abs(float(np.mean(t < 20.0 + 20.0 * s)) - s ** (1.0 / p)) < 0.02, (p, s)
    X = S.initial(ph, 300, 0, F64, "cpu", band_frac=0.5)
    assert bool((X[:, 0] == 20.0).all())
    B = S.boundary(ph, 500, 0, F64, "cpu")
    for v in B.values():
        assert 20.0 <= float(v[:, 0].min()) and float(v[:, 0].max()) <= 40.0
    # 'net' band: candidates and time strata over [20, 40], for a layer that moves with time
    seen = []

    def layer(P):
        seen.append(P[:, 0].clone())
        return torch.sigmoid((P[:, 1:2] - 0.5 * ph.Lx - 0.02 * (P[:, 0:1] - 20.0) * torch.cos(4.0 * P[:, 2:3])) / 0.1)

    X = S.interior(ph, 2000, 0, 4, F64, "cpu", band_frac=0.5, band_width=4.0, t_power=1.5)
    out, n_net = S.net_band(ph, layer, X, 0.5, 0, "netband", 4, t_power=1.5)
    assert n_net == 1000 and torch.equal(out[1000:], X[1000:])
    cand = torch.cat(seen)
    assert 20.0 <= float(cand.min()) and float(cand.max()) <= 40.0
    edges = 20.0 + 20.0 * (np.arange(S.NET_BAND_BINS + 1) / S.NET_BAND_BINS) ** 1.5
    cnt = lambda t: np.bincount(np.clip(np.searchsorted(edges, t, side="right") - 1, 0, S.NET_BAND_BINS - 1),
                                minlength=S.NET_BAND_BINS)
    assert np.array_equal(cnt(out[:1000, 0].numpy()), cnt(X[:1000, 0].numpy()))
    # causal bins over [t_min, t_hi]
    t = torch.tensor([20.0, 24.9, 25.0, 31.0, 39.9, 40.0], dtype=F64)
    b, Lb = Lz.causal_bin_losses(t, torch.arange(6, dtype=F64), 4, 40.0, 20.0)
    assert b.tolist() == [0, 0, 1, 2, 3, 3]
    assert Lz.causal_bin_losses(t - 20.0, torch.ones(6, dtype=F64), 4, 20.0)[0].tolist() == [0, 0, 1, 2, 3, 3]
    # the time input spans [-1, 1] over the window
    m = RTNet(_hard().model, ph, dtype=F64)
    assert float(m.lo[0]) == 20.0 and float(m.hi[0]) == 40.0
    Xb = torch.tensor([[20.0, 1.0, 1.0], [40.0, 1.0, 1.0]], dtype=F64)
    assert m._features(Xb, Xb[:, 2:3])[0][:, 0].tolist() == [-1.0, 1.0]
    # t_min = 0 gives the plain formulas
    u = S._lhs(100, 3, 0, "pde", 1)
    assert torch.equal(S.interior(ph0, 100, 0, 1, F64, "cpu"), torch.tensor(u * np.array([20.0, ph0.Lx, ph0.Ly])))
    u2 = S._lhs(100, 3, 0, "pde", 2)
    ref = u2 * np.array([20.0, ph0.Lx, ph0.Ly])
    ref[:, 0] = 20.0 * u2[:, 0] ** 1.5
    assert torch.equal(S.interior(ph0, 100, 0, 2, F64, "cpu", t_power=1.5), torch.tensor(ref))
    assert bool((S.initial(ph0, 50, 0, F64, "cpu")[:, 0] == 0.0).all())
    ub = S._lhs(30, 2, 0, "bc", 0)
    assert torch.equal(S.boundary(ph0, 30, 0, F64, "cpu")["wall0"][:, 0:1], torch.tensor(ub[:, 0:1] * 20.0))


def test_window_trainer_draws_around_the_start_interface():
    """In window 1, the t = 2 slice and the band share of the draws lie around the start interface, not around eta0.
    After the warm-up, the 'net' band follows the network of the window."""
    base = _hard(**{"model.out_init": 1.0, "train.pde_band_warm": 2, "train.epochs": 6})
    edges = [0.0, 2.0, 4.0]
    w0 = _models(base, edges)[0]
    with torch.no_grad():
        w0.psi_out.weight.zero_()  # with N5 = 1, the interface at t = 2 lies lambda0 phi(2)^2 = 9 Delta above eta0
        w0.psi_out.bias.fill_(1.0)
    assert abs(base.physics.lambda0 * (1.0 - math.exp(-1.0)) ** 2 / base.physics.delta - 9.1) < 0.1
    cfg = C.window_configs(base, edges)[1]
    tc, d = cfg.train, base.physics.delta
    dd = _tmp()
    try:
        tr = Trainer(cfg, run_dir=dd, verbose=False, start=w0)
        assert tr.chained and tr.model.start is w0
        psi_s = lambda P: w0.level_set(torch.cat([torch.full_like(P[:, :1], 2.0), P[:, 1:]], 1)).ravel()
        eta_d = lambda P: ((P[:, 1:2] - base.physics.eta(P[:, 2:3])).abs() / d).ravel()
        n_ic, nb_ic = tc.n_ic, int(round(tc.ic_band_frac * tc.n_ic))
        X_ic = tr.X_ic
        assert bool((X_ic[:, 0] == 2.0).all()) and X_ic.shape == (n_ic, 3)
        with torch.no_grad():
            assert float(psi_s(X_ic[n_ic - nb_ic:]).abs().max()) <= tc.ic_band_width * d
            assert float((eta_d(X_ic[n_ic - nb_ic:]) <= tc.ic_band_width).double().mean()) < 0.05  # not around eta0
        X_ref = S.initial(tr.phys, n_ic, tc.seed, F64, "cpu", band_frac=tc.ic_band_frac, band_width=tc.ic_band_width)
        assert torch.equal(X_ic[:n_ic - nb_ic], X_ref[:n_ic - nb_ic])  # the uniform share is unchanged
        for e in (0, 1):  # the start band, by LHS at epoch 0 and by RAD at epoch 1
            X = tr._draw_pde(e)
            assert 2.0 <= float(X[:, 0].min()) and float(X[:, 0].max()) <= 4.0
        X0 = tr._draw_pde(0)
        nb = int(round(tc.pde_band_frac * tc.n_pde))
        with torch.no_grad():
            assert float(psi_s(X0[:nb]).abs().max()) <= tc.pde_band_width * d
        assert torch.equal(X0[nb:], S.interior(tr.phys, tc.n_pde, tc.seed, 0, F64, "cpu", band_frac=tc.pde_band_frac,
                                               band_width=tc.pde_band_width, t_power=tc.pde_t_power)[nb:])
        assert torch.equal(tr._draw_pde(0), X0)  # reproducible
        # the RAD pool holds the start band too
        seen, rad_select = [], S.rad_select

        def spy(c, s, *a):
            seen.append(c)
            return rad_select(c, s, *a)

        S.rad_select = spy
        try:
            tr._draw_pde(1)
        finally:
            S.rad_select = rad_select
        cand = seen[0]
        nbp = int(round(tc.pde_band_frac * cand.shape[0]))
        assert cand.shape[0] == tc.rad_pool * tc.n_pde and 2.0 <= float(cand[:, 0].min()) <= float(cand[:, 0].max()) <= 4.0
        with torch.no_grad():
            assert float(psi_s(cand[:nbp]).abs().max()) <= tc.pde_band_width * d
        # after the warm-up, the band share lies in the layer of the window (LHS draws keep the band rows first)
        X2 = tr._points_for_epoch(0)
        for e in (1, 2):
            X2 = tr._points_for_epoch(e)
        assert tr._follows_net(2) and tr.band_net > 0.9
        lhs = Trainer(override(cfg, **{"train.sampler": "lhs"}), run_dir=dd / "lhs", verbose=False, start=w0)
        Xl = lhs._draw_pde(2)
        assert lhs.band_net > 0.9 and 2.0 <= float(Xl[:, 0].min()) <= float(Xl[:, 0].max()) <= 4.0
        with torch.no_grad():
            Y = lhs.model.mass_fraction(Xl[:nb]).ravel()
        lo, hi = S.NET_BAND_Y
        assert float(((Y > lo) & (Y < hi)).double().mean()) >= lhs.band_net - 1e-12
        # the IC term is 0, and the t = 2 slice enters the PDE loss
        Ls, parts = tr.losses(X2)
        assert float(Ls[1]) == 0.0 and all(float(v) == 0.0 for v in parts["ic"].values())
        assert "t0_mom_x" in parts["info"] and parts["info"]["t0_mom_x"] > 0
        # window 0 keeps the band around eta0
        tr0 = Trainer(C.window_configs(base, edges)[0], run_dir=dd / "w0", verbose=False)
        assert not tr0.chained
        assert torch.equal(tr0.X_ic, S.initial(tr0.phys, n_ic, tc.seed, F64, "cpu", band_frac=tc.ic_band_frac,
                                               band_width=tc.ic_band_width))
    finally:
        shutil.rmtree(dd, ignore_errors=True)


# ---- the chain driver ----
def test_one_window_chain_is_the_single_training():
    """A chain of one window equals the training of a single network bit for bit: weights, logs, and evaluation."""
    base = _hard(**{"physics.t_max": 3.0, "train.epochs": 5, "train.pde_band_warm": 2})
    d = _tmp()
    try:
        single = Trainer(base, run_dir=d / "single", verbose=False).fit()
        res = C.train_chain(base, [0.0, 3.0], d / "chain", verbose=False)
        w = d / "chain" / "w00"
        assert res["complete"] and res["windows"] == [w]
        a = torch.load(d / "single" / "model_final.pt", weights_only=True)
        b = torch.load(w / "model_final.pt", weights_only=True)
        assert sorted(a) == sorted(b) and all(torch.equal(a[k], b[k]) for k in a)
        assert _log_rows(d / "single" / "log.csv") == _log_rows(w / "log.csv")
        sa, sb = (json.loads((p / "summary.json").read_text()) for p in (d / "single", w))
        assert sa["final"] == sb["final"] and sa["epochs"] == sb["epochs"] == 5 and sa["n_params"] == sb["n_params"]
        cw = RunCfg.load(w / "config.json")
        assert cw.to_dict() == {**base.to_dict(), "name": cw.name} and cw.name == base.name + "_w00"
        o1, i1 = evaluate_run(d / "single", n_pts=35, snapshot_dt=1.5, residual_times=(0.0, 1.5, 3.0))
        o2, i2 = C.evaluate_chain(d / "chain", n_pts=35, snapshot_dt=1.5, residual_times=(0.0, 1.5, 3.0))
        assert sorted(o1) == sorted(o2)
        for k in o1:
            assert np.array_equal(np.asarray(o1[k]), np.asarray(o2[k]), equal_nan=True), k
        assert json.dumps(i1, sort_keys=True) == json.dumps(i2, sort_keys=True)
        z1, z2 = np.load(d / "single" / "eval.npz"), np.load(d / "chain" / "eval.npz")
        assert sorted(z1.files) == sorted(z2.files)
        assert json.loads((d / "chain" / "eval.json").read_text()).keys() == i1.keys()
        assert float(_params(single.model).abs().max()) > 0
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_two_window_chain_resume_eval_and_guards():
    """A chain stopped in window 1 and continued equals the uninterrupted one, and a finished chain is not trained
    again. The chain folder evaluates like a run folder. Other windows and a changed start are refused."""
    base = _hard(**{"train.epochs": 6, "train.pde_band_warm": 2})
    edges = [0.0, 2.0, 4.0]
    d = _tmp()
    try:
        full = C.train_chain(base, edges, d / "full", verbose=False)
        part = C.train_chain(base, edges, d / "part", verbose=False, stop_epoch=(1, 3))
        assert full["complete"] and not part["complete"] and part["stopped"] == (1, 3)
        assert not (d / "part" / "w01" / "model_final.pt").exists() and (d / "part" / "w01" / "ckpt.pt").exists()
        again = C.train_chain(base, edges, d / "part", verbose=False)
        assert again["complete"]
        for k in (0, 1):
            wa, wb = d / "full" / C.window_name(k), d / "part" / C.window_name(k)
            a = torch.load(wa / "model_final.pt", weights_only=True)
            b = torch.load(wb / "model_final.pt", weights_only=True)
            assert all(torch.equal(a[n], b[n]) for n in a), k
            assert _log_rows(wa / "log.csv") == _log_rows(wb / "log.csv"), k
            assert json.loads((wa / "start.json").read_text()) == json.loads((wb / "start.json").read_text()) if k else True
        rows = _log_rows(d / "full" / "log.csv")
        assert len(rows) == 13 and rows[0][-1] == "window" and [r[0] for r in rows[1:]] == [str(e) for e in range(12)]
        s = json.loads((d / "full" / "summary.json").read_text())
        assert s["windows"] == edges and s["epochs"] == 12 and len(s["per_window"]) == 2
        cfg = RunCfg.load(d / "full" / "config.json")
        assert cfg.physics.t_min == 0.0 and cfg.physics.t_max == 4.0 and cfg.train.epochs == 12
        w1 = RunCfg.load(d / "full" / "w01" / "config.json")
        assert (w1.physics.t_min, w1.physics.t_max, w1.model.scalar_phi_power, w1.train.epochs) == (2.0, 4.0, 1.0, 6)
        # a finished chain is skipped
        mt = {p: p.stat().st_mtime_ns for p in (d / "full").rglob("model_final.pt")}
        C.train_chain(base, edges, d / "full", verbose=False)
        assert all(p.stat().st_mtime_ns == t for p, t in mt.items())
        # load_chain evaluates each row with the window of that time (t_k belongs to window k)
        ch = C.load_chain(d / "full")
        assert ch.src == "chain: w00 final, w01 final" and ch.cfg.physics.t_max == 4.0 and len(ch.windows) == 2
        assert ch.window_index(torch.tensor([0.0, 1.9, 2.0, 3.0, 4.0, 5.0], dtype=F64)).tolist() == [0, 0, 1, 1, 1, 1]
        X = _rand_pts(200, cfg.physics, 0.0, 4.0, seed=4)
        X[:20, 0] = 2.0
        Xg = X.clone().requires_grad_(True)
        q = ch.primitives(Xg)
        with torch.no_grad():
            for i, m in ((0, ch.windows[0]), (1, ch.windows[1])):
                rows_k = (X[:, 0] >= 2.0) if i else (X[:, 0] < 2.0)
                for a, b in zip(q, m.primitives(X[rows_k])):
                    assert torch.allclose(a[rows_k].detach(), b, rtol=1e-13, atol=1e-15)
        g = torch.autograd.grad(q[1].sum(), Xg)[0]
        assert g.shape == X.shape and float(g[:, 1:].abs().max()) > 0
        # eval.npz has the format of a single network
        _, info = C.evaluate_chain(d / "full", n_pts=35, snapshot_dt=2.0, residual_times=(0.0, 2.0, 4.0))
        # python -m rtpinn eval gives the same numbers (of the default residual times, only t = 0 lies in the chain)
        main(["eval", "--run", str(d / "full"), "--npts", "35", "--snapshot-dt", "2"])
        ej = json.loads((d / "full" / "eval.json").read_text())
        drop = lambda i: json.dumps({k: v for k, v in i.items() if k != "residual_rms"}, sort_keys=True)
        assert drop(ej) == drop(info) and sorted(ej["residual_rms"]) == ["0.0"]
        assert json.dumps(ej["residual_rms"]["0.0"], sort_keys=True) == json.dumps(info["residual_rms"]["0.0"],
                                                                                  sort_keys=True)
        single = override(base, **{"physics.t_max": 4.0, "train.epochs": 1})
        Trainer(single, run_dir=d / "single", verbose=False).fit()
        _, i1 = evaluate_run(d / "single", n_pts=35, snapshot_dt=2.0, residual_times=(0.0, 2.0, 4.0))
        # the folder of a single network is refused before anything in it is overwritten
        files = lambda p: {f.name: f.read_bytes() for f in p.iterdir() if f.is_file()}
        before = files(d / "single")
        _raises(lambda: C.train_chain(base, edges, d / "single", verbose=False), ValueError, "not a chain")
        assert files(d / "single") == before and not (d / "single" / "chain.json").exists()
        assert isinstance(load_model(d / "single")[1], RTNet)
        z1, z2 = np.load(d / "single" / "eval.npz"), np.load(d / "full" / "eval.npz")
        assert sorted(z1.files) == sorted(z2.files)
        for k in z1.files:
            assert z1[k].shape == z2[k].shape and z1[k].dtype == z2[k].dtype, k
        assert sorted(info) == sorted(i1) and info["t_end"] == 4.0
        assert info["ic_errors"]["u_max"] == 0.0 and info["ic_errors"]["p_rel"] < 1e-12
        assert sorted(info["residual_rms"]) == sorted(i1["residual_rms"]) == ["0.0", "2.0", "4.0"]
        # scripts/growth_probe.py reads both kinds of folders
        import importlib.util
        spec = importlib.util.spec_from_file_location("growth_probe", ROOT / "scripts" / "growth_probe.py")
        gp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gp)
        cfg_p, model_p, src = gp.load(d / "full")
        assert isinstance(model_p, C.ChainModel) and src == ch.src and cfg_p.physics.t_max == 4.0
        o = gp.probe(d / "full", n=35, times=[1.0, 2.0, 3.0, 4.0], accel=False)
        assert list(o["t"]) == [0.0, 1.0, 2.0, 3.0, 4.0] and np.isfinite(o["score"]["score"])
        cfg_s, model_s, src_s = gp.load(d / "single")
        assert src_s == "final" and isinstance(model_s, RTNet) and cfg_s.physics.t_max == 4.0
        # refused: other windows, another configuration, and a changed start under a trained window
        _raises(lambda: C.train_chain(base, [0.0, 2.0, 5.0], d / "full", verbose=False), ValueError, "another --out")
        text = (d / "full" / "config.json").read_text()
        _raises(lambda: C.train_chain(override(base, **{"train.lr": 2e-3}), edges, d / "full", verbose=False),
                RuntimeError, "another configuration (train.lr)")
        _raises(lambda: C.train_chain(base, edges, d / "full", later={"train.lr": 2e-3}, verbose=False), RuntimeError,
                "w01 was trained with another configuration (train.lr)")
        assert (d / "full" / "config.json").read_text() == text
        w0 = d / "full" / "w00" / "model_final.pt"
        state = torch.load(w0, weights_only=True)
        state["out.bias"] = state["out.bias"] + 1e-3
        torch.save(state, w0)
        _raises(lambda: C.train_chain(base, edges, d / "full", verbose=False), RuntimeError, "another state of w00")
        assert len(C.load_chain(d / "full").windows) == 1  # the chain ends before the stale window
        # a window folder alone cannot be loaded (it needs the window before)
        _raises(lambda: load_model(d / "full" / "w01"), ValueError, "load_chain")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_a_window_stopped_by_its_wall_budget_stays_done():
    """A window stopped by its wall budget counts as done, so the start of the next window never changes."""
    base = _hard(**{"train.epochs": 6, "train.pde_band_warm": 2})
    edges = [0.0, 2.0, 4.0]
    d = _tmp()
    try:
        res = C.train_chain(base, edges, d, verbose=False, max_wall_per_window=1e-9, stop_epoch=(1, 0))
        assert not res["complete"] and res["stopped"] == (1, 0)
        w0, w1 = d / "w00", d / "w01"
        done = json.loads((w0 / "done.json").read_text())
        assert (done["epochs"], done["of_epochs"], done["lbfgs_iters"]) == (1, 6, 0)
        assert json.loads((w0 / "summary.json").read_text())["epochs"] == 1
        final0, start1 = (w0 / "model_final.pt").read_bytes(), (w1 / "start.json").read_text()
        res = C.train_chain(base, edges, d, verbose=False)  # without a budget
        assert res["complete"]
        assert (w0 / "model_final.pt").read_bytes() == final0 and (w1 / "start.json").read_text() == start1
        assert json.loads((w0 / "summary.json").read_text())["epochs"] == 1
        assert json.loads((w1 / "summary.json").read_text())["epochs"] == 6 and not (w1 / "done.json").exists()
        ch = C.load_chain(d)
        assert len(ch.windows) == 2 and ch.src == "chain: w00 final, w01 final"
        s = json.loads((d / "summary.json").read_text())
        assert [p["epochs"] for p in s["per_window"]] == [1, 6] and s["epochs"] == 7
        rows = _log_rows(d / "log.csv")
        assert [r[0] for r in rows[1:]] == [str(e) for e in range(7)]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_windows_that_cannot_follow_are_refused_before_training():
    """Overrides that change the embedding, network, physics, or dtype of later windows are refused before anything is
    written. Overrides of the learning rate or of the map settings pass."""
    base = _hard(**{"train.epochs": 2})
    edges = [0.0, 2.0, 4.0]
    d = _tmp()
    try:
        cases = (({"model.fourier_scales": [8.0, 2.0, 2.0]}, "embeddings differ (model.fourier_scales)"),
                 ({"model.width": 64}, "networks differ"), ({"model.iface_features": "ic"}, "networks differ"),
                 ({"physics.wall_bc": "noslip"}, "other physics: wall_bc"),
                 ({"train.dtype": "float32"}, "train.dtype must be the same"))
        for i, (lat, words) in enumerate(cases):
            assert all(isinstance(check_options(c), list) for c in C.window_configs(base, edges, later=lat))
            _raises(lambda: C.train_chain(base, edges, d / str(i), later=lat, verbose=False), ValueError, words)
            assert not (d / str(i)).exists(), lat
        C.check_chain(C.window_configs(base, edges, later={"train.lr": 5e-4, "model.ic_tau": 1.0, "model.out_init": 0.5,
                                                           "model.fourier_scales": [2, 2, 2]}))
        c0, c1 = C.window_configs(base, edges, later={"model.fourier_scales": [8.0, 2.0, 2.0]})
        prev = RTNet(c0.model, c0.physics, dtype=F64)
        m = RTNet(c1.model, c1.physics, dtype=F64)
        m.set_start(prev)
        B = m.B.clone()
        _raises(lambda: C.warm_start(m, prev, 0.0), ValueError, "model.fourier_scales")
        assert torch.equal(m.B, B)
        m32 = RTNet(C.window_configs(base, edges)[1].model, c1.physics, dtype=torch.float32)
        _raises(lambda: m32.set_start(prev), ValueError, "dtype")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_chain_command_line_and_window_configs():
    """The options of `python -m rtpinn chain`, and the window configurations built from them."""
    argv = ["chain", "--preset", "enhanced", "--scale", "local", "--threads", "3", "--windows", "0,20,40,60,80,100",
            "--epochs-per-window", "1000", "--eval", "--npts", "140", "--max-wall-per-window", "3600", "--set", *HARD_SET,
            "--later-set", "train.lr=5e-4"]
    _raises(lambda: build_parser().parse_args(argv), SystemExit)  # --out is required
    args = build_parser().parse_args(argv + ["--out", "results/growth/nl05_chain"])
    assert args.func.__name__ == "cmd_chain" and args.windows == "0,20,40,60,80,100" and args.epochs_per_window == 1000
    assert args.eval and args.npts == 140 and args.max_wall_per_window == 3600.0 and args.device == "auto"
    assert args.out == "results/growth/nl05_chain"
    cfg = _cfg(args)
    ref = _hard("local")
    ref.train.threads = 3
    assert cfg.to_dict() == ref.to_dict()
    edges = C.parse_windows(args.windows)
    assert edges == [0.0, 20.0, 40.0, 60.0, 80.0, 100.0]
    ws = C.window_configs(cfg, edges, args.epochs_per_window, {"train.lr": 5e-4})
    for k, w in enumerate(ws):
        assert (w.physics.t_min, w.physics.t_max) == (edges[k], edges[k + 1]) and w.train.epochs == 1000
        assert w.model.scalar_phi_power == (2 if k == 0 else 1.0) and w.train.lr == (1e-3 if k == 0 else 5e-4)
        assert w.name == f"enhanced_local_w{k:02d}" and check_options(w) == []
        rest = lambda c: {g: {kk: v for kk, v in dd.items() if kk not in ("t_min", "t_max", "epochs", "scalar_phi_power",
                                                                           "lr", "name")}
                          for g, dd in c.to_dict().items() if isinstance(dd, dict)}
        assert rest(w) == rest(cfg)
    w0 = C.window_configs(cfg, edges)[0]
    assert w0.to_dict() == {**override(cfg, **{"physics.t_max": 20.0}).to_dict(), "name": w0.name}
    assert [w.train.epochs for w in C.window_configs(cfg, edges, 1000, {"train.epochs": 500})] == [1000] + [500] * 4
    assert [w.model.scalar_phi_power for w in C.window_configs(cfg, edges, later={"model.scalar_phi_power": 2})] == [2] * 5
    _raises(lambda: C.window_configs(cfg, edges, later={"physics.t_max": 50.0}), ValueError, "window edges")
    for bad in ("0", "1,2", "0,2,2", "0,3,2", "0,nan", "-1,0,2"):
        _raises(lambda: C.parse_windows(bad), ValueError)
    _raises(lambda: C.window_configs(override(cfg, **{"physics.t_min": 1.0}), edges), ValueError)


def test_window_options():
    """Settings that a chain window refuses, and the checks on the start of a window."""
    win = C.window_configs(_hard("local"), [0.0, 20.0, 40.0])[1]
    assert check_options(win) == []
    for bad in ({"physics.t_min": 40.0}, {"physics.t_min": 50.0}, {"physics.t_min": -1.0},
                {"physics.t_min": float("nan")}, {"model.ansatz": "soft", "model.iface_features": "none"},
                {"train.horizon": [[0, 30], [0.5, 40]]}, {"train.causal": True, "train.causal_eps_rel": 0.08}):
        _raises(lambda: check_options(override(win, **bad)), ValueError)
    assert check_options(override(win, **{"train.causal": True, "train.causal_eps": 2.0})) == []
    w = check_options(override(win, **{"model.scalar_phi_power": 2}))
    assert len(w) == 1 and "t_min" in w[0] and "q = 1" in w[0], w
    d = _tmp()
    try:
        _raises(lambda: Trainer(win, run_dir=d, verbose=False), ValueError, "rtpinn.chain")
        prev = RTNet(C.window_configs(_hard(), [0.0, 20.0, 40.0])[0].model, Physics(modes=A05, t_max=20.0,
                                                                                     wall_bc="nopenetration"))
        m0 = RTNet(_hard().model, Physics(modes=A05, t_max=20.0, wall_bc="nopenetration"))
        _raises(lambda: m0.set_start(prev), ValueError, "t_min > 0")
        m1 = RTNet(win.model, win.physics)
        _raises(lambda: m1.set_start(RTNet(_hard().model, Physics(modes=A05, t_max=10.0, wall_bc="nopenetration"))),
                ValueError, "ends at")
        _raises(lambda: m1.set_start(RTNet(_hard().model, Physics(modes=[[4, 0.3, 0.0]], t_max=20.0,
                                                                   wall_bc="nopenetration"))), ValueError, "modes")
        _raises(lambda: m1.primitives(torch.tensor([[25.0, 1.0, 1.0]])), RuntimeError, "previous window")
        m1.set_start(prev)
        with torch.no_grad():
            assert all(torch.isfinite(q).all() for q in m1.primitives(torch.tensor([[25.0, 1.0, 1.0]])))
        assert not any(p.requires_grad for p in prev.parameters())
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- per-equation weights ----
def test_eq_weights_in_the_pde_loss_slice_causal_bins_and_rad():
    """eq_weights weighs the residuals of the loss, the t = 0 slice, the causal bins, the frozen loss, and RAD."""
    cfg = override(preset("enhanced", "smoke"), **{"train.causal": True, "train.causal_eps": 2.0,
                                                   "train.pde_t0_weight": 1.0, "train.pde_t0_points": 64})
    w = [1.0, 2.0, 0.5, 0.0, 10.0]
    d = _tmp()
    try:
        trs = {name: Trainer(override(cfg, **{"train.eq_weights": ew}), run_dir=d / name, verbose=False)
               for name, ew in (("none", None), ("ones", [1, 1, 1, 1, 1]), ("w", w))}
        X = trs["none"]._points_for_epoch(0)
        out = {}
        for name, tr in trs.items():
            tr.model.zero_grad()
            Ls, parts = tr.losses(X)
            Ls[0].backward()
            out[name] = (Ls, parts, torch.cat([p.grad.flatten() for p in tr.model.parameters()]))
        # five ones equal the default bit for bit
        assert float(out["ones"][0][0]) == float(out["none"][0][0]) and torch.equal(out["ones"][2], out["none"][2])
        assert out["ones"][1]["pde"] == out["none"][1]["pde"] and out["ones"][1]["info"] == out["none"][1]["info"]
        # the logged parts are unweighted (the three networks are the same)
        assert out["w"][1]["pde"] == out["none"][1]["pde"]
        # without causal weights, L = sum_k w_k parts_k
        m, ph = trs["w"].model, trs["w"].phys
        L, parts, sq, _ = Lz.pde_loss(m, ph, X, True, eq_weights=w)
        assert abs(float(L) / sum(wk * float(parts[k]) for wk, k in zip(w, Lz.EQUATIONS)) - 1.0) < 1e-12
        _, r = Lz.pde_residuals(m, ph, X, True)
        assert torch.allclose(sq, sum(wk * r[k].detach() ** 2 for wk, k in zip(w, Lz.EQUATIONS)), rtol=1e-13, atol=0)
        assert float(sq.min()) >= 0 and torch.equal(Lz.squared_residual(r), sum(v ** 2 for v in r.values()))
        # the t = 0 slice and the causal bins take the weighted residual
        tr = trs["w"]
        Xs = tr.X_ic[tr.X_ic.shape[0] - 64:]
        L0 = Lz.pde_loss(m, ph, Xs, True, eq_weights=w)[0]
        causal = {"eps": 2.0, "bins": tr.cfg.train.causal_bins, "t_hi": tr.t_hi(0), "t_lo": 0.0}
        Lc = Lz.pde_loss(m, ph, X, True, causal, eq_weights=w)[0]
        assert abs(float(out["w"][0][0]) / float(Lc + L0) - 1.0) < 1e-12
        b, Lb = Lz.causal_bin_losses(X[:, 0], sq[:, 0], causal["bins"], causal["t_hi"])
        wts = Lz.causal_weights(Lb, 2.0)
        assert abs(float((wts * Lb).mean()) / float(Lc) - 1.0) < 1e-12
        # and so does the frozen loss
        Lf = Lz.frozen_loss(ph, X, True)
        Lfw = Lz.frozen_loss(ph, X, True, eq_weights=w)
        _, rf = Lz.pde_residuals(Lz._FrozenState(ph), ph, X, True)
        assert abs(Lfw / sum(wk * float((rf[k].detach() ** 2).mean()) for wk, k in zip(w, Lz.EQUATIONS)) - 1.0) < 1e-12
        assert Lfw != Lf and Lz.frozen_loss(ph, X, True, eq_weights=[1] * 5) == Lf
        # RAD selects by the weighted residual
        seen, rad_select = [], S.rad_select

        def spy(cand, s, *a):
            seen.append((cand, s))
            return rad_select(cand, s, *a)

        S.rad_select = spy
        try:
            trs["w"]._draw_pde(3)
            trs["none"]._draw_pde(3)
        finally:
            S.rad_select = rad_select
        (cw, sw), (cn, sn) = seen
        assert torch.equal(cw, cn)
        _, rp = Lz.pde_residuals(trs["w"].model, ph, cw[:256], True)
        assert torch.allclose(sw[:256], sum(wk * rp[k].detach() ** 2 for wk, k in zip(w, Lz.EQUATIONS)), rtol=1e-12,
                              atol=0)
        assert not torch.equal(sw, sn)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_eq_weights_options_and_the_inverse_problem():
    ok = preset("enhanced", "smoke")
    for good in (None, [1, 1, 1, 1, 1], [0.5, 1, 2, 2, 4.0], (1, 0, 0, 0, 0)):
        assert check_options(override(ok, **{"train.eq_weights": good})) == [], good
    for bad in ([1, 1, 1, 1], [1] * 6, [1, 1, 1, 1, -1], [1, 1, 1, 1, float("nan")], [1, 1, 1, 1, float("inf")],
                [0, 0, 0, 0, 0], "1,1,1,1,1", [1, 1, 1, 1, "2"], [True, 1, 1, 1, 1], 1.0):
        _raises(lambda: check_options(override(ok, **{"train.eq_weights": bad})), ValueError)
    # from the command line
    args = build_parser().parse_args(["train", "--preset", "enhanced", "--scale", "smoke", "--set",
                                      "train.eq_weights=[1,1,1,1,4]"])
    assert _cfg(args).train.eq_weights == [1, 1, 1, 1, 4]
    # InverseTrainer computes its own losses, so it refuses eq_weights
    d = _tmp()
    try:
        inv = override(preset("enhanced", "smoke"), **{"physics.t_max": 20.0})
        twin = d / "twin"
        t = Trainer(inv, run_dir=twin, verbose=False)
        t.cfg.save(twin / "config.json")
        torch.save(t.model.state_dict(), twin / "model_final.pt")
        icfg = InverseCfg(truth="twin", truth_path=str(twin), obs_times=[5.0, 10.0], n_data=64)
        _raises(lambda: InverseTrainer(override(inv, **{"train.eq_weights": [1, 1, 1, 1, 2]}), icfg, run_dir=d / "inv",
                                       verbose=False), ValueError, "eq_weights")
        InverseTrainer(inv, icfg, run_dir=d / "inv", verbose=False)
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- defaults ----
def test_configurations_without_t_min_and_eq_weights():
    """Configurations and checkpoints without t_min and eq_weights load with the defaults 0 and None."""
    assert Physics().t_min == 0.0 and TrainCfg().eq_weights is None
    for name in PRESETS:
        c = preset(name, "smoke")
        assert c.physics.t_min == 0.0 and c.train.eq_weights is None, name
    d = preset("enhanced", "smoke").to_dict()
    del d["physics"]["t_min"], d["train"]["eq_weights"]
    assert RunCfg.from_dict(d).to_dict() == preset("enhanced", "smoke").to_dict()
    dd = _tmp()
    try:
        cfg = override(preset("enhanced", "smoke"), **{"train.epochs": 4})
        Trainer(cfg, run_dir=dd, verbose=False).fit(stop_epoch=2)
        st = torch.load(dd / "ckpt.pt", weights_only=False)
        del st["config"]["physics"]["t_min"], st["config"]["train"]["eq_weights"]
        torch.save(st, dd / "ckpt.pt")
        tr = Trainer(cfg, run_dir=dd, verbose=False)
        assert tr.load() and tr.epoch == 2 and not tr.chained
        m = tr.model
        assert m.start is None and float(m.lo[0]) == 0.0 and m.t_min == 0.0
        with torch.no_grad():
            assert all(torch.isfinite(q).all() for q in m.primitives(tr.X_ic))
    finally:
        shutil.rmtree(dd, ignore_errors=True)
