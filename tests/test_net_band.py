"""Tests for the 'net' interface band (train.pde_band), the 'psi' features (model.iface_features), and the time factor
phi^q of the hard map (model.scalar_phi_power).
"""
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from rtpinn import diagnostics as D
from rtpinn import losses as Lz
from rtpinn import sampling as S
from rtpinn.__main__ import _cfg, build_parser
from rtpinn.config import ModelCfg, override, preset
from rtpinn.inverse import InverseCfg, InverseTrainer
from rtpinn.model import RTNet
from rtpinn.optim import lr_restarts
from rtpinn.physics import Physics
from rtpinn.train import Trainer, check_options, horizon_t_hi, load_model

F64 = torch.float64
# the hard map with a growing horizon, learning-rate restarts, and causal weights, for the single mode up to t = 100
SETTINGS = {"physics.wall_bc": "nopenetration", "train.epochs": 4000, "train.ckpt_every": 250,
         "train.lr_schedule": "cosine", "train.lr_warmup": 50, "train.pde_band": "net", "train.pde_band_frac": 0.5,
         "train.pde_band_width": 4, "train.pde_t_power": 1.5, "train.pde_t0_weight": 1, "train.pde_t0_points": 2048,
         "model.p_background": "mean", "model.pressure_scale": 0.05, "model.temp_scale": 0.05,
         "model.iface_features": "psi", "model.periodic_modes": 8, "model.ansatz": "hard_ic", "model.out_init": 0,
         "model.ic_tau": 2, "model.hard_p0": True, "model.scalar_phi_power": 2, "train.weighting": "fixed",
         "train.w_stage1": [1, 1, 0], "train.ic_Y_loss": "mse",
         "train.horizon": [[0, 5], [0.08, 10], [0.16, 20], [0.28, 35], [0.42, 50], [0.6, 75], [0.8, 100]],
         "train.lr_restart": True, "train.lr_restart_decay": 0.8, "train.causal": True, "train.causal_eps_rel": 0.08,
         "train.causal_bins": 16, "train.rad_causal": True}
# the same settings as arguments of --set
SETTINGS_ARGS = ['physics.wall_bc="nopenetration"', "train.epochs=4000", "train.ckpt_every=250",
             'train.lr_schedule="cosine"', "train.lr_warmup=50", 'train.pde_band="net"', "train.pde_band_frac=0.5",
             "train.pde_band_width=4", "train.pde_t_power=1.5", "train.pde_t0_weight=1", "train.pde_t0_points=2048",
             'model.p_background="mean"', "model.pressure_scale=0.05", "model.temp_scale=0.05",
             'model.iface_features="psi"', "model.periodic_modes=8", 'model.ansatz="hard_ic"', "model.out_init=0",
             "model.ic_tau=2", "model.hard_p0=True", "model.scalar_phi_power=2", 'train.weighting="fixed"',
             "train.w_stage1=[1,1,0]", 'train.ic_Y_loss="mse"',
             "train.horizon=[[0,5],[0.08,10],[0.16,20],[0.28,35],[0.42,50],[0.6,75],[0.8,100]]",
             "train.lr_restart=True", "train.lr_restart_decay=0.8", "train.causal=True", "train.causal_eps_rel=0.08",
             "train.causal_bins=16", "train.rad_causal=True"]


def _tmp():
    return Path(tempfile.mkdtemp(prefix="rtpinn_test_"))


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


def _settings(scale="smoke", **extra):
    """Preset 'enhanced' with the settings SETTINGS. The smoke scale keeps the preset's epochs and checkpoints."""
    sets = {k: v for k, v in SETTINGS.items() if scale == "local" or k not in ("train.epochs", "train.ckpt_every")}
    return override(preset("enhanced", scale), **sets, **extra)


def _short(cfg, **extra):
    """A short schedule of 24 epochs."""
    return override(cfg, **{"train.epochs": 24, "train.ckpt_every": 12, "train.log_every": 6, "train.resample_every": 5,
                            "train.gradnorm_every": 4, "train.switch_epoch": 10, "train.lr_step": 7, **extra})


def _rand_pts(n, phys, t_hi, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, generator=g, dtype=F64) * torch.tensor([t_hi, phys.Lx, phys.Ly], dtype=F64)


def _in_layer(Y):
    lo, hi = S.NET_BAND_Y
    return (Y > lo) & (Y < hi)


def _time_bins(t, t_hi, p):
    """Points per time bin of sampling.net_band (bins of equal probability under t = t_hi u^p)."""
    edges = t_hi * (np.arange(S.NET_BAND_BINS + 1) / S.NET_BAND_BINS) ** p
    b = np.clip(np.searchsorted(edges, np.asarray(t, dtype=float), side="right") - 1, 0, S.NET_BAND_BINS - 1)
    return np.bincount(b, minlength=S.NET_BAND_BINS)


# ---- an analytic layer ----
class _Layer:
    """Y_h = sigmoid((x - X0) / w) of a layer that moves with time, X0 = Lx/2 + c t cos(4 y). Records the calls."""

    def __init__(self, phys, c=0.02, w=0.1, t_from=None, t_to=None):
        self.phys, self.c, self.w, self.t_from, self.t_to, self.calls = phys, c, w, t_from, t_to, []

    def __call__(self, P):
        assert not torch.is_grad_enabled()
        self.calls.append(P.shape[0])
        t, x, y = P[:, 0:1], P[:, 1:2], P[:, 2:3]
        Y = torch.sigmoid((x - 0.5 * self.phys.Lx - self.c * t * torch.cos(4.0 * y)) / self.w)
        if self.t_from is not None:
            Y = torch.where(t >= self.t_from, Y, (x > 0.5 * self.phys.Lx).to(Y.dtype))  # no layer before t_from
        if self.t_to is not None:
            Y = torch.where(t < self.t_to, Y, (x > 0.5 * self.phys.Lx).to(Y.dtype))  # no layer after t_to
        return Y


# ---- the 'net' band ----
def test_net_band_moves_the_band_share_into_the_layer():
    phys = Physics(modes=[[4, 0.5, -math.pi / 2]], t_max=12.0)
    n, frac = 4000, 0.5
    nb = int(round(frac * n))
    for t_hi, p in ((None, 1.0), (6.0, 1.5), (12.0, 2.0)):
        th = phys.t_max if t_hi is None else t_hi
        X = S.interior(phys, n, 0, 3, F64, "cpu", t_hi=t_hi, band_frac=frac, band_width=4.0, t_power=p)
        lay = _Layer(phys)
        out, n_net = S.net_band(phys, lay, X, frac, 0, "netband", 3, t_hi=t_hi, t_power=p, pool=4, batch=5000)
        calls = list(lay.calls)
        assert out.shape == X.shape and out.dtype == X.dtype and n_net == nb
        assert torch.equal(out[nb:], X[nb:])  # the uniform share is unchanged
        with torch.no_grad():
            assert bool(_in_layer(lay(out[:nb])).all())  # every band point lies in the layer
            assert float(_in_layer(lay(X[:nb])).double().mean()) < 0.8  # the 'ic' band does not follow the layer
        # the band keeps the time distribution of the share that it replaces
        assert np.array_equal(_time_bins(out[:nb, 0], th, p), _time_bins(X[:nb, 0], th, p))
        assert float(out[:, 0].min()) >= 0.0 and float(out[:, 0].max()) <= th
        assert float(out[:, 1].min()) >= 0.0 and float(out[:, 1].max()) <= phys.Lx
        # 16000 candidates per pass in batches of 5000, and two passes fill the band
        assert len(calls) <= 2 * 4 and max(calls) <= 5000 and sum(calls) % 16000 == 0, calls
        # the points depend on the seed, the stream, and the epoch
        again, _ = S.net_band(phys, _Layer(phys), X, frac, 0, "netband", 3, t_hi=t_hi, t_power=p)
        assert torch.equal(again, out)
        for args in ((0, "netband", 4), (0, "netpool", 3), (1, "netband", 3)):
            other, _ = S.net_band(phys, _Layer(phys), X, frac, *args, t_hi=t_hi, t_power=p)
            assert not torch.equal(other[:nb], out[:nb]), args
    # float32 draws stay float32
    X32 = S.interior(phys, 1000, 0, 3, torch.float32, "cpu", band_frac=frac, band_width=4.0)
    out32, _ = S.net_band(phys, _Layer(phys), X32, frac, 0, "netband", 3)
    assert out32.dtype == torch.float32 and torch.equal(out32[500:], X32[500:])


def test_net_band_falls_back_and_tops_up_from_the_ic_band():
    phys = Physics(modes=[[4, 0.5, -math.pi / 2]], t_max=16.0)
    n, frac = 2000, 0.5
    nb = int(round(frac * n))
    X = S.interior(phys, n, 0, 5, F64, "cpu", band_frac=frac, band_width=4.0)
    # without a band share or a layer, the draw is returned unchanged
    lay = _Layer(phys, t_from=1e9)
    for fr in (0.0, frac):
        out, n_net = S.net_band(phys, lay, X, fr, 0, "netband", 5)
        assert out is X and n_net == 0
    assert len(lay.calls) == S.NET_BAND_PASSES
    # NaN counts as outside the layer
    out, n_net = S.net_band(phys, lambda P: torch.full((P.shape[0], 1), float("nan"), dtype=P.dtype), X, frac, 0,
                            "netband", 5)
    assert out is X and n_net == 0
    # a layer only after t = 12 gives a quarter of the band, and with less than half of it the draw stays unchanged
    out, n_net = S.net_band(phys, _Layer(phys, t_from=12.0), X, frac, 0, "netband", 5)
    assert out is X and n_net == 0
    # a layer only before t = 10 gives more than half, and the later time bins keep the 'ic' band of the draw
    lay = _Layer(phys, t_to=10.0)
    out, n_net = S.net_band(phys, lay, X, frac, 0, "netband", 5)
    tb = X[:nb, 0].numpy()
    late = tb >= 11.0  # time bins without a layer
    assert nb // 2 <= n_net < nb and n_net >= int((tb < 10.0).sum()), n_net
    assert torch.equal(out[:nb][torch.as_tensor(late)], X[:nb][torch.as_tensor(late)])
    with torch.no_grad():
        early = torch.as_tensor(tb < 10.0)
        assert bool(_in_layer(lay(out[:nb][early])).all())
        assert int(_in_layer(lay(out[:nb])).sum()) >= n_net
    assert np.array_equal(_time_bins(out[:nb, 0], 16.0, 1.0), _time_bins(X[:nb, 0], 16.0, 1.0))
    assert torch.equal(out[nb:], X[nb:])


def test_trainer_net_band_warm_up_rad_pool_and_logging():
    cfg = _short(_settings("smoke"), **{"train.pde_band_warm": 3})
    tc = cfg.train
    assert tc.sampler == "rad" and tc.rad_causal and tc.n_pde == 256
    d = _tmp()
    seen, rad_select = {}, S.rad_select

    def spy(cand, sq, *args):
        seen["cand"] = cand
        return rad_select(cand, sq, *args)

    try:
        tr = Trainer(cfg, run_dir=d / "net", verbose=False)
        ic = Trainer(override(cfg, **{"train.pde_band": "ic"}), run_dir=d / "ic", verbose=False)
        never = Trainer(override(cfg, **{"train.pde_band_warm": 10 ** 9}), run_dir=d / "never", verbose=False)
        # during the warm-up, the draws and the causal eps are those of the 'ic' band
        assert tr.causal_eps == ic.causal_eps and tr.frozen_L == ic.frozen_L
        for e in (0, 1, 2):
            assert torch.equal(tr._draw_pde(e), ic._draw_pde(e)) and tr.band_net == 0.0, e
        for e in (3, 5, 21):
            assert torch.equal(never._draw_pde(e), ic._draw_pde(e)), e
        # the band switches at epoch 3, where neither resampling nor the horizon redraws the points
        assert 3 % tc.resample_every and tr.t_hi(3) == tr.t_hi(2) and tr.t_hi(2) != tr.t_hi(1)
        Xs = [tr._points_for_epoch(e) for e in range(3)]
        assert Xs[1] is Xs[0] and Xs[2] is not Xs[1] and tr.band_net == 0.0
        Xs.append(tr._points_for_epoch(3))
        assert Xs[3] is not Xs[2] and tr.band_net > 0.5
        assert tr._points_for_epoch(4) is not Xs[3]  # the horizon grows at epoch 4
        # the band share of the RAD pool follows the layer, and the uniform share is unchanged
        S.rad_select = spy
        try:
            X5 = tr._draw_pde(5)
            cand = seen["cand"]
            ic._draw_pde(5)
            cand_ic = seen["cand"]
        finally:
            S.rad_select = rad_select
        npool = tc.rad_pool * tc.n_pde
        nb = int(round(tc.pde_band_frac * npool))
        assert cand.shape == (npool, 3) and torch.equal(cand[nb:], cand_ic[nb:])
        with torch.no_grad():
            Y = tr.model.primitives(cand[:nb])[4].ravel()
            Y_ic = tr.model.primitives(cand_ic[:nb])[4].ravel()
        assert float(_in_layer(Y).double().mean()) >= tr.band_net >= 0.9 and float(_in_layer(Y_ic).double().mean()) < 0.7
        assert X5.shape == (tc.n_pde, 3) and bool((X5[:, None, :] == cand[None, :, :]).all(2).any(1).all())
        # band_net is logged and saved with the 'net' band only
        Ls, parts = tr.losses(X5)
        assert parts["info"]["band_net"] == tr.band_net
        assert "band_net" not in ic.losses(X5)[1]["info"]
        tr.save()
        ic.save()
        assert torch.load(d / "net" / "ckpt.pt", weights_only=False)["band_net"] == tr.band_net
        assert "band_net" not in torch.load(d / "ic" / "ckpt.pt", weights_only=False)
        # option checks
        assert check_options(cfg) == []
        for bad in ({"train.pde_band": "NET"}, {"train.pde_band": "psi"}, {"train.pde_band_warm": -1},
                    {"train.pde_band_pool": 0}):
            _raises(lambda: check_options(override(cfg, **bad)), ValueError)
        w = check_options(override(cfg, **{"train.pde_band_frac": 0.0}))
        assert len(w) == 1 and "pde_band_frac" in w[0], w
        assert check_options(override(cfg, **{"train.pde_band": "ic", "train.pde_band_warm": -1})) == []
    finally:
        S.rad_select = rad_select
        shutil.rmtree(d, ignore_errors=True)


# ---- the 'psi' features ----
def test_psi_features_with_a_zero_psi_net_are_the_ic_features():
    """With a zero psi net, the main net sees the 'ic' features, and the map gives the Y_h of N5 = 0."""
    cfg = _settings("smoke")
    phys = cfg.physics
    X = _rand_pts(600, phys, phys.t_max, seed=4)
    for q in (1.0, 2.0):
        mc = override(cfg, **{"model.out_init": 1.0, "model.scalar_phi_power": q}).model
        m = RTNet(mc, phys, dtype=F64, seed=2)
        mi = RTNet(override(cfg, **{"model.out_init": 1.0, "model.scalar_phi_power": q,
                                    "model.iface_features": "ic"}).model, phys, dtype=F64, seed=2)
        for a, b in zip(m.linears, mi.linears):
            assert torch.equal(a.weight, b.weight) and torch.equal(a.bias, b.bias)
        assert torch.equal(m.B, mi.B)
        with torch.no_grad():
            m.psi_out.weight.zero_()
            m.psi_out.bias.zero_()
            m.out.weight.copy_(mi.out.weight[:4])
            m.out.bias.copy_(mi.out.bias[:4])
            E, Ei = m.embed(X), mi.embed(X)
            N, Ni = m(X), mi(X)
            q_psi = m.primitives(X)
            q_ref = mi.primitives(X, raw=torch.cat([Ni[:, :4], torch.zeros_like(Ni[:, 4:5])], 1))
        assert torch.equal(E, Ei), q
        # to round-off only, as BLAS may round the same weights differently with 4 and with 5 outputs
        assert float(N[:, 4].abs().max()) == 0.0 and torch.allclose(N[:, :4], Ni[:, :4], rtol=0, atol=1e-14), q
        for a, b in zip(q_psi, q_ref):
            assert torch.allclose(a, b, rtol=0, atol=1e-14), q
        s = (X[:, 1:2] - phys.eta(X[:, 2:3])) / phys.delta
        assert torch.allclose(q_psi[4], 0.5 * (1.0 + torch.tanh(s)), rtol=0, atol=1e-15)  # initial profile at every t
    # out_init = 0 gives N = 0, the frozen initial state
    m0 = RTNet(cfg.model, phys, dtype=F64)
    assert float(m0.psi_out.weight.abs().max()) == 0.0 and float(m0.psi_out.bias.abs().max()) == 0.0
    with torch.no_grad():
        assert float(m0(X).abs().max()) == 0.0
        q0 = m0.primitives(X)
    ex = phys.initial_state(X[:, 1:2], X[:, 2:3])
    for k in (0, 3, 4):
        assert float((q0[k] - ex[k]).abs().max()) <= 1e-12 * float(ex[k].abs().max()), k


def test_psi_net_gives_Y_and_the_main_net_the_rest():
    cfg = override(_settings("smoke"), **{"model.out_init": 1.0})
    phys = cfg.physics
    X = _rand_pts(500, phys, phys.t_max, seed=5)
    m = RTNet(cfg.model, phys, dtype=F64, seed=1)
    # the main net takes the embedding and 2 features and gives N1-N4, and the psi net gives N5
    n_emb = 2 + 2 * 8 + 2 * 64
    assert m.linears[0].in_features == n_emb + 2 and m.out.out_features == 4
    assert [lin.in_features for lin in m.psi_linears] == [n_emb, 64, 64, 64] and m.psi_out.in_features == 64
    main = sum(p.numel() for k, p in m.named_parameters() if not k.startswith("psi_"))
    assert main == 133_253 + (14 + 2) * 128 - 128 - 1  # 'enhanced' plus 7 harmonics in y and 2 features, minus N5
    assert m.n_params() - main == (n_emb * 64 + 64) + 3 * (64 * 64 + 64) + 65
    assert RTNet(_settings("local").model, phys).n_params() == 157_125
    small = RTNet(override(cfg, **{"model.psi_width": 16, "model.psi_depth": 2}).model, phys, dtype=F64)
    assert [tuple(l.weight.shape) for l in small.psi_linears] == [(16, n_emb), (16, 16)] and small.psi_out.in_features == 16
    for q in (1.0, 2.0):
        mq = RTNet(override(cfg, **{"model.scalar_phi_power": q}).model, phys, dtype=F64, seed=1)
        with torch.no_grad():
            N = mq(X)
            rho, u, v, p, Y = mq.primitives(X)
            E = mq.embed(X)
            assert torch.equal(mq.mass_fraction(X), Y)  # from the psi net alone
            assert torch.equal(N[:, 4:5], mq._psi_net(E[:, :-2]))
        assert float(N.abs().max()) > 0.1
        phi = 1.0 - torch.exp(-X[:, 0:1] / 2.0)
        psi = X[:, 1:2] - phys.eta(X[:, 2:3]) - phys.lambda0 * phi ** q * N[:, 4:5]
        assert torch.allclose(E[:, -2:-1], torch.tanh(psi / phys.delta), rtol=0, atol=1e-13)
        assert torch.allclose(E[:, -1:], 1.0 - torch.tanh(psi / phys.delta) ** 2, rtol=0, atol=1e-13)
        assert torch.allclose(2.0 * Y - 1.0, E[:, -2:-1], rtol=0, atol=1e-13)  # the feature is 2 Y_h - 1 of the map
        # the main net does not change Y_h, and the psi net changes Y_h and the features
        with torch.no_grad():
            mq.out.bias.add_(0.3)
            mq.linears[0].weight.mul_(1.1)
            q2 = mq.primitives(X)
            assert torch.equal(q2[4], Y) and not torch.equal(q2[0], rho) and not torch.equal(q2[1], u)
            mq.psi_out.bias.add_(0.01)
            q3 = mq.primitives(X)
            assert not torch.equal(q3[4], Y) and not torch.equal(mq.embed(X)[:, -2:], E[:, -2:])
    # the PDE loss reaches both nets
    Xg = S.interior(phys, 128, 0, 0, F64, "cpu", band_frac=0.5, band_width=4.0)
    L, _, _, _ = Lz.pde_loss(m, phys, Xg, True)
    L.backward()
    for k, prm in m.named_parameters():
        assert prm.grad is not None and float(prm.grad.abs().max()) > 0, k
    # out_init scales the last layer of both nets and nothing else
    half = RTNet(override(cfg, **{"model.out_init": 0.5}).model, phys, dtype=F64, seed=1)
    for (k, a), (_, b) in zip(m.named_parameters(), half.named_parameters()):
        if k.startswith("out.") or k.startswith("psi_out."):
            assert torch.equal(b, 0.5 * a.detach()), k
        else:
            assert torch.equal(a.detach(), b), k
    # periodic in y, with normalized inputs
    X0 = _rand_pts(200, phys, phys.t_max, seed=6)
    X0[:, 2] = 0.0
    X1 = X0.clone()
    X1[:, 2] = phys.Ly
    with torch.no_grad():
        assert torch.allclose(m(X0), m(X1), rtol=0, atol=1e-12)
        E0 = m.embed(X0)
    assert float(E0[:, :2].abs().max()) <= 1.0 + 1e-12 and m.cfg.input_norm
    # load_model rebuilds the network from the run folder
    d = _tmp()
    try:
        c = override(cfg, **{"train.epochs": 1})
        tr = Trainer(c, run_dir=d, verbose=False).fit()
        _, ml = load_model(d)
        with torch.no_grad():
            for a, b in zip(ml.primitives(X), tr.model.primitives(X)):
                assert torch.equal(a, b)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_psi_needs_the_hard_map_and_the_soft_inverse_problem_rejects_the_net_band():
    phys = Physics()
    _raises(lambda: RTNet(ModelCfg(iface_features="psi", ansatz="soft"), phys), ValueError)
    _raises(lambda: RTNet(ModelCfg(iface_features="PSI", ansatz="hard_ic"), phys), ValueError)
    cfg = _settings("smoke")
    assert check_options(_settings("local")) == []  # the smoke scale warns about the warm-up
    for bad in ({"model.ansatz": "soft"}, {"model.psi_width": 0}, {"model.psi_depth": 0}):
        _raises(lambda: check_options(override(cfg, **bad)), ValueError)
    d = _tmp()
    try:
        _raises(lambda: Trainer(override(cfg, **{"model.ansatz": "soft"}), run_dir=d, verbose=False), ValueError)
        # the soft inverse problem takes the 'ic' band only
        inv = override(preset("enhanced", "smoke"), **{"train.pde_band_frac": 0.5, "physics.t_max": 20.0})
        twin = d / "twin"
        t = Trainer(inv, run_dir=twin, verbose=False)
        t.cfg.save(twin / "config.json")
        torch.save(t.model.state_dict(), twin / "model_final.pt")
        icfg = InverseCfg(truth="twin", truth_path=str(twin), obs_times=[5.0, 10.0], n_data=64)
        _raises(lambda: InverseTrainer(override(inv, **{"train.pde_band": "net"}), icfg, run_dir=d / "inv",
                                       verbose=False), ValueError)
        InverseTrainer(inv, icfg, run_dir=d / "inv", verbose=False)
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- the time factor phi^q ----
def test_scalar_phi_power_zeroes_the_initial_time_derivatives():
    cfg = override(_settings("smoke"), **{"model.out_init": 1.0})
    phys = cfg.physics
    X0 = _rand_pts(400, phys, 0.0, seed=7)
    ex = phys.initial_state(X0[:, 1:2], X0[:, 2:3])
    for iface in ("psi", "ic", "none"):
        for hard_p0 in (True, False):
            for q in (1.0, 2.0, 3):
                c = override(cfg, **{"model.iface_features": iface, "model.hard_p0": hard_p0, "model.scalar_phi_power": q})
                m = RTNet(c.model, phys, dtype=F64, seed=3)
                X = X0.clone().requires_grad_(True)
                rho, u, v, p, Y = m.primitives(X)
                T = p / (rho * phys.mixture(Y)[0])
                dt = {k: torch.autograd.grad(f.sum(), X, retain_graph=True)[0][:, 0]
                      for k, f in (("rho", rho), ("u", u), ("v", v), ("p", p), ("Y", Y), ("T", T))}
                mx = {k: float(g.abs().max()) for k, g in dt.items()}
                # the initial state holds for every q
                assert float((Y - ex[4]).abs().max()) < 1e-15 and float((T - phys.T0).abs().max()) < 1e-12
                assert mx["u"] > 1e-4 * phys.U0 and mx["v"] > 1e-4 * phys.U0, mx  # u and v take phi itself
                if q == 1.0:
                    assert mx["Y"] > 1e-3 and mx["T"] > 1e-6 and mx["p"] > 1e-6, (iface, mx)
                else:
                    assert mx["Y"] == 0.0 and mx["T"] < 1e-15, (iface, hard_p0, q, mx)  # T = p / (rho R) to round-off
                    if hard_p0:
                        assert mx["p"] == 0.0 and mx["rho"] < 1e-15, mx
                    else:
                        assert mx["p"] > 1e-6 and mx["rho"] > 1e-6, mx  # p(0) is free, and so is p_t(0)
    # at t > 0, psi, T, and p take phi^q, and u and v take phi
    m = RTNet(override(cfg, **{"model.iface_features": "psi", "model.scalar_phi_power": 2}).model, phys, dtype=F64, seed=3)
    X = _rand_pts(500, phys, 20.0, seed=8)
    with torch.no_grad():
        N = m(X)
        rho, u, v, p, Y = m.primitives(X)
    t, x = X[:, 0:1], X[:, 1:2]
    phi = 1.0 - torch.exp(-t / 2.0)
    assert torch.allclose(p / (rho * phys.mixture(Y)[0]), phys.T0 * torch.exp(0.05 * phi ** 2 * N[:, 0:1]), rtol=1e-13)
    assert torch.allclose(p, torch.exp(phys.mean_log_pressure(x) + 0.05 * phi ** 2 * N[:, 3:4]), rtol=1e-13)
    psi = x - phys.eta(X[:, 2:3]) - phys.lambda0 * phi ** 2 * N[:, 4:5]
    assert torch.allclose(Y, torch.sigmoid(2.0 * psi / phys.delta), rtol=1e-12, atol=1e-15)
    assert torch.allclose(u, phys.U0 * phi * 4 * x * (phys.Lx - x) / phys.Lx ** 2 * N[:, 1:2], rtol=1e-12, atol=1e-18)
    assert torch.allclose(v, phys.U0 * phi * N[:, 2:3], rtol=1e-12, atol=1e-18)
    # q must be 1 or a finite value >= 2, and it has no effect on the soft map
    for bad in (0.5, 0.0, -1.0, float("inf"), float("nan")):
        _raises(lambda: check_options(override(cfg, **{"model.scalar_phi_power": bad})), ValueError)
    w = check_options(override(preset("enhanced", "smoke"), **{"model.scalar_phi_power": 2}))
    assert len(w) == 1 and "scalar_phi_power" in w[0], w


# ---- resuming ----
def test_resume_is_exact_with_the_net_band_psi_features_and_causal_rad():
    """A training with the 'net' band, a growing horizon, causal RAD, and 'psi' features resumes bit for bit."""
    cfg = _short(_settings("smoke"), **{"train.pde_band_warm": 3})
    tc = cfg.train
    assert lr_restarts(tc) == (2, 4, 7, 11, 15, 20) and tc.sampler == "rad" and cfg.model.iface_features == "psi"
    d1, d2 = _tmp(), _tmp()
    try:
        full = Trainer(cfg, run_dir=d1, verbose=False).fit()
        Trainer(cfg, run_dir=d2, verbose=False).fit(stop_epoch=13)
        resumed = Trainer(cfg, run_dir=d2, verbose=False).fit(resume=True)
        a = torch.cat([p.detach().flatten() for p in full.model.parameters()])
        b = torch.cat([p.detach().flatten() for p in resumed.model.parameters()])
        assert (a - b).abs().max().item() == 0.0
        assert full.causal_eps == resumed.causal_eps and full.band_net == resumed.band_net > 0.5
        assert full.opt.param_groups[0]["lr"] == resumed.opt.param_groups[0]["lr"]
        assert torch.equal(full.X_pde, resumed.X_pde)
        rows = [(d / "log.csv").read_text().splitlines() for d in (d1, d2)]
        head = rows[0][0].split(",")
        assert rows[1][0] == rows[0][0] and len(rows[0]) == len(rows[1]) == 6 and "band_net" in head
        keep = [i for i, k in enumerate(head) if k not in ("wall_s", "dt_s")]
        for ra, rb in zip(rows[0][1:], rows[1][1:]):
            va, vb = ra.split(","), rb.split(",")
            assert [va[i] for i in keep] == [vb[i] for i in keep], (ra, rb)
        band = [float(r.split(",")[head.index("band_net")]) for r in rows[0][1:]]
        assert band[0] == 0.0 and min(band[1:]) > 0.5, band
    finally:
        shutil.rmtree(d1, ignore_errors=True)
        shutil.rmtree(d2, ignore_errors=True)


# ---- frozen state, causal weights, and option checks ----
def test_frozen_model_with_viscous_physics():
    """With viscous terms, FrozenModel gives the inviscid PDE loss. A stand-in with u = v = 0 t cannot, as its second
    derivatives have no graph."""

    class TimeOnly(D.FrozenModel):
        def primitives(self, X):
            rho, _, _, p, Y = self.phys.initial_state(X[:, 1:2], X[:, 2:3])
            return rho, 0.0 * X[:, 0:1], 0.0 * X[:, 0:1], p, Y

    phys = _settings("smoke").physics
    pv = override(_settings("smoke"), **{"physics.viscous": True}).physics
    X = S.interior(phys, 1024, 0, 0, F64, "cpu", t_hi=5.0, band_frac=0.5, band_width=4.0, t_power=1.5)
    Li, parts_i, sq_i, _ = Lz.pde_loss(D.FrozenModel(phys), phys, X, True)
    Lo, parts_o, sq_o, _ = Lz.pde_loss(TimeOnly(phys), phys, X, True)
    assert float(Li) == float(Lo) and torch.equal(sq_i, sq_o)
    assert all(float(parts_i[k]) == float(parts_o[k]) for k in parts_i)
    _raises(lambda: Lz.pde_loss(TimeOnly(pv), pv, X[:64], True), RuntimeError)
    Lv, _, _, _ = Lz.pde_loss(D.FrozenModel(pv), pv, X, True)
    assert abs(float(Lv) / float(Li) - 1.0) < 1e-12, (float(Lv), float(Li))
    assert abs(float(Li) / Lz.frozen_loss(phys, X, True) - 1.0) < 1e-12
    rows = D.quarter_losses(D.FrozenModel(pv), pv, n=256, parts=2, t_max=10.0)
    assert all(r["ratio"] == 1.0 for r in rows)


def test_causal_kappa_must_be_finite():
    ok = _settings("local")
    assert check_options(ok) == []
    for bad in (float("inf"), float("nan"), -0.08, -float("inf")):
        _raises(lambda: check_options(override(ok, **{"train.causal_eps_rel": bad})), ValueError)
    assert check_options(override(ok, **{"train.causal_eps_rel": 0.0})) == []


def test_lr_restart_warns_for_stages_that_keep_t_hi():
    lin = preset("linear_enhanced", "local")
    restart = {"train.lr_restart": True, "train.lr_restart_decay": 0.8}
    cases = [  # (overrides, epochs of the restarts that keep t_hi)
        ({"train.horizon": [[0, 25], [0.25, 50], [0.5, 75], [0.75, 100]]}, [1000, 2000, 3000]),  # clamped to t_max
        ({"physics.t_max": 9.0, "train.horizon": [[0, 3], [0.25, 6], [0.5, 9], [0.75, 12]]}, [3000]),
        ({"train.horizon": [[0, 5], [0.5, 5], [0.75, 10]]}, [2000]),  # repeated
        ({"train.horizon": [[0, 5], [0.25, 10], [0.5, 15], [0.75, 20]]}, []),
        ({"train.horizon": [[0.5, 10]]}, []),  # 20 -> 10 is a change
    ]
    for extra, keep in cases:
        cfg = override(lin, **restart, **extra)
        me = [r for r in lr_restarts(cfg.train)
              if horizon_t_hi(cfg.train, cfg.physics.t_max, r) == horizon_t_hi(cfg.train, cfg.physics.t_max, r - 1)]
        assert me == keep, (extra, me)
        w = check_options(cfg)
        if keep:
            assert len(w) == 1 and "keep t_hi" in w[0] and str(keep) in w[0], w
        else:
            assert w == [], w
        # without lr_restart, there is no warning
        assert check_options(override(cfg, **{"train.lr_restart": False})) == []
    # every restart of SETTINGS comes with a longer horizon
    c = _settings("local")
    assert lr_restarts(c.train) == (320, 640, 1120, 1680, 2400, 3200)
    assert [horizon_t_hi(c.train, 100.0, r) for r in lr_restarts(c.train)] == [10.0, 20.0, 35.0, 50.0, 75.0, 100.0]
    assert check_options(c) == []


def test_settings_from_the_command_line():
    args = build_parser().parse_args(["train", "--preset", "enhanced", "--scale", "local", "--threads", "3",
                                      "--eval", "--npts", "140", "--set", *SETTINGS_ARGS])
    cfg = _cfg(args)
    ref = _settings("local")
    ref.train.threads = 3
    assert cfg.to_dict() == ref.to_dict()
    assert cfg.model.hard_p0 is True and cfg.train.lr_restart is True and cfg.train.rad_causal is True
    assert cfg.train.pde_band == "net" and cfg.model.iface_features == "psi" and cfg.model.scalar_phi_power == 2
    assert check_options(cfg) == [] and args.eval and args.npts == 140
    assert RTNet(cfg.model, cfg.physics).n_params() == 157_125


def test_causal_eps_comes_from_the_ic_band_draw_also_with_the_net_band():
    """eps = causal_eps_rel / L_f, with L_f the frozen loss on the epoch-0 draw of the 'ic' band."""
    calls, net_band = [], S.net_band

    def spy(*args, **kw):
        calls.append(1)
        return net_band(*args, **kw)

    soft = override(preset("enhanced", "smoke"), **{"train.causal": True, "train.causal_eps_rel": 0.25,
                                                    "train.pde_band_frac": 0.5})
    d = _tmp()
    S.net_band = spy
    try:
        for i, base in enumerate((_settings("smoke"), override(_settings("smoke"), **{"model.out_init": 1.0}), soft)):
            tc, ph = base.train, base.physics
            X0 = S.interior(ph, tc.n_pde, tc.seed, 0, F64, "cpu", t_hi=horizon_t_hi(tc, ph.t_max, 0), band_frac=0.5,
                            band_width=tc.pde_band_width, t_power=tc.pde_t_power)
            L_f = Lz.frozen_loss(ph, X0, tc.residual_norm)
            for band, warm in (("ic", 200), ("net", 200), ("net", 0)):
                calls.clear()
                tr = Trainer(override(base, **{"train.pde_band": band, "train.pde_band_warm": warm}), run_dir=d,
                             verbose=False)
                assert tr.frozen_L == L_f and tr.causal_eps == float(tc.causal_eps_rel) / L_f, (i, band, warm)
                assert calls == [] and tr.band_net == 0.0, (i, band, warm)
                X = tr._draw_pde(0)
                if warm == 0:
                    # the first training draw is the 'net' band
                    assert len(calls) == 1 and tr.band_net > 0.5 and not torch.equal(X, X0), (i, tr.band_net)
                else:
                    assert calls == [] and torch.equal(X, X0), (i, band)
    finally:
        S.net_band = net_band
        shutil.rmtree(d, ignore_errors=True)


def test_net_band_warns_when_it_cannot_follow_the_network():
    """check_options warns when the 'net' band is never used or is drawn only once, and the draws confirm it."""
    assert check_options(_settings("local")) == []
    w = check_options(_settings("smoke"))
    assert len(w) == 1 and "stays the 'ic' band" in w[0], w
    base = override(_settings("smoke"), **{"train.sampler": "lhs", "train.rad_causal": False, "train.lr_restart": False,
                                        "train.epochs": 12, "train.pde_band_warm": 4})
    assert base.train.resample_every == 1
    no_h = {"train.resample_every": 0, "train.horizon": []}
    cases = [  # (overrides, warning, epochs of the 'net' draws), where t_hi grows at epochs 1, 2, 4, 6, 8, and 10
        ({}, None, list(range(4, 12))),
        ({"train.pde_band_warm": 12}, "stays the 'ic' band", []),
        ({"train.pde_band_warm": 0, "train.resample_every": 0}, None, [0, 1, 2, 4, 6, 8, 10]),
        (no_h, "drawn once", [4]),
        ({**no_h, "train.pde_band_warm": 0}, "drawn once", [0]),
        ({**no_h, "train.resample_every": 13}, "drawn once", [4]),  # next resampling at epoch 13
        ({**no_h, "train.resample_every": 6}, None, [4, 6]),
        ({"train.resample_every": 0, "train.horizon": [[0, 5], [0.25, 10]]}, "drawn once", [4]),  # t_hi grows at 3 only
        ({"train.resample_every": 0, "train.horizon": [[0, 5], [0.5, 5]]}, "drawn once", [4]),  # t_hi does not change
        ({"train.resample_every": 0, "train.horizon": [[0, 5], [0.5, 10]]}, None, [4, 6]),
        ({"train.pde_band_frac": 0.0, "train.pde_band_warm": 12}, "no band share", []),
    ]
    d = _tmp()
    try:
        for extra, words, expect in cases:
            cfg = override(base, **extra)
            w = check_options(cfg)
            if words is None:
                assert w == [], (extra, w)
            else:
                assert len(w) == 1 and words in w[0], (extra, w)
            tr = Trainer(cfg, run_dir=d, verbose=False)
            seen, prev = [], None
            for e in range(cfg.train.epochs):
                X = tr._points_for_epoch(e)
                if X is not prev and tr._follows_net(e):
                    assert tr.band_net > 0.5, (extra, e)
                    seen.append(e)
                prev = X
            assert seen == expect, (extra, seen)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_scalar_phi_power_between_1_and_2_is_refused():
    """For 1 < q < 2, phi^q has an infinite curvature at t = 0, and the gradients of the viscous loss are NaN."""
    cfg = override(_settings("smoke"), **{"model.out_init": 1.0, "physics.viscous": True})
    ph = cfg.physics
    X0 = S.initial(ph, 48, 0, F64, "cpu", band_frac=0.5)  # points at t = 0
    for q in (1.0, 1.5, 2.0, 3.0):
        m = RTNet(override(cfg, **{"model.scalar_phi_power": q}).model, ph, dtype=F64, seed=4)
        L = Lz.pde_loss(m, ph, X0, True)[0]
        L.backward()
        n_bad = sum(int((~torch.isfinite(p.grad)).sum()) for p in m.parameters())
        assert math.isfinite(float(L)) and (n_bad > 0) == (q == 1.5), (q, n_bad)
    for q in (1.5, 1.9, 1.000001, 1.999999):
        _raises(lambda: check_options(override(cfg, **{"model.scalar_phi_power": q})), ValueError)
    d = _tmp()
    try:
        _raises(lambda: Trainer(override(cfg, **{"model.scalar_phi_power": 1.5}), run_dir=d, verbose=False), ValueError)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    loc = _settings("local")
    assert check_options(override(loc, **{"model.scalar_phi_power": 1})) == [] and check_options(loc) == []
    for q in (2.5, 3):
        w = check_options(override(loc, **{"model.scalar_phi_power": q}))
        assert len(w) == 1 and "scalar_phi_power" in w[0] and "> 2" in w[0], w
