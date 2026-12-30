"""Tests for rtpinn.model and rtpinn.optim."""

import torch

from rtpinn.config import ModelCfg, preset
from rtpinn.model import RTNet
from rtpinn.optim import SOAP
from rtpinn.physics import Physics


def test_baseline_parameter_count():
    m = RTNet(ModelCfg(), Physics())
    assert m.n_params() == 116_741, m.n_params()


def test_output_maps_and_positivity():
    phys = Physics()
    for mc in [ModelCfg(), ModelCfg(input_norm=True, output_scaling=True, fourier=True, periodic_y=True),
               ModelCfg(activation="sin", input_norm=True), ModelCfg(activation="adaptive_tanh")]:
        m = RTNet(mc, phys, dtype=torch.float64)
        X = torch.rand(500, 3, dtype=torch.float64) * torch.tensor([100.0, phys.Lx, phys.Ly], dtype=torch.float64)
        rho, u, v, p, Y = m.primitives(X)
        assert (rho > 0).all() and (p > 0).all() and ((Y > 0) & (Y < 1)).all()


def test_periodic_embedding_is_exactly_periodic():
    phys = Physics()
    m = RTNet(ModelCfg(input_norm=True, periodic_y=True, fourier=True), phys, dtype=torch.float64)
    X0 = torch.rand(100, 3, dtype=torch.float64) * torch.tensor([100.0, phys.Lx, 0.0], dtype=torch.float64)
    X1 = X0.clone()
    X1[:, 2] = phys.Ly
    assert torch.allclose(m(X0), m(X1), atol=1e-12)


def test_soap_projection_matches_explicit_products():
    torch.manual_seed(0)
    G = torch.randn(7, 5, dtype=torch.float64)
    QL, _ = torch.linalg.qr(torch.randn(7, 7, dtype=torch.float64))
    QR, _ = torch.linalg.qr(torch.randn(5, 5, dtype=torch.float64))
    P = SOAP._project(G, [QL, QR])
    assert torch.allclose(P, QL.T @ G @ QR, atol=1e-12)
    assert torch.allclose(SOAP._project_back(P, [QL, QR]), G, atol=1e-12)


def test_soap_converges_on_ill_conditioned_least_squares():
    """SOAP converges and beats Adam at equal steps on min ||A W B - C||^2 with ill-conditioned A and B."""
    torch.manual_seed(0)
    m, n = 20, 12
    UA, _ = torch.linalg.qr(torch.randn(m, m))
    UB, _ = torch.linalg.qr(torch.randn(n, n))
    A = UA @ torch.diag(torch.logspace(0, 2, m)) @ UA.T
    B = UB @ torch.diag(torch.logspace(0, 1.5, n)) @ UB.T
    W_true = torch.randn(m, n)
    C = A @ W_true @ B

    def run(opt_cls, **kw):
        W = torch.zeros(m, n, requires_grad=True)
        opt = opt_cls([W], **kw)
        for _ in range(600):
            opt.zero_grad()
            loss = ((A @ W @ B - C) ** 2).mean()
            loss.backward()
            opt.step()
        return ((A @ W @ B - C) ** 2).mean().item()

    l_soap = run(SOAP, lr=3e-2, betas=(0.95, 0.95), precondition_frequency=10)
    l_adam = run(torch.optim.Adam, lr=3e-2, betas=(0.95, 0.95))
    l0 = ((C) ** 2).mean().item()
    assert l_soap < 1e-3 * l0, (l_soap, l0)
    assert l_soap < l_adam, (l_soap, l_adam)


def test_soap_without_preconditioner_is_adam():
    """Without Kronecker factors (max_precond_dim = 0), SOAP is Adam, except that the first call makes no update."""
    torch.manual_seed(0)
    W0 = torch.randn(6, 4, dtype=torch.float64)
    x = torch.randn(32, 6, dtype=torch.float64)
    y = torch.randn(32, 4, dtype=torch.float64)
    Wa = W0.clone().requires_grad_(True)
    Ws = W0.clone().requires_grad_(True)
    # eps enters SOAP before the bias correction and Adam after it, so eps is negligible here
    adam = torch.optim.Adam([Wa], lr=1e-2, betas=(0.9, 0.99), eps=1e-30)
    soap = SOAP([Ws], lr=1e-2, betas=(0.9, 0.99), eps=1e-30, max_precond_dim=0)
    loss = lambda W: ((x @ W - y) ** 2).mean()
    soap.zero_grad(); loss(Ws).backward(); soap.step()  # the first call makes no update
    assert torch.equal(Ws.detach(), W0)
    for _ in range(20):
        adam.zero_grad(); loss(Wa).backward(); adam.step()
        soap.zero_grad(); loss(Ws).backward(); soap.step()
    assert (Wa - Ws).abs().max().item() < 1e-12


def test_step_schedule_with_warm_up():
    from rtpinn.config import TrainCfg
    from rtpinn.optim import build_scheduler
    p = [torch.nn.Parameter(torch.zeros(1))]
    tc = TrainCfg(lr=1.0, lr_schedule="step", lr_step=10, lr_gamma=0.5, lr_warmup=5, epochs=100)
    opt = torch.optim.SGD(p, lr=1.0)
    sch = build_scheduler(opt, tc)
    lrs = []
    for e in range(25):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step(); sch.step()
    assert abs(lrs[0] - 0.2) < 1e-12 and abs(lrs[4] - 1.0) < 1e-12  # warm-up
    assert abs(lrs[9] - 1.0) < 1e-12 and abs(lrs[10] - 0.5) < 1e-12 and abs(lrs[20] - 0.25) < 1e-12


def test_soap_state_roundtrip():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2))
    opt = SOAP(net.parameters(), lr=1e-2, precondition_frequency=3)
    x = torch.randn(64, 3)
    for _ in range(7):
        opt.zero_grad()
        net(x).pow(2).mean().backward()
        opt.step()
    sd = opt.state_dict()
    opt2 = SOAP(net.parameters(), lr=1e-2, precondition_frequency=3)
    opt2.load_state_dict(sd)
    assert len(opt2.state) == len(opt.state) == 4
    for a, b in zip(opt.state.values(), opt2.state.values()):
        assert a.keys() == b.keys() and a["step"] == b["step"]
        for k in a.keys() - {"step"}:  # moments, Kronecker factors, and eigenbasis
            assert all(torch.equal(p, q) for p, q in zip(a[k], b[k], strict=True)), k


def test_presets_build():
    for name in ["baseline", "enhanced", "soap_siren"]:
        cfg = preset(name, "smoke")
        m = RTNet(cfg.model, cfg.physics)
        assert m.n_params() > 0


def test_fp64_model_is_fully_fp64():
    phys = Physics()
    for mc in [ModelCfg(activation="adaptive_tanh"), ModelCfg(activation="sin", input_norm=True),
               ModelCfg(input_norm=True, output_scaling=True, fourier=True, periodic_y=True, p_background="smooth")]:
        m = RTNet(mc, phys, dtype=torch.float64)
        bad = [n for n, t in list(m.named_parameters()) + list(m.named_buffers()) if t.is_floating_point() and t.dtype != torch.float64]
        assert not bad, bad


def test_smooth_background_has_no_interface_feature():
    """ln(p/p_b) of a broad layer has no kink at x = Lx/2 with the smooth background, unlike the thin-interface one."""
    phys = Physics()
    x = torch.linspace(0.0, phys.Lx, 20001, dtype=torch.float64).reshape(-1, 1)
    xi = (x - 0.5 * phys.Lx) / 1.0  # a broad layer of thickness 1
    lnp = phys.log_hydrostatic_pressure(x - 0.5 * phys.Lx, xi, 1.0)
    for pb, expect_feature in ((phys.smooth_background_pressure, False), (phys.background_pressure, True)):
        N = (lnp - torch.log(pb(x))).ravel() / 0.1
        d2 = torch.diff(N, 2) / (x[1, 0] - x[0, 0]) ** 2
        mid = (x[1:-1, 0] - 0.5 * phys.Lx).abs() < 3 * phys.delta
        assert (d2[mid].abs().max() > 1.0) == expect_feature, (pb.__name__, float(d2[mid].abs().max()))
