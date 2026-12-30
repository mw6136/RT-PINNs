"""Tests for the growth score, the start diagnostics, scripts/growth_probe.py, and python -m rtpinn bayesopt."""
import contextlib
import importlib.util
import io
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import scipy.linalg as sla
import torch

from rtpinn import bayesopt as BO
from rtpinn import diagnostics as D
from rtpinn import evaluate as E
from rtpinn.__main__ import _bo_paths, _bo_trial_cfg, build_parser, fit_schedule, main
from rtpinn.config import RunCfg, override, preset
from rtpinn.rtdiag import IC_CASES
from rtpinn.train import Trainer, load_model

ROOT = Path(__file__).resolve().parents[1]
PHASE = -math.pi / 2


def _tmp():
    return Path(tempfile.mkdtemp(prefix="rtpinn_test_"))


def _phys(a0, t_max, modes=None, ic_pressure="mean"):
    cfg = override(preset("linear_enhanced", "smoke"),
                   **{"physics.modes": modes or [[4, a0, PHASE]], "physics.t_max": t_max,
                      "physics.ic_pressure": ic_pressure})
    return cfg.physics


class _LinearTheory(torch.nn.Module):
    """Linear theory of one mode of the diffuse interface as a model, with the displacement cos(k y + phi) Z(x, t).
    Z solves A Z_tt = |g| k^2 B Z from Z = a0 and Z_t = 0, where A = -d/dx(rho_b d/dx) + k^2 rho_b and B = d rho_b/dx
    at constant pressure (power series in t^2). p follows from the y momentum, v and T from adiabatic flow."""

    def __init__(self, phys, nx=1000, J=14):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64), requires_grad=False)
        self.phys = phys
        n_m, a0, phi = phys.modes[0]
        self.k, self.a0, self.phi = 2.0 * math.pi * n_m / phys.Ly, float(a0), float(phi)
        self.gam = phys.cp_h / phys.cv_h
        self.x0, self.J, self.nx = 0.5 * phys.Lx, J, nx
        xg = np.linspace(0.0, phys.Lx, nx + 2)
        self.h = h = xg[1] - xg[0]

        def base(x):
            p0 = np.exp(phys.mean_log_pressure(torch.tensor(x).reshape(-1, 1)).reshape(-1).numpy())
            Yb = 0.5 * (1.0 + np.tanh((x - self.x0) / phys.delta))
            R = Yb * phys.R_h + (1.0 - Yb) * phys.R_l
            return p0, R, p0 / (R * phys.T0)

        p0, Rb, rhob = base(xg)
        rhof = base(0.5 * (xg[1:] + xg[:-1]))[2]
        dYb = 0.5 / phys.delta / np.cosh((xg - self.x0) / phys.delta) ** 2
        Bv = (p0 / phys.T0) * (-(phys.R_h - phys.R_l) * dYb / Rb ** 2)
        ri, k = slice(1, nx + 1), self.k
        A = (np.diag((rhof[:-1] + rhof[1:]) / h ** 2 + k ** 2 * rhob[ri])
             - np.diag(rhof[1:-1] / h ** 2, 1) - np.diag(rhof[1:-1] / h ** 2, -1))
        mu, W = sla.eigh(np.diag(Bv[ri]), A)
        s2 = abs(phys.gx) * k ** 2 * mu
        keep = mu > 1e-14 * mu.max()
        beta = np.where(keep, self.a0 * (W.T @ Bv[ri]) / np.where(keep, mu, 1.0), 0.0)
        G = np.zeros((J, nx + 2))
        for j in range(1, J + 1):
            G[j - 1, ri] = W @ (beta * s2 ** j / math.factorial(2 * j))
        d1 = lambda f: np.gradient(f, h, axis=-1, edge_order=2)
        Gp = d1(G)
        Gpp = d1(Gp)
        self.tab = [torch.tensor(a) for a in (G, Gp, Gpp, d1(Gpp))]

    def _rows(self, x, f, df):
        """Cubic Hermite interpolation at x [N, 1] of the rows of f [J, nx + 2] with slopes df, as [N, J]."""
        s = (x / self.h).clamp(0.0, self.nx + 1.0)
        i = torch.floor(s).long().clamp(max=self.nx).reshape(-1)
        w = s - i.to(x.dtype).reshape(-1, 1)
        w2, w3 = w * w, w * w * w
        return ((2 * w3 - 3 * w2 + 1) * f[:, i].T + (w3 - 2 * w2 + w) * self.h * df[:, i].T
                + (-2 * w3 + 3 * w2) * f[:, i + 1].T + (w3 - w2) * self.h * df[:, i + 1].T)

    def primitives(self, X):
        ph, gam = self.phys, self.gam
        t, x, y = X[:, 0:1], X[:, 1:2], X[:, 2:3]
        c, s = torch.cos(self.k * y + self.phi), torch.sin(self.k * y + self.phi)
        G, Gx = self._rows(x, self.tab[0], self.tab[1]), self._rows(x, self.tab[1], self.tab[2])
        e = 2.0 * torch.arange(1, self.J + 1, dtype=X.dtype)

        def tp(order):  # d^order/dt^order of t^e, [N, J]
            cf = torch.ones_like(e)
            for o in range(order):
                cf = cf * (e - o)
            return cf * t ** (e - order).clamp(min=0) * ((e - order) >= 0)

        Z = self.a0 + (tp(0) * G).sum(1, keepdim=True)
        Zt, Ztt, Zttt = ((tp(o) * G).sum(1, keepdim=True) for o in (1, 2, 3))
        Ztx, Zttx, Ztttx = ((tp(o) * Gx).sum(1, keepdim=True) for o in (1, 2, 3))
        p0 = torch.exp(ph.mean_log_pressure(x))
        Yb = 0.5 * (1.0 + torch.tanh((x - self.x0) / ph.delta))
        Rb = Yb * ph.R_h + (1.0 - Yb) * ph.R_l
        rhob, dlnp = p0 / (Rb * ph.T0), ph.gx / (Rb * ph.T0)
        P = -(rhob / self.k ** 2) * (Zttx + Ztt * dlnp / gam)
        Pt = -(rhob / self.k ** 2) * (Ztttx + Zttt * dlnp / gam)
        div = -(Pt / p0 + Zt * dlnp) / gam
        p = p0 + c * P
        Y = 0.5 * (1.0 + torch.tanh((x - self.x0 - c * Z) / ph.delta))
        T = ph.T0 * (p / torch.exp(ph.mean_log_pressure(x - c * (Z - self.a0)))) ** ((gam - 1.0) / gam)
        R = Y * ph.R_h + (1.0 - Y) * ph.R_l
        return p / (R * T), c * Zt, (s / self.k) * (div - Ztx), p, Y


class _BalancedStart(D.FrozenModel):
    """The initial state with u = a_bal t, the balanced start of linear theory (a_bal from the nearest x face)."""

    def __init__(self, phys):
        super().__init__(phys)
        bal = D.balanced_acceleration(phys)
        self.ax = torch.tensor(bal["a_x"])
        self.hx, self.hy, self.ny = phys.Lx / bal["xc"].size, phys.Ly / bal["y"].size, bal["y"].size

    def primitives(self, X):
        rho, _, v, p, Y = super().primitives(X)
        i = (torch.round(X[:, 1] / self.hx).long() - 1).clamp(0, self.ax.shape[0] - 1)
        j = torch.round(X[:, 2] / self.hy).long() % self.ny
        return rho, X[:, 0:1] * self.ax[i, j].reshape(-1, 1), v, p, Y


def _load_probe():
    spec = importlib.util.spec_from_file_location("growth_probe", ROOT / "scripts" / "growth_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- growth score of known fields ----
def test_growth_score_of_the_frozen_state_is_rms_ln_cosh():
    times = (3.0, 6.0, 9.0)
    phys = _phys(0.05, 9.0)
    J, parts = E.growth_score(D.FrozenModel(phys), phys, times)
    g = E.growth_rate(phys, 4)
    want = math.sqrt(np.mean([math.log(math.cosh(g * t)) ** 2 for t in times]))
    assert abs(J - want) < 1e-12, (J, want)
    assert parts["drift"] == 0.0 and parts["growth_rms"] == J and parts["times"] == list(times)
    assert parts["modes"]["4"]["ratio"] == [1.0, 1.0, 1.0]
    assert 0.12 < g < 0.13  # 0.1274 for the diffuse profile
    # several modes, weighted by their initial amplitudes
    mm = [list(m) for m in IC_CASES["mm"]]
    phys = _phys(0.0, 10.0, modes=mm)
    J, parts = E.growth_score(D.FrozenModel(phys), phys, (5.0, 10.0))
    num = sum(abs(a) * sum(math.log(math.cosh(E.growth_rate(phys, m) * t)) ** 2 for t in (5.0, 10.0))
              for m, a, _ in mm)
    want = math.sqrt(num / (2 * sum(abs(a) for _, a, _ in mm)))
    assert abs(J - want) < 1e-12 and parts["drift"] == 0.0 and sorted(parts["modes"]) == ["2", "3", "5", "7"]
    # a NaN in the total or the heavy-fluid mass gives a NaN score
    phys = _phys(0.05, 9.0)
    amp = np.zeros((3, 8))
    amp[:, 4] = (0.05, 0.055, 0.065)
    for M, Mh in (((1.0, np.nan, 1.0), (1.0, 1.0, 1.0)), ((1.0, 1.0, 1.0), (1.0, np.nan, 1.0))):
        J, parts = E.growth_terms(phys, (0.0, 3.0, 6.0), amp, M, Mh)
        assert math.isnan(J) and math.isnan(parts["drift"]), (M, Mh, J)


def test_growth_score_of_linear_theory_is_near_zero():
    # a0 = 1e-3 is the linear limit, in which the shift of the tanh profile stays small against Delta. The higher
    # eigenmodes of the diffuse profile keep J slightly above 0, which the bound of 0.01 allows.
    phys = _phys(1e-3, 20.0)
    lt = _LinearTheory(phys)
    for times in ((3.0, 6.0, 9.0), (5.0, 10.0, 15.0, 20.0)):
        J, parts = E.growth_score(lt, phys, times)
        J_frozen, _ = E.growth_score(D.FrozenModel(phys), phys, times)
        assert J <= 0.01 and J < 0.02 * J_frozen, (times, J, J_frozen, parts)
        assert parts["drift"] < 1e-5 and parts["n_pts"] == 70
        assert all(1.0 < r for r in parts["modes"]["4"]["ratio"])
    # the same ratios at a0 = 1e-4, but not at a0 = 1e-2
    r3 = E.growth_score(lt, phys, (10.0, 20.0))[1]["modes"]["4"]["ratio"]
    for a0, close in ((1e-4, True), (1e-2, False)):
        ph = _phys(a0, 20.0)
        r = E.growth_score(_LinearTheory(ph), ph, (10.0, 20.0))[1]["modes"]["4"]["ratio"]
        assert np.allclose(r, r3, rtol=2e-3, atol=0.0) == close, (a0, r, r3)


# ---- start diagnostics ----
def test_start_diagnostics_of_the_frozen_and_the_balanced_start():
    phys = _phys(0.05, 9.0)
    pts = D.interface_points(phys)
    (xb, yb), (xs, ys) = pts["bubble"], pts["spike"]
    assert abs(yb - math.pi / 8) < 1e-12 and abs(ys - 3 * math.pi / 8) < 1e-12
    assert abs(xb - (0.5 * phys.Lx + 0.05)) < 1e-12 and abs(xs - (0.5 * phys.Lx - 0.05)) < 1e-12
    a_ic = D.exact_start(phys, [xb, xs], [yb, ys])
    # exact start (1 - rho_bar/rho) g_x, with rho_bar the y-average of the initial density at that height
    yq = torch.arange(2048, dtype=torch.float64).reshape(-1, 1) * (phys.Ly / 2048)
    for a, (x, y) in zip(a_ic, ((xb, yb), (xs, ys))):
        rbar = phys.initial_state(torch.full_like(yq, x), yq)[0].mean().item()
        rho = phys.initial_state(torch.tensor([[x]], dtype=torch.float64), torch.tensor([[y]], dtype=torch.float64))[0]
        assert abs(a - (1.0 - rbar / rho.item()) * phys.gx) < 1e-3 * abs(a)  # error of the ln p0 table
    assert a_ic[0] > 0 > a_ic[1]  # light fluid rises at the bubble, heavy falls at the spike
    # the balanced acceleration is discretely divergence-free with no flux through the walls
    bal = D.balanced_acceleration(phys)
    nx, ny = bal["xc"].size, bal["y"].size
    ax = np.concatenate([np.zeros((1, ny)), bal["a_x"], np.zeros((1, ny))])
    div = (ax[1:] - ax[:-1]) / (phys.Lx / nx) + (bal["a_y"] - np.roll(bal["a_y"], 1, 1)) / (phys.Ly / ny)
    assert np.abs(div).max() < 1e-8 * np.abs(bal["a_x"]).max() * nx / phys.Lx
    # frozen state: u_t = 0 and loss ratio 1 in every quarter
    # balanced start: c_a = 1 and the right signs
    fz = D.initial_acceleration(D.FrozenModel(phys), phys)
    assert fz["c_a"] == 0.0 and all(p["u_t"] == 0.0 and not p["sign_ok"] for p in fz["points"].values())
    rows = D.quarter_losses(D.FrozenModel(phys), phys, n=1024)
    assert [r["t0"] for r in rows] == [0.0, 2.25, 4.5, 6.75] and all(r["ratio"] == 1.0 for r in rows)
    assert all(3e-4 < r["frozen"] < 1.2e-3 for r in rows)  # about 6e-4 at a0 = 0.05
    bs = D.initial_acceleration(_BalancedStart(phys), phys)
    assert abs(bs["c_a"] - 1.0) < 1e-12 and abs(bs["corr"] - 1.0) < 1e-12
    assert all(p["sign_ok"] for p in bs["points"].values()) and bs["ic_pressure"] == "mean"
    for name in ("bubble", "spike"):
        p = bs["points"][name]
        assert abs(p["u_t"] - p["a_bal"]) < 0.15 * abs(p["a_bal"])  # nearest face against interpolation
        assert abs(p["a_bal"]) < abs(p["a_ic"])  # the balanced start is the gentler one at the tips
        assert p["a_bal"] * p["a_ic"] > 0  # same sign with the 'mean' IC pressure
    # with the per-column pressures, the exact start is 0 ('consistent') or has one sign at both points ('harmonic'), so
    # the sign is judged against the balanced acceleration
    for icp in ("consistent", "harmonic"):
        ph = _phys(0.05, 9.0, ic_pressure=icp)
        bs = D.initial_acceleration(_BalancedStart(ph), ph)
        pb, ps = bs["points"]["bubble"], bs["points"]["spike"]
        assert bs["ic_pressure"] == icp and abs(bs["c_a"] - 1.0) < 1e-12
        assert pb["sign_ok"] and ps["sign_ok"] and pb["a_bal"] > 0 > ps["a_bal"], bs
        if icp == "consistent":
            assert abs(pb["a_ic"]) < 1e-12 and abs(ps["a_ic"]) < 1e-12
        fz = D.initial_acceleration(D.FrozenModel(ph), ph)
        assert not any(p["sign_ok"] for p in fz["points"].values())


# ---- scripts/growth_probe.py ----
def test_growth_probe_adds_drift_start_quarter_losses_score_and_json():
    d = _tmp()
    try:
        cfg = override(preset("linear_enhanced", "smoke"),
                       **{"physics.t_max": 4.0, "physics.modes": [[4, 0.05, PHASE]], "model.width": 16,
                          "model.depth": 2, "train.epochs": 4, "train.threads": 2})
        Trainer(cfg, run_dir=d, verbose=False).fit()
        gp = _load_probe()
        out = d / "probe" / "probe.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            gp.main([str(d), "--nt", "3", "--resid", "--n-resid", "512", "--threads", "2", "--json", str(out)])
        lines = buf.getvalue().splitlines()
        # the growth table, then the mass drifts, the start, the loss ratios, and the score
        assert lines[0] == f"== {d.name} (final)"
        assert lines[1] == "   t        " + " ".join(f"{v:7.1f}" for v in (0.0, 2.0, 4.0))
        assert lines[2].startswith("   h        ") and lines[3].startswith("   a4/a0    ")
        assert lines[4].startswith("   cosh4    ") and " G = " in lines[4]
        for i, label in enumerate(("   M drift% ", "   Mh drift%", "   u_t(0)   bubble", " " * 12 + "spike",
                                   "   c_a      ", "   L/L_f    [0, 1) ", "   J        ")):
            assert lines[5 + i].startswith(label), (label, lines[5 + i])
        assert "(1 - rho_bar/rho) g" in lines[7] and "(1 - rho_bar/rho) g" in lines[8]  # label of the 'mean' pressure
        res = json.loads(out.read_text())["runs"][0]
        assert res["t"] == [0.0, 2.0, 4.0] and res["mass_drift"][0] == 0.0 and len(res["Mh_drift"]) == 3
        assert len(res["resid"]) == 4 and all(r["frozen"] > 0 and r["loss"] > 0 for r in res["resid"])
        assert set(res["ut0"]["points"]) == {"bubble", "spike"} and math.isfinite(res["ut0"]["c_a"])
        # the score is evaluate.growth_score of the same model at the same times
        cfg2, model = load_model(d)
        J, _ = E.growth_score(model, cfg2.physics, (2.0, 4.0))
        assert abs(res["score"]["score"] - J) < 1e-9
        # t = 0 and the score times are added to the probe times
        o = gp.probe(d, n=40, times=[1.0, 3.0], score_times=[4.0], accel=False)
        assert list(o["t"]) == [0.0, 1.0, 3.0, 4.0] and o["score"]["times"] == [4.0] and "ut0" not in o
        # with a per-column IC pressure, the reference is labeled 'exact start'
        o = gp.probe(d, n=40, times=[2.0])
        o["ut0"]["ic_pressure"] = "consistent"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            gp.report(o)
        ut = [ln for ln in buf.getvalue().splitlines() if " y = " in ln]
        assert len(ut) == 2 and all("exact start" in ln and "rho_bar" not in ln for ln in ut), ut
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- python -m rtpinn bayesopt ----
def test_bayesopt_folders_trial_names_and_configurations():
    args = build_parser().parse_args(["bayesopt"])
    assert (args.objective, args.times, args.fit_schedule, args.tag, args.set, args.root) == \
        ("loss", None, False, "", None, "results/bayesopt")
    out, prefix = _bo_paths(args)
    assert out == Path("results/bayesopt") / "enhanced_local" and prefix == "bo_enhanced_local"
    ref = override(preset("enhanced", "local"), **{"model.width": 64, "model.depth": 4})
    ref.name, ref.out_root = "bo_enhanced_local_w64_d4", str(out / "runs")
    assert _bo_trial_cfg(args, (64, 4), out, prefix).to_dict() == ref.to_dict()
    # --tag and --root give a new folder and new names, and --set applies to all but the width and depth of a trial
    args = build_parser().parse_args(["bayesopt", "--tag", "g1", "--root", "X", "--threads", "3",
                                      "--set", "train.lr=0.002", "model.width=999", "physics.t_max=9.0"])
    out, prefix = _bo_paths(args)
    assert out == Path("X") / "enhanced_local_g1" and prefix == "bo_enhanced_local_g1"
    cfg = _bo_trial_cfg(args, (64, 4), out, prefix)
    assert (cfg.train.lr, cfg.model.width, cfg.model.depth, cfg.physics.t_max, cfg.train.threads) == (0.002, 64, 4, 9.0, 3)
    assert cfg.name == "bo_enhanced_local_g1_w64_d4" and cfg.out_root == str(Path("X") / "enhanced_local_g1" / "runs")


def test_smoke_bayesopt_with_the_growth_objective_writes_under_its_tag():
    root, tag = _tmp(), "t1"
    try:
        modes = [[4, 0.05, PHASE]]
        argv = ["bayesopt", "--base", "linear_enhanced", "--scale", "smoke", "--budget-s", "4", "--n-init", "1",
                "--n-iter", "1", "--objective", "growth", "--fit-schedule", "--times", "1.5,3", "--threads", "2",
                "--tag", tag, "--root", str(root), "--device", "cpu",
                "--set", "physics.t_max=3.0", f"physics.modes={modes}", "train.n_pde=128"]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        out = root / f"linear_enhanced_smoke_{tag}"
        hist = json.loads((out / "history.json").read_text())["history"]
        assert [h["stage"] for h in hist] == ["init", "bo0"] and not any(h["failed"] for h in hist), hist
        assert (hist[0]["width"], hist[0]["depth"]) == (32, 2)
        assert "s per epoch ->" in buf.getvalue()
        settings = json.loads((out / "bo_settings.json").read_text())
        assert settings["objective"] == "growth" and settings["tag"] == tag and settings["fit_schedule"] is True
        for h in hist:
            run = out / "runs" / f"bo_linear_enhanced_smoke_{tag}_w{h['width']}_d{h['depth']}"
            cfg = RunCfg.load(run / "config.json")
            fit = json.loads((run / "fit_schedule.json").read_text())
            assert fit["epochs"] == int(0.85 * 4 / fit["s_per_epoch"]) and fit["timed_epochs"] == 10
            assert (cfg.train.epochs, cfg.train.lr_warmup) == (fit["epochs"], min(50, fit["epochs"] // 20))
            assert (cfg.model.width, cfg.model.depth) == (h["width"], h["depth"])
            assert cfg.physics.t_max == 3.0 and cfg.physics.modes == modes and cfg.train.n_pde == 128
            assert cfg.train.threads == 2 and cfg.train.horizon == preset("linear_enhanced", "smoke").train.horizon
            gs = json.loads((run / "growth_score.json").read_text())
            assert abs(gs["score"] - h["value"]) < 1e-12 and gs["times"] == [1.5, 3.0]
            assert 0 < gs["epochs_done"] <= cfg.train.epochs
            # a resumed trial reuses the fitted schedule
            cfg_again, fit_again = fit_schedule(_bo_trial_cfg(build_parser().parse_args(argv),
                                                              (h["width"], h["depth"]), out,
                                                              f"bo_linear_enhanced_smoke_{tag}"), 4.0, run)
            assert fit_again == fit and cfg_again.train.epochs == cfg.train.epochs
        # nothing is written to results/bayesopt, and a second call resumes the history without training
        assert not (ROOT / "results" / "bayesopt" / f"linear_enhanced_smoke_{tag}").exists()
        with contextlib.redirect_stdout(io.StringIO()):
            main(argv)
        assert json.loads((out / "history.json").read_text())["history"] == hist
    finally:
        shutil.rmtree(root, ignore_errors=True)


class _StubTrainer:
    """Stand-in for Trainer that does not train (cmd_bayesopt reads model, epoch, and wall)."""

    def __init__(self, cfg, run_dir=None, device="cpu", verbose=True):
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        self.model, self.epoch, self.wall = None, cfg.train.epochs, 0.0

    def fit(self, **kw):
        return self


@contextlib.contextmanager
def _stubbed_bo(values):
    """Let bayesopt use the stub trainer and take the growth scores from `values` in turn (nan fails the trial)."""
    import rtpinn.train as T
    seq = iter(values)

    def score(model, phys, times, **kw):
        J = next(seq)
        return J, {"score": J, "times": sorted(times)}

    old = T.Trainer, E.growth_score
    T.Trainer, E.growth_score = _StubTrainer, score
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        T.Trainer, E.growth_score = old


def _exit_message(argv):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            main(argv)
    except SystemExit as exc:
        return str(exc)
    return None


def test_bayesopt_never_ranks_a_failed_growth_trial_best_and_checks_resumes():
    # with scores above 1, a failed trial takes the worst score + 1 and never ranks best
    vals = [float("nan"), 1.7, 2.1, 1.4, 1.25, 1.3, 1.5, 1.2]

    def objective():
        seq = iter(vals)

        def f(c):
            v = next(seq)
            if not math.isfinite(v):
                raise FloatingPointError("non-finite growth score")
            return v
        return f

    quiet = lambda *a: None                                                    # noqa: E731
    best, hist = BO.optimize(objective(), n_init=5, n_iter=3, log=quiet, fail_offset=1.0)
    ok = [h["value"] for h in hist if not h["failed"]]
    assert hist[0]["failed"] and hist[0]["value"] == max(ok) + 1.0 and len(ok) == 7
    assert not best["failed"] and best["value"] == min(ok)
    # on resume, the value of a failed trial is set again before the search continues
    hist[0]["value"] = 1.0
    best, hist2 = BO.optimize(objective(), n_init=5, n_iter=3, history=hist, log=quiet, fail_offset=1.0)
    assert hist2[0]["value"] == max(ok) + 1.0 and not best["failed"]
    # without fail_offset, a failed first trial takes the value 1 (log10 losses usually lie below it)
    best0, hist0 = BO.optimize(objective(), n_init=5, n_iter=3, log=quiet)
    assert hist0[0]["failed"] and hist0[0]["value"] == 1.0 and best0 is hist0[0]

    root = _tmp()
    try:
        # through the command line, with stubs so that nothing trains
        base = ["bayesopt", "--base", "linear_enhanced", "--scale", "smoke", "--root", str(root), "--device", "cpu",
                "--threads", "2", "--n-init", "5", "--n-iter", "2"]
        argv = base + ["--objective", "growth", "--times", "3,6,9", "--tag", "f1"]
        with _stubbed_bo(vals + [1.0] * 40):
            main(argv)
            out = root / "linear_enhanced_smoke_f1"
            H = json.loads((out / "history.json").read_text())
            ok = [h["value"] for h in H["history"] if not h["failed"]]
            assert H["history"][0]["failed"] and H["history"][0]["value"] == max(ok) + 1.0 and len(ok) == 6
            assert not H["best"]["failed"] and H["best"]["value"] == min(ok)
            # a resume with other --times or another objective stops before any training
            msg = _exit_message(base + ["--objective", "growth", "--times", "3,6", "--tag", "f1"])
            assert msg and "other settings" in msg and "times '3,6,9', now '3,6'" in msg, msg
            msg = _exit_message(base + ["--tag", "f1"])
            assert msg and "objective 'growth', now 'loss'" in msg, msg
            assert json.loads((out / "history.json").read_text()) == H
            # a history without bo_settings.json counts as a default loss search, which only the default command resumes
            legacy = root / "enhanced_local"
            legacy.mkdir()
            old = {"width": 32, "depth": 2, "value": -2.5, "stage": "init", "failed": False}
            (legacy / "history.json").write_text(json.dumps({"best": old, "history": [old]}))
            msg = _exit_message(["bayesopt", "--objective", "growth", "--root", str(root), "--n-iter", "0"])
            assert msg and "objective 'loss', now 'growth'" in msg, msg
            assert _exit_message(["bayesopt", "--root", str(root), "--n-init", "1", "--n-iter", "0"]) is None
            assert json.loads((legacy / "history.json").read_text()) == {"best": old, "history": [old]}
            assert sorted(p.name for p in legacy.iterdir()) == ["history.json"]
            # score times outside (0, t_max] stop before any training (t_max = 20 here)
            for times in ("0", "-1,3", "3,25"):
                msg = _exit_message(base + ["--objective", "growth", f"--times={times}", "--tag", "f2"])
                assert msg and "--times" in msg and "t_max = 20" in msg, (times, msg)
            assert not (root / "linear_enhanced_smoke_f2").exists()
    finally:
        shutil.rmtree(root, ignore_errors=True)
