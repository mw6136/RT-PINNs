"""The network: optional input normalization and embeddings, an MLP, and an output map to (rho, u, v, p, Y_h).

The soft map reads the raw outputs N as (ln rho, u, v, ln p, logit Y_h), with output_scaling in units of U0 for u and v
and relative to a background pressure for p. The hard map (ansatz = 'hard_ic', RTNet._hard_ic) holds the initial state
at t = 0 for any network. In time marching, each window of a chain starts from the end state of the window before it
(RTNet.set_start), and in the inverse problem, the initial interface is trainable (RTNet.set_ic).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

START_CACHE = 8  # point sets whose start state a chain window keeps


def _ic_upstream(net):
    """The IC source (RTNet.set_ic) of `net` or of an earlier window of its chain, else None."""
    seen = set()
    while net is not None and id(net) not in seen:
        seen.add(id(net))
        src = getattr(net, "_ic", None)
        if src is not None:
            return src
        net = getattr(net, "_start", None)
    return None


class AdaptiveTanh(nn.Module):
    """Layer-wise adaptive activation tanh(n a z) of Jagtap et al. (2020), with a = 1/n at the start."""

    def __init__(self, n: float, dtype=torch.float32):
        super().__init__()
        self.n = float(n)
        self.a = nn.Parameter(torch.tensor(1.0 / self.n, dtype=dtype))

    def forward(self, z):
        return torch.tanh(self.n * self.a * z)


class Sine(nn.Module):
    def __init__(self, w0: float):
        super().__init__()
        self.w0 = float(w0)

    def forward(self, z):
        return torch.sin(self.w0 * z)


class RTNet(nn.Module):
    def __init__(self, mcfg, phys, dtype=torch.float32, seed: int = 0):
        super().__init__()
        self.cfg = mcfg
        self.phys = phys
        self.output_scaling = bool(mcfg.output_scaling)
        self.periodic_y = bool(mcfg.periodic_y)
        self.ansatz = mcfg.ansatz
        self.iface = mcfg.iface_features
        if self.ansatz not in ("soft", "hard_ic"):
            raise ValueError(f"unknown ansatz {self.ansatz!r} (choose 'soft' or 'hard_ic')")
        if self.iface not in ("none", "ic", "psi"):
            raise ValueError(f"unknown iface_features {self.iface!r} (choose 'none', 'ic', or 'psi')")
        if self.iface == "psi" and self.ansatz != "hard_ic":
            raise ValueError("iface_features 'psi' needs model.ansatz = 'hard_ic': psi = x - eta0 - lambda0 phi N5 belongs "
                             "to the hard map (the soft map's Y_h = sigmoid(N5) defines no psi)")
        if mcfg.p_background not in ("smooth", "interface", "mean"):
            raise ValueError(f"unknown p_background {mcfg.p_background!r} (choose 'smooth', 'interface', or 'mean')")
        g = torch.Generator().manual_seed(int(seed))
        # > 0 in a chain window, which starts from the end state of the window before it (set_start)
        self.t_min = float(phys.t_min)
        object.__setattr__(self, "_start", None)  # not registered as a submodule (set_start)
        object.__setattr__(self, "_ic", None)  # IC source of the inverse problem, not registered either (set_ic)
        self._start_cache = []
        self.start_cache = True  # False evaluates the earlier windows at every call

        # bounds of the input normalization
        lo = torch.tensor([self.t_min, 0.0, 0.0], dtype=dtype)
        hi = torch.tensor([phys.t_max, phys.Lx, phys.Ly], dtype=dtype)
        self.register_buffer("lo", lo)
        self.register_buffer("hi", hi)

        n_in = 3
        self.fourier = bool(mcfg.fourier)
        if self.periodic_y:
            m = torch.arange(1, mcfg.periodic_modes + 1, dtype=dtype)
            self.register_buffer("wy", 2.0 * math.pi * m / phys.Ly)
            n_in = 2 + 2 * mcfg.periodic_modes  # t, x, then cos/sin of the y harmonics
        if self.fourier:
            # fixed Gaussian frequencies of [t, x, y] or [t, x, cos y, sin y], in rad per normalized unit
            s_t, s_x, s_y = (float(v) for v in mcfg.fourier_scales)
            scale = [s_t, s_x, s_y, s_y] if self.periodic_y else [s_t, s_x, s_y]
            B = torch.randn(len(scale), mcfg.fourier_features, generator=g, dtype=dtype)
            self.register_buffer("B", B * torch.tensor(scale, dtype=dtype)[:, None])
            n_in = n_in + 2 * mcfg.fourier_features
        n_embed = n_in  # input width of the psi net
        if self.iface in ("ic", "psi"):
            n_in = n_in + 2  # tanh(s), sech^2(s), s = (x - eta0(y)) / Delta or psi / Delta

        act = mcfg.activation
        width = mcfg.width
        dims = [n_in] + [width] * mcfg.depth
        self.linears = nn.ModuleList(nn.Linear(a, b, dtype=dtype) for a, b in zip(dims[:-1], dims[1:]))
        if act == "tanh":
            self.acts = nn.ModuleList(nn.Tanh() for _ in self.linears)
        elif act == "adaptive_tanh":
            self.acts = nn.ModuleList(AdaptiveTanh(mcfg.adaptive_n, dtype) for _ in self.linears)
        elif act == "sin":
            self.acts = nn.ModuleList(Sine(mcfg.siren_w0 if i == 0 else mcfg.siren_w0_hidden)
                                      for i in range(len(self.linears)))
        else:
            raise ValueError(f"unknown activation {act!r}")
        # with 'psi' features, the main net gives N1-N4 and a separate tanh net gives N5
        self.out = nn.Linear(width, 4 if self.iface == "psi" else 5, dtype=dtype)
        if self.iface == "psi":
            pdims = [n_embed] + [int(mcfg.psi_width)] * int(mcfg.psi_depth)
            self.psi_linears = nn.ModuleList(nn.Linear(a, b, dtype=dtype) for a, b in zip(pdims[:-1], pdims[1:]))
            self.psi_out = nn.Linear(pdims[-1], 1, dtype=dtype)
        self._init(act, g)

    # ---- initialization ----
    def _init(self, act, g):
        with torch.no_grad():
            for i, lin in enumerate(self.linears):
                fan_in = lin.in_features
                if act == "sin":
                    # Sitzmann et al. (2020): bound 1/n for a first layer on coordinates, else sqrt(6/n) / w
                    w = self.cfg.siren_w0 if i == 0 else self.cfg.siren_w0_hidden
                    if i == 0 and not self.fourier:
                        bound = 1.0 / fan_in
                    else:
                        bound = math.sqrt(6.0 / fan_in) / w
                    lin.weight.uniform_(-bound, bound, generator=g)
                    lin.bias.uniform_(-bound, bound, generator=g)
                elif self.cfg.init == "xavier":
                    std = math.sqrt(2.0 / (fan_in + lin.out_features))
                    lin.weight.normal_(0.0, std, generator=g)
                    lin.bias.zero_()
                else:
                    # PyTorch default (Kaiming uniform, a = sqrt(5))
                    bound = 1.0 / math.sqrt(fan_in)
                    lin.weight.uniform_(-bound, bound, generator=g)
                    lin.bias.uniform_(-bound, bound, generator=g)
            if act == "sin":
                bound = math.sqrt(6.0 / self.out.in_features) / self.cfg.siren_w0_hidden
                self.out.weight.uniform_(-bound, bound, generator=g)
                self.out.bias.uniform_(-bound, bound, generator=g)
            elif self.cfg.init == "xavier":
                std = math.sqrt(2.0 / (self.out.in_features + self.out.out_features))
                self.out.weight.normal_(0.0, std, generator=g)
                self.out.bias.zero_()
            else:
                bound = 1.0 / math.sqrt(self.out.in_features)
                self.out.weight.uniform_(-bound, bound, generator=g)
                self.out.bias.uniform_(-bound, bound, generator=g)
            if self.iface == "psi":
                # a tanh net, whatever the activation of the main net
                for lin in list(self.psi_linears) + [self.psi_out]:
                    if self.cfg.init == "xavier":
                        lin.weight.normal_(0.0, math.sqrt(2.0 / (lin.in_features + lin.out_features)), generator=g)
                        lin.bias.zero_()
                    else:
                        bound = 1.0 / math.sqrt(lin.in_features)
                        lin.weight.uniform_(-bound, bound, generator=g)
                        lin.bias.uniform_(-bound, bound, generator=g)
            k = float(self.cfg.out_init)
            if k != 1.0:
                # 0 gives N = 0, the frozen initial state under the hard map
                self.out.weight.mul_(k)
                self.out.bias.mul_(k)
                if self.iface == "psi":
                    self.psi_out.weight.mul_(k)
                    self.psi_out.bias.mul_(k)

    def slope_recovery(self):
        """Slope-recovery term 1 / mean_k exp(n a_k) of Jagtap et al. (2020), None without adaptive activations."""
        slopes = [a.n * a.a for a in self.acts if isinstance(a, AdaptiveTanh)]
        if not slopes:
            return None
        return 1.0 / torch.exp(torch.stack(slopes)).mean()

    # ---- forward ----
    def _features(self, X, y):
        """Normalized and embedded inputs without the interface features, a list of [N, k] blocks (y = X[:, 2:3])."""
        if self.cfg.input_norm:
            Z = 2.0 * (X - self.lo) / (self.hi - self.lo) - 1.0
        else:
            Z = X
        if self.periodic_y:
            ang = y * self.wy
            cy, sy = torch.cos(ang), torch.sin(ang)
            feats = [Z[:, 0:2], cy, sy]
            base = torch.cat([Z[:, 0:2], cy[:, 0:1], sy[:, 0:1]], 1)
        else:
            feats = [Z]
            base = Z
        if self.fourier:
            proj = base @ self.B
            feats += [torch.cos(proj), torch.sin(proj)]
        return feats

    def embed(self, X, start=None):
        """Input of the main net at X. `start` is a chain window's start state at X, if the caller has it already."""
        t, x, y = X[:, 0:1], X[:, 1:2], X[:, 2:3]
        feats = self._features(X, y)
        if self.iface == "psi":
            E = torch.cat(feats, 1)
            return self._psi_features(t, x, y, E, self._psi_net(E), X, start)
        if self.iface == "ic":
            # features of the initial interface, or of the interface at the start of a chain window
            if self._chained():
                s = (self._start_fields(X) if start is None else start)[0]
            else:
                s = x - self._eta0(y)
            th = torch.tanh(s / self.phys.delta)  # fixed width, also with an IC source
            feats += [th, 1.0 - th * th]
        return torch.cat(feats, 1)

    def _psi_net(self, E):
        """Raw output N5 of the psi net from the embedding E."""
        h = E
        for lin in self.psi_linears:
            h = torch.tanh(lin(h))
        return self.psi_out(h)

    def _psi_features(self, t, x, y, E, N5, X, start=None):
        """The main-net input E, tanh(psi / Delta), and sech^2(psi / Delta) of the 'psi' features."""
        if self._chained():
            psi_s = (self._start_fields(X) if start is None else start)[0]
            psi = psi_s - self.phys.lambda0 * self._phi_scalar(self._phi(t)) * N5
        else:
            psi = self._psi(x, y, self._phi_scalar(self._phi(t)), N5)
        th = torch.tanh(psi / self.phys.delta)
        return torch.cat([E, th, 1.0 - th * th], 1)

    def forward(self, X, start=None):
        """Raw outputs N1, ..., N5 at X, [N, 5] (`start` as in embed)."""
        if self.iface == "psi":
            # one evaluation of the psi net for the features and for N5
            t, x, y = X[:, 0:1], X[:, 1:2], X[:, 2:3]
            E = torch.cat(self._features(X, y), 1)
            N5 = self._psi_net(E)
            h = self._psi_features(t, x, y, E, N5, X, start)
            for lin, act in zip(self.linears, self.acts):
                h = act(lin(h))
            return torch.cat([self.out(h), N5], 1)
        h = self.embed(X, start)
        for lin, act in zip(self.linears, self.acts):
            h = act(lin(h))
        return self.out(h)

    def mass_fraction(self, X):
        """Y_h at X. With 'psi' features, it needs only the psi nets, which is cheaper than primitives(X)."""
        if self.iface == "psi":
            if self._chained():
                return torch.sigmoid(2.0 * self.level_set(X) / self.phys.delta)
            t, x, y = X[:, 0:1], X[:, 1:2], X[:, 2:3]
            N5 = self._psi_net(torch.cat(self._features(X, y), 1))
            return torch.sigmoid(2.0 * self._psi(x, y, self._phi_scalar(self._phi(t)), N5) / self._delta0())
        return self.primitives(X)[4]

    def level_set(self, X):
        """Level set psi of the hard map at X, with the interface at psi = 0 and Y_h = sigmoid(2 psi / Delta).
        With 'psi' features, only the psi nets are evaluated, also those of the earlier windows of a chain."""
        if self.ansatz != "hard_ic":
            raise ValueError("level_set belongs to the hard map (model.ansatz = 'hard_ic')")
        t, x, y = X[:, 0:1], X[:, 1:2], X[:, 2:3]
        phs = self._phi_scalar(self._phi(t))
        if self.iface == "psi":
            N5 = self._psi_net(torch.cat(self._features(X, y), 1))
            if self._chained():
                return self.start_level_set(X) - self.phys.lambda0 * phs * N5
        elif self._chained():
            start = self._start_fields(X)  # also used by the 'ic' features
            return start[0] - self.phys.lambda0 * phs * self.forward(X, start)[:, 4:5]
        else:
            N5 = self.forward(X)[:, 4:5]
        return self._psi(x, y, phs, N5)

    # ---- start state of a chain window ----
    def set_start(self, start):
        """Start this chain window from the end state of the window before it, the network `start` (None detaches it).
        `start` is frozen and not a submodule, so parameters(), state_dict(), and .to() do not include it."""
        if start is not None:
            if self.ansatz != "hard_ic" or getattr(start, "ansatz", None) != "hard_ic":
                raise ValueError("a chain window and its start need model.ansatz = 'hard_ic'")
            if self._ic is not None:
                raise ValueError("this network takes its initial state from an IC source (set_ic, the inverse problem), "
                                 "which belongs to window 0: it cannot have a start")
            if _ic_upstream(start) is not None:
                raise ValueError("the start (or an earlier window) takes its initial state from an IC source (set_ic, the "
                                 "inverse problem), which supports no chain windows")
            if not self.t_min:
                raise ValueError("only a chain window with physics.t_min > 0 has a start (window 0 starts from the IC)")
            if abs(float(start.phys.t_max) - self.t_min) > 1e-12 * max(1.0, abs(self.t_min)):
                raise ValueError(f"the start ends at t = {start.phys.t_max:g}, not at this window's t_min = {self.t_min:g}")
            a, b = dict(self.phys.to_dict()), dict(start.phys.to_dict())
            diff = sorted(k for k in a if k not in ("t_min", "t_max") and a[k] != b.get(k))
            if diff:
                raise ValueError(f"the start has other physics: {', '.join(diff)}")
            if start.lo.dtype != self.lo.dtype:
                raise ValueError(f"the start has dtype {start.lo.dtype}, this window {self.lo.dtype} (train.dtype must be "
                                 "the same in every window)")
            for p in start.parameters():
                p.requires_grad_(False)
        object.__setattr__(self, "_start", start)
        self._start_cache = []

    @property
    def start(self):
        """The previous chain window (set_start), or None."""
        return self._start

    def _chained(self):
        """True for a chain window. Raises if the start is missing or takes the initial state from an IC source."""
        if self._start is not None:
            if _ic_upstream(self._start) is not None:
                raise RuntimeError("the start (or an earlier window) of this chain window takes its initial state from "
                                   "an IC source (set_ic, the inverse problem), which supports no chain windows")
            return True
        if self.t_min:
            raise RuntimeError(f"a chain window (physics.t_min = {self.t_min:g} > 0) starts from the previous window: load "
                               "it with rtpinn.chain (load_chain, load_window) or give it its start with set_start")
        return False

    def clear_start_cache(self):
        """Forget the cached start states, needed only if the weights of the start change after use."""
        self._start_cache = []

    def _start_X(self, xy):
        """Points (t_min, x, y) for xy [N, 2], with the autograd graph of xy."""
        return torch.cat([torch.full_like(xy[:, :1], self.t_min), xy], 1)

    def start_level_set(self, X):
        """Level set of the start state at the (x, y) of X."""
        return self._start.level_set(self._start_X(X[:, 1:3]))

    def start_primitives(self, X):
        """(rho, u, v, p, Y_h) of the start state at the (x, y) of X, the initial condition of a chain window."""
        return self._closure(*self._start_fields(X))

    def _start_fields(self, X):
        """Start state (psi_s, T_s, ln p_s, u_s, v_s) of a chain window at the (x, y) of X, each [N, 1].
        With start_cache, it is linear in x and y, with the cached values and first derivatives of each point.
        Viscous residuals need second derivatives, so they evaluate the earlier windows at every call."""
        if self._start is None:
            self._chained()  # raises for a window without its start
            raise RuntimeError("not a chain window: no start state")
        need = torch.is_grad_enabled() and X.requires_grad
        if not self.start_cache or (need and self.phys.viscous):
            return self._start.hard_state(self._start_X(X[:, 1:3]))
        xy = X[:, 1:3].detach()
        V, G = self._start_lookup(xy, need)
        if not need:
            return tuple(V[:, i:i + 1] for i in range(5))
        d = X[:, 1:3] - xy  # 0, with derivative 1 in x and y
        F = V + d[:, 0:1] * G[:, :, 0] + d[:, 1:2] * G[:, :, 1]
        return tuple(F[:, i:i + 1] for i in range(5))

    def _start_lookup(self, xy, need):
        """Values [N, 5] and, if `need`, (x, y) derivatives [N, 5, 2] of the start state at xy [N, 2], cached."""
        cache = self._start_cache
        for i, (k, V, G) in enumerate(cache):
            if k.shape == xy.shape and k.dtype == xy.dtype and k.device == xy.device and torch.equal(k, xy):
                if G is not None or not need:
                    cache.insert(0, cache.pop(i))
                    return V, G
                cache.pop(i)  # values only, computed again with the derivatives
                break
        if need:
            with torch.enable_grad():
                xyg = xy.clone().requires_grad_(True)
                st = self._start.hard_state(self._start_X(xyg))
                G = torch.stack([self._d_xy(s, xyg, i < 4) for i, s in enumerate(st)], 1)
        else:
            with torch.no_grad():
                st = self._start.hard_state(self._start_X(xy))
            G = None
        V = torch.cat([s.detach() for s in st], 1)
        cache.insert(0, (xy.clone(), V, G))
        del cache[START_CACHE:]
        return V, G

    @staticmethod
    def _d_xy(s, xy, retain):
        """Derivatives of s [N, 1] in x and y at every point, [N, 2] (0 without a graph)."""
        if not s.requires_grad:
            return torch.zeros_like(xy)
        g = torch.autograd.grad(s, xy, torch.ones_like(s), retain_graph=retain, allow_unused=True)[0]
        return torch.zeros_like(xy) if g is None else g.detach()

    # ---- initial state and output maps ----
    def set_ic(self, src):
        """Take eta0(y), Delta, and ln p0(x) of the hard map from `src`, the trainable interface of the inverse problem.
        `src` has the methods eta(y), delta(), and log_p0(x) and, like a start, is not a submodule. None detaches it.
        Only with model.hard_p0 and without time marching."""
        if src is not None:
            if self.ansatz != "hard_ic":
                raise ValueError("set_ic needs model.ansatz = 'hard_ic' (the soft map holds no initial interface)")
            if self.cfg.hard_p0 is not True:
                raise ValueError("set_ic needs model.hard_p0 = True: without it, p(t = 0) = p0(x) exp(pressure_scale "
                                 "N4) depends on the network, not on the IC source alone")
            if self.t_min or self._start is not None:
                raise ValueError("set_ic belongs to window 0 (physics.t_min = 0, no start): a chain window starts from "
                                 "the previous window's state")
        object.__setattr__(self, "_ic", src)

    @property
    def ic(self):
        """The IC source of the inverse problem (set_ic), or None."""
        return self._ic

    def _eta0(self, y):
        """Initial interface eta0(y), from the physics or from the IC source."""
        return self.phys.eta(y) if self._ic is None else self._ic.eta(y)

    def _delta0(self):
        """Initial interface thickness Delta, from the physics or from the IC source."""
        return self.phys.delta if self._ic is None else self._ic.delta()

    def _lnp0(self, x):
        """ln p0(x) of the 'mean' initial pressure, from the physics or from the IC source."""
        return self.phys.mean_log_pressure(x) if self._ic is None else self._ic.log_p0(x)

    def background_pressure(self, x):
        """Background pressure p_b(x) of the soft map (model.p_background)."""
        kind = self.cfg.p_background
        if kind == "smooth":
            return self.phys.smooth_background_pressure(x)
        if kind == "mean":
            return torch.exp(self.phys.mean_log_pressure(x))
        return self.phys.background_pressure(x)

    def _phi(self, t):
        """Time factor phi = 1 - exp(-(t - t_min) / ic_tau) of the hard map."""
        if self.t_min:
            t = t - self.t_min
        return -torch.expm1(-t / float(self.cfg.ic_tau))

    def _phi_scalar(self, phi):
        """phi^q for psi, T, and p. With q = 2, their time derivatives vanish at the start, as in a fluid at rest."""
        q = float(self.cfg.scalar_phi_power)
        return phi if q == 1.0 else phi ** q

    def _psi(self, x, y, phs, N5):
        """Level set psi = x - eta0(y) - lambda0 phs N5 of the hard map, with phs = phi^q."""
        ph = self.phys
        return x - self._eta0(y) - ph.lambda0 * phs * N5

    def hard_state(self, X):
        """(psi, T, ln p, u, v) of the hard map at X, each [N, 1]. At t_max, it starts the next chain window."""
        if self.ansatz != "hard_ic":
            raise ValueError("hard_state belongs to the hard map (model.ansatz = 'hard_ic')")
        if self._chained():
            start = self._start_fields(X)  # shared by the features and the map
            return self._chain_state(X, self.forward(X, start), start)
        N = self.forward(X)
        ph, c = self.phys, self.cfg
        t, x, y = X[:, 0:1], X[:, 1:2], X[:, 2:3]
        phi = self._phi(t)
        phs = self._phi_scalar(phi)
        psi = x - self._eta0(y) - ph.lambda0 * phs * N[:, 4:5]
        T = ph.T0 * torch.exp(float(c.temp_scale) * phs * N[:, 0:1])
        lnp = float(c.pressure_scale) * N[:, 3:4]
        if c.hard_p0:
            lnp = phs * lnp
        lnp = self._lnp0(x) + lnp
        wall = 4.0 * x * (ph.Lx - x) / ph.Lx ** 2
        return psi, T, lnp, ph.U0 * phi * wall * N[:, 1:2], ph.U0 * phi * N[:, 2:3]

    def _chain_state(self, X, N, start):
        """hard_state of a chain window, the start state plus a change by the network that vanishes at t_min.
        Here, p takes the factor phi^q also without model.hard_p0."""
        ph, c = self.phys, self.cfg
        psi_s, T_s, lnp_s, u_s, v_s = start
        x = X[:, 1:2]
        phi = self._phi(X[:, 0:1])
        phs = self._phi_scalar(phi)
        psi = psi_s - ph.lambda0 * phs * N[:, 4:5]
        T = T_s * torch.exp(float(c.temp_scale) * phs * N[:, 0:1])
        lnp = lnp_s + phs * (float(c.pressure_scale) * N[:, 3:4])
        wall = 4.0 * x * (ph.Lx - x) / ph.Lx ** 2
        return psi, T, lnp, u_s + ph.U0 * phi * wall * N[:, 1:2], v_s + ph.U0 * phi * N[:, 2:3]

    def _closure(self, psi, T, lnp, u, v):
        """Primitives (rho, u, v, p, Y_h) of a chain window from (psi, T, ln p, u, v)."""
        Y = torch.sigmoid(2.0 * psi / self.phys.delta)
        p = torch.exp(lnp)
        R, _, _ = self.phys.mixture(Y)
        return p / (R * T), u, v, p, Y

    def _hard_ic(self, X, N):
        """Hard map with phi = 1 - exp(-t / ic_tau) and q = scalar_phi_power: psi = x - eta0(y) - lambda0 phi^q N5,
        Y_h = sigmoid(2 psi / Delta), T = T0 exp(temp_scale phi^q N1), p = p0(x) exp(pressure_scale phi^q N4),
        rho = p / (R T), u = U0 phi 4 x (Lx - x) / Lx^2 N2, v = U0 phi N3. Without hard_p0, p has no factor phi^q."""
        ph, c = self.phys, self.cfg
        t, x, y = X[:, 0:1], X[:, 1:2], X[:, 2:3]
        phi = self._phi(t)
        phs = self._phi_scalar(phi)  # phi^q
        psi = x - self._eta0(y) - ph.lambda0 * phs * N[:, 4:5]
        Y = torch.sigmoid(2.0 * psi / self._delta0())  # = (1 + tanh(psi / Delta)) / 2
        T = ph.T0 * torch.exp(float(c.temp_scale) * phs * N[:, 0:1])
        lnp = float(c.pressure_scale) * N[:, 3:4]
        if c.hard_p0:
            lnp = phs * lnp
        p = torch.exp(self._lnp0(x) + lnp)
        R, _, _ = ph.mixture(Y)  # mixture gas constant
        rho = p / (R * T)
        wall = 4.0 * x * (ph.Lx - x) / ph.Lx ** 2  # u = 0 on both walls
        u = ph.U0 * phi * wall * N[:, 1:2]
        v = ph.U0 * phi * N[:, 2:3]
        return rho, u, v, p, Y

    def primitives(self, X, raw=None):
        if self.ansatz == "hard_ic" and self._chained():
            # one evaluation of the start state for the features and the map
            start = self._start_fields(X)
            return self._closure(*self._chain_state(X, self.forward(X, start) if raw is None else raw, start))
        raw = self.forward(X) if raw is None else raw
        if self.ansatz == "hard_ic":
            return self._hard_ic(X, raw)
        rho = torch.exp(raw[:, 0:1])
        Y = torch.sigmoid(raw[:, 4:5])
        if self.output_scaling:
            U0 = self.phys.U0
            u, v = U0 * raw[:, 1:2], U0 * raw[:, 2:3]
            p = self.background_pressure(X[:, 1:2]) * torch.exp(self.cfg.pressure_scale * raw[:, 3:4])
        else:
            u, v = raw[:, 1:2], raw[:, 2:3]
            p = torch.exp(raw[:, 3:4])
        return rho, u, v, p, Y

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
