"""The 2-D, compressible, two-species Rayleigh-Taylor problem: constants, initial state, and PDE residuals.

x is vertical (walls at 0 and Lx, gravity gx < 0, heavy fluid on top), y is periodic, and q = (rho, u, v, p, Y_h).
The mixture has R = Y_h R_h + Y_l R_l, mass-weighted cp and cv, gamma = cp / cv, p = rho R T, and
E = p / (gamma - 1) + rho (u^2 + v^2) / 2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import torch

_MEAN_P_CACHE = {}  # tables of mean_log_pressure_table for fixed interfaces


@dataclass
class Physics:
    # gas and gravity
    gx: float = -0.01
    mw_h: float = 3.0
    mw_l: float = 1.0
    R_univ: float = 1.0
    cp_h: float = 1.4
    cv_h: float = 1.0
    cp_l: float = 1.4
    cv_l: float = 1.0
    T0: float = 1.0
    p_ref: float = 1.0
    # domain
    Lx: float = 2.8 * math.pi
    Ly: float = 2.0 * math.pi
    t_max: float = 100.0
    # start of the time domain, > 0 only in the later windows of a time-marching chain
    t_min: float = 0.0
    # interface eta(y) = Lx/2 + sum a cos(2 pi n y / Ly + phi) over the modes [n, a, phi], by default 0.5 sin(4 y)
    modes: list = field(default_factory=lambda: [[4, 0.5, -math.pi / 2]])
    delta: float = 2.0 * 2.8 * math.pi / 256.0  # interface thickness, 2 Lx / 256
    # initial pressure: 'mean' is p0(x) from the y-averaged density, without a lateral gradient (p_ref at Lx/2),
    # 'consistent' is hydrostatic in every column (p_ref at eta(y)), and 'harmonic' is the same for a mixture with
    # 1/R = Y_h / R_h + Y_l / R_l, which does not balance rho g inside the interface
    ic_pressure: str = "mean"
    # transport, used only with viscous = True
    viscous: bool = False
    Re: float = 1000.0
    Pr: float = 0.71
    # walls: 'noslip' (u = v = 0) or 'nopenetration' (u = 0)
    wall_bc: str = "noslip"

    # ---- derived constants ----
    @property
    def R_h(self) -> float:
        return self.R_univ / self.mw_h

    @property
    def R_l(self) -> float:
        return self.R_univ / self.mw_l

    @property
    def rho_h(self) -> float:
        return self.p_ref / (self.R_h * self.T0)

    @property
    def rho_l(self) -> float:
        return self.p_ref / (self.R_l * self.T0)

    @property
    def At(self) -> float:
        return (self.rho_h - self.rho_l) / (self.rho_h + self.rho_l)

    @property
    def k_dominant(self) -> float:
        n = max(self.modes, key=lambda m: abs(m[1]))[0]
        return 2.0 * math.pi * n / self.Ly

    @property
    def lambda0(self) -> float:
        return 2.0 * math.pi / self.k_dominant

    @property
    def U0(self) -> float:
        """Velocity scale sqrt(At g lambda0)."""
        return math.sqrt(self.At * abs(self.gx) * self.lambda0)

    @property
    def mu(self) -> float:
        """Viscosity from Re = rho_c U0 lambda0 / mu with rho_c = (rho_h + rho_l) / 2."""
        rho_c = 0.5 * (self.rho_h + self.rho_l)
        return rho_c * self.U0 * self.lambda0 / self.Re

    def to_dict(self) -> dict:
        return asdict(self)

    # ---- interface and initial condition ----
    def eta(self, y):
        """Position eta(y) of the initial interface."""
        out = torch.full_like(y, 0.5 * self.Lx)
        for n, a, phi in self.modes:
            out = out + a * torch.cos(n * (2.0 * math.pi / self.Ly) * y + phi)
        return out

    def initial_state(self, x, y, delta=None, eta=None, eta_fn=None):
        """Initial state (rho, u, v, p, Y_h) at rest at the points (x, y), where delta and eta may be tensors.
        For another interface, eta gives the positions at y, and the 'mean' pressure then also needs eta_fn(y)."""
        delta = self.delta if delta is None else delta
        eta_given = eta is not None
        eta = self.eta(y) if eta is None else eta
        xi = (x - eta) / delta
        Yh = 0.5 * (1.0 + torch.tanh(xi))
        R = Yh * self.R_h + (1.0 - Yh) * self.R_l
        if self.ic_pressure == "mean":
            if eta_fn is None and eta_given:
                raise ValueError("ic_pressure='mean' needs the interface as a function: pass eta_fn with eta")
            lnp = self.mean_log_pressure(x, delta=delta, eta_fn=eta_fn)
        elif self.ic_pressure in ("consistent", "harmonic"):
            lnp = self.log_hydrostatic_pressure(x - eta, xi, delta)
        else:
            raise ValueError(f"unknown ic_pressure {self.ic_pressure!r}")
        p = torch.exp(lnp)
        rho = p / (R * self.T0)
        zero = torch.zeros_like(x)
        return rho, zero, zero.clone(), p, Yh

    def log_hydrostatic_pressure(self, dx, xi, delta):
        """ln p of dp/dx = rho g_x in one column, at the distance dx = delta xi above the interface, where p = p_ref.
        It integrates 1/R with R = Y_h R_h + Y_l R_l, or 1/R = Y_h / R_h + Y_l / R_l for ic_pressure = 'harmonic'."""
        Rh, Rl, g, T0 = self.R_h, self.R_l, self.gx, self.T0
        A = g * (Rh + Rl) / (2.0 * T0 * Rh * Rl)
        B = g * delta * (Rl - Rh) / (2.0 * T0 * Rh * Rl)
        a = xi.abs()
        logcosh = a + torch.log1p(torch.exp(-2.0 * a)) - math.log(2.0)
        out = math.log(self.p_ref) + A * dx + B * logcosh
        if self.ic_pressure != "harmonic":
            beta = (Rh - Rl) / (Rh + Rl)
            out = out + B * torch.log1p(beta * torch.tanh(xi))
        return out

    def smooth_background_pressure(self, x):
        """Hydrostatic pressure of a uniform gas with the mean of 1/R_h and 1/R_l, p_ref at x = Lx/2 (no interface)."""
        A = self.gx * (self.R_h + self.R_l) / (2.0 * self.T0 * self.R_h * self.R_l)
        return self.p_ref * torch.exp(A * (x - 0.5 * self.Lx))

    def mean_log_pressure(self, x, delta=None, eta_fn=None, nx: int = 4097, nq: int = 256):
        """ln p0(x) of the 'mean' initial pressure: d ln p0/dx = g_x mean_y(1/R) / T0 with p0(Lx/2) = p_ref, so that
        dp0/dx = rho_bar g_x. rtdiag.mean_hydrostatic_log_pressure is the numpy version."""
        lng, f, h = self.mean_log_pressure_table(delta, eta_fn, nx, nq, x.dtype, x.device)
        return self.hermite_log_pressure(x, lng, f, h)

    def mean_log_pressure_table(self, delta=None, eta_fn=None, nx: int = 4097, nq: int = 256, dtype=torch.float64,
                                device="cpu"):
        """Table (ln p0, slope f = d ln p0/dx, spacing h) of mean_log_pressure, with nx nodes in x and nq points in y.
        The interface is eta_fn(y), else eta(y). Tensors keep their graph, and tables of fixed interfaces are cached."""
        delta = self.delta if delta is None else delta
        dt, dev = dtype, device
        h = self.Lx / (nx - 1)
        key = None
        if eta_fn is None and not torch.is_tensor(delta):
            key = (tuple(tuple(float(v) for v in m) for m in self.modes), float(delta), self.Lx, self.Ly, self.gx,
                   self.R_h, self.R_l, self.T0, self.p_ref, nx, nq, dt, str(dev))
        if key is not None and key in _MEAN_P_CACHE:
            lng, f = _MEAN_P_CACHE[key]
        else:
            xg = torch.linspace(0.0, self.Lx, nx, dtype=dt, device=dev)
            yq = torch.arange(nq, dtype=dt, device=dev) * (self.Ly / nq)
            etaq = (eta_fn(yq.reshape(-1, 1)) if eta_fn is not None else self.eta(yq)).reshape(1, -1)
            Yg = 0.5 * (1.0 + torch.tanh((xg.reshape(-1, 1) - etaq) / delta))
            f = self.gx * (1.0 / (Yg * self.R_h + (1.0 - Yg) * self.R_l)).mean(1) / self.T0
            cum = torch.cat([f.new_zeros(1), torch.cumsum(0.5 * (f[1:] + f[:-1]) * h, 0)])
            lng = math.log(self.p_ref) + cum - cum[(nx - 1) // 2]
            if key is not None:
                if len(_MEAN_P_CACHE) > 16:
                    _MEAN_P_CACHE.clear()
                _MEAN_P_CACHE[key] = (lng, f)
        return lng, f, h

    @staticmethod
    def hermite_log_pressure(x, lng, f, h):
        """ln p0 at x from the table (lng, f, h) by cubic Hermite interpolation, differentiable in both."""
        # the exact slopes f keep p_x = rho_bar g to O(h^2), where linear interpolation of ln p0 gives O(h)
        nx = lng.shape[0]
        s = (x / h).clamp(0.0, nx - 1.0)
        i = torch.floor(s).long().clamp(max=nx - 2)
        w = s - i.to(x.dtype)
        w2, w3 = w * w, w * w * w
        return ((2 * w3 - 3 * w2 + 1) * lng[i] + (w3 - 2 * w2 + w) * h * f[i]
                + (-2 * w3 + 3 * w2) * lng[i + 1] + (w3 - w2) * h * f[i + 1])

    def background_pressure(self, x):
        """Hydrostatic pressure of the flat interface at x = Lx/2, a function of x only."""
        eta = 0.5 * self.Lx
        xi = (x - eta) / self.delta
        return torch.exp(self.log_hydrostatic_pressure(x - eta, xi, self.delta))

    # ---- mixture ----
    def mixture(self, Yh):
        Yl = 1.0 - Yh
        R = Yh * self.R_h + Yl * self.R_l
        cp = Yh * self.cp_h + Yl * self.cp_l
        cv = Yh * self.cv_h + Yl * self.cv_l
        return R, cp, cv

    # ---- residuals ----
    def residuals(self, X, q):
        """Residuals mass, species, mom_x, mom_y, and energy, each [N, 1], at the points X = [t, x, y] [N, 3].
        q = (rho, u, v, p, Y_h) is computed from X with the autograd graph kept. The product rule takes 5 backward
        passes, instead of 15 for the conservative fluxes."""
        rho, u, v, p, Y = q
        ones = torch.ones_like(rho)

        def jac(f):
            return torch.autograd.grad(f, X, ones, create_graph=True)[0]

        dr, du, dv, dp, dY = jac(rho), jac(u), jac(v), jac(p), jac(Y)
        r_t, r_x, r_y = dr[:, 0:1], dr[:, 1:2], dr[:, 2:3]
        u_t, u_x, u_y = du[:, 0:1], du[:, 1:2], du[:, 2:3]
        v_t, v_x, v_y = dv[:, 0:1], dv[:, 1:2], dv[:, 2:3]
        p_t, p_x, p_y = dp[:, 0:1], dp[:, 1:2], dp[:, 2:3]
        Y_t, Y_x, Y_y = dY[:, 0:1], dY[:, 1:2], dY[:, 2:3]

        # mass: rho_t + (rho u)_x + (rho v)_y
        div_u = u_x + v_y
        f_mass = r_t + u * r_x + v * r_y + rho * div_u
        # species: (rho Y)_t + (rho u Y)_x + (rho v Y)_y = Y f_mass + rho DY/Dt
        DY = Y_t + u * Y_x + v * Y_y
        f_species = Y * f_mass + rho * DY
        # momentum: u f_mass + rho Du/Dt + grad p - rho g
        Du = u_t + u * u_x + v * u_y
        Dv = v_t + u * v_x + v * v_y
        f_mom_x = u * f_mass + rho * Du + p_x - rho * self.gx
        f_mom_y = v * f_mass + rho * Dv + p_y
        # energy: E_t + ((E + p) u)_x + ((E + p) v)_y - rho g u, E = p c + rho K, c = 1/(gamma - 1)
        _, cp, cv = self.mixture(Y)
        c = cv / (cp - cv)
        dc_dY = self._dc_dY(Y)
        c_t, c_x, c_y = dc_dY * Y_t, dc_dY * Y_x, dc_dY * Y_y
        K = 0.5 * (u * u + v * v)
        K_t, K_x, K_y = u * u_t + v * v_t, u * u_x + v * v_x, u * u_y + v * v_y
        E = p * c + rho * K
        E_t = p_t * c + p * c_t + r_t * K + rho * K_t
        H = E + p
        H_x = p_x * c + p * c_x + r_x * K + rho * K_x + p_x
        H_y = p_y * c + p * c_y + r_y * K + rho * K_y + p_y
        f_energy = E_t + H_x * u + H * u_x + H_y * v + H * v_y - rho * self.gx * u

        if self.viscous:
            f_mom_x, f_mom_y, f_energy = self._add_viscous(X, q, du, dv, f_mom_x, f_mom_y, f_energy)

        return {"mass": f_mass, "species": f_species, "mom_x": f_mom_x, "mom_y": f_mom_y, "energy": f_energy}

    def _dc_dY(self, Y):
        """d/dY of c = cv / (cp - cv) for mass-weighted cp, cv."""
        dcp, dcv = self.cp_h - self.cp_l, self.cv_h - self.cv_l
        _, cp, cv = self.mixture(Y)
        Rm = cp - cv
        return (dcv * Rm - cv * (dcp - dcv)) / (Rm * Rm)

    def _add_viscous(self, X, q, du, dv, f_mom_x, f_mom_y, f_energy):
        rho, u, v, p, Y = q
        mu = self.mu
        R, cp, _ = self.mixture(Y)
        kappa = mu * cp / self.Pr
        u_x, u_y, v_x, v_y = du[:, 1:2], du[:, 2:3], dv[:, 1:2], dv[:, 2:3]
        tau_xx = (2.0 / 3.0) * mu * (2.0 * u_x - v_y)
        tau_yy = (2.0 / 3.0) * mu * (2.0 * v_y - u_x)
        tau_xy = mu * (u_y + v_x)
        T = p / (rho * R)
        ones = torch.ones_like(rho)

        def d(f, i):
            return torch.autograd.grad(f, X, ones, create_graph=True)[0][:, i:i + 1]

        T_x, T_y = d(T, 1), d(T, 2)
        q_x, q_y = -kappa * T_x, -kappa * T_y
        f_mom_x = f_mom_x - (d(tau_xx, 1) + d(tau_xy, 2))
        f_mom_y = f_mom_y - (d(tau_xy, 1) + d(tau_yy, 2))
        f_energy = f_energy - (d(u * tau_xx + v * tau_xy - q_x, 1) + d(u * tau_xy + v * tau_yy - q_y, 2))
        return f_mom_x, f_mom_y, f_energy

    def residual_scales(self):
        """Characteristic magnitudes by which the residuals are normalized."""
        rho_c = 0.5 * (self.rho_h + self.rho_l)
        U, L = self.U0, self.lambda0
        gamma = self.cp_h / self.cv_h
        return {
            "mass": rho_c * U / L,
            "species": rho_c * U / L,
            "mom_x": rho_c * abs(self.gx),
            "mom_y": rho_c * abs(self.gx),
            "energy": self.p_ref * U / ((gamma - 1.0) * L),
        }
