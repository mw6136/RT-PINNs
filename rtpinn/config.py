"""Settings of a training as a tree of dataclasses, saved as config.json in every run folder.

preset(name, scale) builds the named configurations of PRESETS, and override(cfg, ...) changes single settings. In the
comments, N1 to N5 are the raw network outputs for rho or T, u, v, p, and Y_h, eta0 is the initial interface, psi the
level set of the interface, and Delta the interface thickness.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field, asdict, fields, is_dataclass

from .physics import Physics
from .rtdiag import IC_CASES


@dataclass
class ModelCfg:
    width: int = 128                   # neurons per hidden layer
    depth: int = 8                     # number of hidden layers
    activation: str = "tanh"           # 'tanh' | 'sin' (SIREN) | 'adaptive_tanh' (one trainable slope per layer)
    init: str = "default"              # 'default' (PyTorch) | 'xavier' (normal weights, zero biases)
    siren_w0: float = 10.0             # 'sin': frequency of the first layer
    siren_w0_hidden: float = 1.0       # 'sin': frequency of the other layers
    adaptive_n: float = 10.0           # 'adaptive_tanh': n in tanh(n a z), with the slope a = 1/n at the start
    slope_recovery: float = 0.0        # 'adaptive_tanh': weight of the loss term 1 / mean_k exp(n a_k)
    input_norm: bool = False           # map t, x, y to [-1, 1] before the first layer
    fourier: bool = False              # add random Fourier features of t, x, y (with periodic_y: t, x, cos y, sin y)
    fourier_features: int = 64         # number of random frequencies, each with a cosine and a sine
    fourier_scales: list = field(default_factory=lambda: [2.0, 2.0, 2.0])  # std in t, x, y [rad per normalized unit]
    periodic_y: bool = False           # replace y by cos and sin(2 pi m y / Ly), m = 1 ... periodic_modes
    periodic_modes: int = 1            # number of these harmonics
    output_scaling: bool = False       # soft map: u = U0 N2, v = U0 N3, p = p_b(x) exp(pressure_scale N4)
    pressure_scale: float = 0.1        # factor of N4 in ln p (soft map with output_scaling, or hard_ic)
    p_background: str = "interface"    # p_b: 'smooth' (uniform gas) | 'interface' (flat interface) | 'mean' (p0(x))
    iface_features: str = "none"       # tanh, sech^2 inputs: 'none' | 'ic' (initial interface) | 'psi' (psi, hard_ic)
    ansatz: str = "soft"               # output map: 'soft' | 'hard_ic' (u, v, Y_h, and T exact at t = 0)
    ic_tau: float = 2.0                # hard_ic: time scale of phi = 1 - exp(-t / ic_tau)
    out_init: float = 1.0              # factor on the initial output layer (0: all raw outputs start at 0)
    hard_p0: bool = False              # hard_ic: p exact at t = 0 as well (otherwise set by the IC loss)
    temp_scale: float = 0.02           # hard_ic: T = T0 exp(temp_scale phi^q N1), q = scalar_phi_power
    psi_width: int = 64                # 'psi': neurons per layer of the separate tanh network for N5
    psi_depth: int = 4                 # 'psi': number of hidden layers of that network
    scalar_phi_power: float = 1.0      # hard_ic: power q of phi in psi, T, and p (2: time derivatives 0 at t = 0)


@dataclass
class TrainCfg:
    optimizer: str = "adam"            # 'adam' | 'soap'
    lr: float = 1e-4                   # learning rate
    lr_schedule: str = "step"          # 'step' | 'exp' | 'cosine' | 'none'
    lr_step: int = 2000                # 'step': epochs per step
    lr_gamma: float = 0.9              # 'step': factor per step; 'exp': factor over all epochs
    lr_warmup: int = 0                 # epochs of linear warm-up
    grad_clip: float = 0.0             # limit of the global gradient norm (0 = off)
    betas: list = field(default_factory=lambda: [0.9, 0.999])  # decay rates of the moments
    soap_precond_freq: int = 10        # 'soap': steps between updates of the eigenbasis
    weight_decay: float = 0.0          # L2 term in 'adam', decoupled in 'soap'
    epochs: int = 100_000              # steps of the optimizer, each on all points
    lbfgs_iters: int = 0               # L-BFGS iterations after the last epoch (0 = none)
    lbfgs_history: int = 50            # number of past steps that L-BFGS keeps
    n_pde: int = 25_000                # points of the PDE loss
    n_ic: int = 10_000                 # points of the IC loss, at t = 0
    n_bc: int = 7_500                  # points on each wall and on each periodic edge
    resample_every: int = 1000         # epochs between new draws of the PDE points (0 = never)
    sampler: str = "lhs"               # 'lhs' (Latin hypercube) | 'rad' (residual-based adaptive, Wu et al. 2023)
    rad_k: float = 1.0                 # 'rad': probability ~ |r|^rad_k / mean(|r|^rad_k) + rad_c
    rad_c: float = 1.0                 # 'rad': constant term of that probability
    rad_pool: int = 4                  # 'rad': candidates per selected point
    pde_band_frac: float = 0.0         # fraction of the PDE points in a band around the interface
    pde_band_width: float = 4.0        # half-width of that band [Delta]
    pde_band: str = "ic"               # 'ic' (around the initial interface) | 'net' (0.01 < Y_h < 0.99 of the network)
    pde_band_warm: int = 200           # 'net': first epoch with that band ('ic' before)
    pde_band_pool: int = 4             # band search: candidates per pass, per point of the draw ('net') or band ('ic')
    pde_t_power: float = 1.0           # power p of the PDE times t ~ u^p, u uniform (p > 1 favors early times)
    pde_t0_weight: float = 0.0         # weight of the PDE residual on the t = 0 slice (0 = off)
    pde_t0_points: int = 1024          # number of IC points used for that slice
    ic_band_frac: float = 0.0          # fraction of the IC points in a band around the interface
    ic_band_width: float = 3.0         # half-width of that band [Delta]
    ic_Y_loss: str = "mse"             # 'mse' | 'bce' (cross-entropy, no dead zone where the sigmoid saturates)
    horizon: list = field(default_factory=list)  # growing time horizon [[epoch_fraction, t_hi], ...], [] = t_max
    lr_restart: bool = False           # restart the learning-rate schedule whenever the horizon grows
    lr_restart_decay: float = 1.0      # factor on the learning rate at every restart
    weighting: str = "two_stage"       # 'two_stage' (w_stage1, then w_stage2) | 'fixed' (w_stage1) | 'gradnorm'
    w_stage1: list = field(default_factory=lambda: [1.0, 100.0, 100.0])  # weights of the PDE, IC, and BC losses
    w_stage2: list = field(default_factory=lambda: [10.0, 10.0, 10.0])  # the same from switch_epoch on
    switch_epoch: int = 10_000         # 'two_stage': first epoch with w_stage2
    gradnorm_every: int = 100          # 'gradnorm': epochs between updates of the weights
    gradnorm_alpha: float = 0.9        # 'gradnorm': share of the old weight in the moving average
    gradnorm_clip: list = field(default_factory=lambda: [1e-2, 1e4])  # 'gradnorm': limits of a new estimate
    residual_norm: bool = False        # divide the residuals by Physics.residual_scales
    causal: bool = False               # weight time bin i of the PDE loss by exp(-causal_eps sum_{j<i} L_j)
    causal_eps: float = 1.0            # strength of that weighting
    causal_bins: int = 32              # number of time bins
    causal_eps_rel: float = 0.0        # > 0: causal_eps = causal_eps_rel / (PDE loss of the frozen initial state)
    rad_causal: bool = False           # 'rad': apply the causal weights to the residuals of the candidates
    eq_weights: list = None            # weights of mass, species, mom_x, mom_y, energy in the PDE loss (None: all 1)
    dtype: str = "float32"             # 'float32' | 'float64'
    seed: int = 0                      # seed of the network and of the points
    log_every: int = 100               # epochs between the rows of log.csv
    ckpt_every: int = 1000             # epochs between checkpoints
    threads: int = 0                   # torch threads (0 = default)


@dataclass
class RunCfg:
    name: str = "baseline"
    description: str = ""
    out_root: str = "results/runs"
    physics: Physics = field(default_factory=Physics)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)

    # ---- I/O ----
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "RunCfg":
        return _from_dict(cls, d)

    @classmethod
    def load(cls, path) -> "RunCfg":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def _from_dict(cls, d):
    kwargs = {}
    names = {f.name: f for f in fields(cls)}
    for k, v in d.items():
        if k not in names:
            raise KeyError(f"unknown config key {k!r} for {cls.__name__}")
        factory = names[k].default_factory
        default = factory() if callable(factory) else None
        if is_dataclass(default) and isinstance(v, dict):
            kwargs[k] = _from_dict(type(default), v)
        else:
            kwargs[k] = v
    return cls(**kwargs)


def override(cfg: RunCfg, **dotted) -> RunCfg:
    """Copy of cfg with dotted overrides, e.g. override(cfg, **{'train.lr': 1e-3})."""
    cfg = copy.deepcopy(cfg)
    for key, value in dotted.items():
        obj = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            obj = getattr(obj, p)
        if not hasattr(obj, parts[-1]):
            raise KeyError(key)
        setattr(obj, parts[-1], value)
    return cfg


# ---- scales ----
def apply_scale(cfg: RunCfg, scale: str) -> RunCfg:
    """Copy of cfg with the epochs and points of a scale: 'local' (the trainings of the paper) or 'smoke' (a quick check).
    The presets are written for 100,000 epochs, and their schedules shrink in proportion to the epochs."""
    budgets = {"local": (4000, (4096, 2048, 1024), 500), "smoke": (60, (256, 128, 128), 10)}
    if scale not in budgets:
        raise ValueError(scale)
    cfg = copy.deepcopy(cfg)
    t = cfg.train
    epochs, points, lbfgs = budgets[scale]
    f = epochs / t.epochs
    t.epochs = epochs
    t.n_pde, t.n_ic, t.n_bc = points
    t.lr_step = max(1, round(t.lr_step * f))
    t.lr_warmup = round(t.lr_warmup * f)
    t.switch_epoch = max(1, round(t.switch_epoch * f))
    t.resample_every = max(1, round(t.resample_every * f)) if t.resample_every else 0
    t.gradnorm_every = max(1, min(t.gradnorm_every, epochs // 20))
    t.causal_bins = min(t.causal_bins, 16)
    t.ckpt_every = max(10, epochs // 10)
    t.log_every = max(1, min(t.log_every, epochs // 40))
    if t.lbfgs_iters:
        t.lbfgs_iters = lbfgs
    return cfg


# ---- presets ----
def baseline() -> RunCfg:
    """The baseline solver, an 8 x 128 tanh network on the raw coordinates, trained with Adam."""
    return RunCfg(name="baseline", description="8x128 tanh, raw inputs, default init, Adam 1e-4 StepLR, "
                  "two-stage weights 1:100:100 -> 10:10:10, LHS resampling, FP32")


def _enh(cfg: RunCfg, name, description, *dicts, **dotted):
    upd = {}
    for d in dicts:
        upd.update(d)
    upd.update(dotted)
    cfg = override(cfg, **upd)
    cfg.name, cfg.description = name, description
    return cfg


# enhancements, each a set of dotted overrides
NONDIM = {"model.input_norm": True, "model.output_scaling": True, "model.p_background": "smooth",
          "train.residual_norm": True, "model.init": "xavier"}
FOURIER = {"model.fourier": True, "model.periodic_y": True, "model.periodic_modes": 1}
IC_BAND = {"train.ic_band_frac": 0.5, "train.ic_band_width": 3.0, "train.ic_Y_loss": "bce"}
GRADNORM = {"train.weighting": "gradnorm", "train.w_stage1": [1.0, 1.0, 1.0]}
RAD = {"train.sampler": "rad"}
_SCHED = {"train.lr": 1e-3, "train.lr_warmup": 2000, "train.lr_schedule": "step", "train.lr_step": 2000,
          "train.lr_gamma": 0.9, "train.grad_clip": 1.0}
SOAP = {**_SCHED, "train.optimizer": "soap", "train.betas": [0.95, 0.95], "train.soap_precond_freq": 10}
ADAM = {**_SCHED, "train.optimizer": "adam", "train.betas": [0.9, 0.999]}
FP64 = {"train.dtype": "float64"}
SIREN_FF = {"model.activation": "sin", "model.siren_w0": 1.0}  # after the Fourier features
LBFGS = {"train.lbfgs_iters": 5000}
LINEAR = {"physics.modes": [[4, 0.01, -math.pi / 2]], "physics.t_max": 20.0}
MULTIMODE = {"physics.modes": [list(m) for m in IC_CASES["mm"]]}  # modes 2, 3, 5, 7 (rtdiag.IC_CASES)

# settings of the inverse problem with the hard map (inverse --ansatz hard), on top of the base preset
HARD_INVERSE = {"model.ansatz": "hard_ic", "model.hard_p0": True, "model.p_background": "mean",
                "model.iface_features": "ic", "model.ic_tau": 2.0, "model.out_init": 0.0, "model.temp_scale": 0.05,
                "model.pressure_scale": 0.05, "model.scalar_phi_power": 1.0, "model.fourier_scales": [2.0, 2.0, 2.0],
                "model.periodic_modes": 8,
                "train.weighting": "fixed", "train.w_stage1": [1.0, 1.0, 0.0], "train.ic_Y_loss": "mse",
                "train.pde_t0_weight": 1.0, "train.pde_t0_points": 2048, "train.pde_band": "ic",
                "train.pde_band_frac": 0.5, "train.pde_band_width": 4.0, "train.pde_t_power": 1.5,
                "train.lr_schedule": "cosine", "train.lr_warmup": 50,
                "physics.wall_bc": "nopenetration"}

# cumulative enhancements, each added to the configuration before it
CHAIN = [
    ("baseline", "8 x 128 tanh network on the raw coordinates, Adam", {}),
    ("c1_nondim", "+ input/output/residual scaling, Xavier init", NONDIM),
    ("c2_fourier", "+ Fourier features, exact periodicity in y", FOURIER),
    ("c3_icband", "+ interface-banded IC points, cross-entropy on Y_h", IC_BAND),
    ("c4_gradnorm", "+ gradient-norm loss weights", GRADNORM),
    ("c5_rad", "+ residual-based adaptive sampling", RAD),
    ("c6_soap", "+ SOAP with lr 1e-3 (10x), warm-up, and clipping", SOAP),
    ("enhanced", "+ FP64: all enhancements", FP64),
    ("enhanced_lbfgs", "+ L-BFGS refinement", LBFGS),
]


def _table():
    b = baseline()
    t = {}
    cur = b
    for name, desc, d in CHAIN:
        cur = _enh(cur, name, desc, d)
        t[name] = cur
    enh = t["enhanced"]
    base5 = _enh(t["c5_rad"], "c5_rad_fp64", "", FP64)     # everything but the optimizer
    t.update({
        # optimizer x activation
        "adam_tanh": _enh(base5, "adam_tanh", "Adam + tanh", ADAM),
        "adam_siren": _enh(base5, "adam_siren", "Adam + SIREN", ADAM, SIREN_FF),
        "soap_siren": _enh(base5, "soap_siren", "SOAP + SIREN", SOAP, SIREN_FF),
        # small amplitude, to compare with linear theory
        "linear_baseline": _enh(b, "linear_baseline", "baseline, a0 = 0.01, t <= 20", LINEAR),
        "linear_enhanced": _enh(enh, "linear_enhanced", "enhanced, a0 = 0.01, t <= 20", LINEAR),
        # multi-mode interface
        "mm_twin": _enh(enh, "mm_twin", "enhanced, modes 2, 3, 5, 7, t <= 30 (inverse-problem truth)", MULTIMODE,
                        **{"physics.t_max": 30.0}),
    })
    return t


def preset(name: str, scale: str = "local") -> RunCfg:
    """The configuration `name` at a scale, with the scale appended to its name (enhanced_local)."""
    table = _table()
    if name not in table:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(table)}")
    cfg = apply_scale(table[name], scale)
    cfg.name = f"{cfg.name}_{scale}"
    return cfg


PRESETS = [n for n, _, _ in CHAIN] + ["adam_tanh", "adam_siren", "soap_siren", "linear_baseline", "linear_enhanced",
                                      "mm_twin"]
