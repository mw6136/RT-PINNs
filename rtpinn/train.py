"""Training of one network, with checkpoints from which it resumes bit for bit (up to backend nondeterminism).

A run folder holds config.json (the RunCfg), log.csv (losses, loss weights, learning rate, and wall time every log_every
epochs), ckpt.pt (the latest checkpoint), model_final.pt (the final weights), and summary.json (parameter count, wall
time, and final losses).
"""
from __future__ import annotations

import csv
import json
import math
import numbers
import os
import time
from pathlib import Path

import torch

from . import losses as Lz
from . import sampling as S
from .config import RunCfg
from .model import RTNet
from .optim import build_optimizer, build_scheduler, lbfgs_stage, lr_restarts


def _dtype(name):
    return {"float32": torch.float32, "float64": torch.float64}[name]


def horizon_t_hi(tc, t_max, epoch):
    """Time horizon t_hi at `epoch`, from tc.horizon = [[fraction of the epochs, t_hi], ...], or t_max without one."""
    t = t_max
    for frac, th in (tc.horizon or []):
        if epoch >= frac * tc.epochs:
            t = min(float(th), t_max)
    return t


def check_options(cfg: RunCfg):
    """Raise ValueError for invalid options of a training, and return warnings for discouraged ones."""
    m, tc, ph = cfg.model, cfg.train, cfg.physics
    bad, warn = [], []
    if not 0.0 <= tc.pde_band_frac <= 1.0:
        bad.append("train.pde_band_frac must lie in [0, 1]")
    if tc.pde_t_power <= 0:
        bad.append("train.pde_t_power must be > 0")
    if tc.pde_t0_weight > 0 and int(tc.pde_t0_points) < 1:
        bad.append("train.pde_t0_points must be >= 1 when train.pde_t0_weight > 0")
    if tc.pde_band not in ("ic", "net"):
        bad.append(f"train.pde_band must be 'ic' or 'net', not {tc.pde_band!r}")
    elif tc.pde_band == "net":
        warm, E, R = int(tc.pde_band_warm), int(tc.epochs), int(tc.resample_every)
        if warm < 0:
            bad.append("train.pde_band_warm must be >= 0")
        if int(tc.pde_band_pool) < 1:
            bad.append("train.pde_band_pool must be >= 1")
        if not tc.pde_band_frac > 0:
            warn.append("train.pde_band = 'net' with train.pde_band_frac = 0: there is no band share to move")
        elif warm >= E:
            warn.append(f"train.pde_band = 'net' with train.pde_band_warm = {warm} >= train.epochs = {E}: the band stays "
                        "the 'ic' band to the end (pde_band_warm counts epochs; the scales do not shrink it)")
        elif not (R > 0 and (warm // R + 1) * R < E) and not any(
                horizon_t_hi(tc, ph.t_max, s) != horizon_t_hi(tc, ph.t_max, s - 1)
                for s in {math.ceil(frac * tc.epochs) for frac, _ in tc.horizon or []} if warm < s < E):
            # points are redrawn only by resampling and when the horizon changes (Trainer._points_for_epoch)
            warn.append(f"train.pde_band = 'net' with no redraw after epoch train.pde_band_warm = {warm} (no resampling "
                        "and no new horizon stage after it): the band is drawn once and does not follow the network")
    if m.iface_features == "psi":
        if m.ansatz != "hard_ic":
            bad.append("model.iface_features = 'psi' needs model.ansatz = 'hard_ic' (psi is the hard map's)")
        if int(m.psi_width) < 1 or int(m.psi_depth) < 1:
            bad.append("model.psi_width and model.psi_depth must be >= 1")
    q = float(m.scalar_phi_power)
    if not (math.isfinite(q) and (q == 1.0 or q >= 2.0)):
        bad.append("model.scalar_phi_power must be 1 or a finite value >= 2 (phi^q has an infinite slope at t = 0 for "
                   "q < 1 and an infinite curvature for 1 < q < 2, which puts NaN into the parameter gradients through "
                   "the viscous second derivatives)")
    elif q != 1.0 and m.ansatz != "hard_ic":
        warn.append("model.scalar_phi_power is used by the hard map only: no effect with the soft map")
    elif q > 2.0:
        warn.append(f"model.scalar_phi_power = {q:g} > 2 also zeroes the second time derivatives of Y_h, T (and p with "
                    "model.hard_p0) at t = 0, which the RT start does not (Y_tt = -(u_t Y_x + v_t Y_y) there); q = 2 "
                    "zeroes the first derivatives only")
    if not isinstance(m.hard_p0, bool):
        # a string such as 'false' would count as True
        bad.append(f"model.hard_p0 must be True or False, not {m.hard_p0!r}")
    for k in ("lr_restart", "rad_causal"):
        if not isinstance(getattr(tc, k), bool):
            bad.append(f"train.{k} must be True or False, not {getattr(tc, k)!r}")
    if not float(tc.lr_restart_decay) > 0:
        bad.append("train.lr_restart_decay must be > 0")
    if not (math.isfinite(float(tc.causal_eps_rel)) and float(tc.causal_eps_rel) >= 0):
        bad.append("train.causal_eps_rel must be finite and >= 0")
    if tc.lr_restart is True and not tc.horizon:
        warn.append("train.lr_restart without train.horizon: no restarts")
    if tc.lr_restart is True and tc.horizon:
        keep = [r for r in lr_restarts(tc) if horizon_t_hi(tc, ph.t_max, r) == horizon_t_hi(tc, ph.t_max, r - 1)]
        if keep:
            warn.append(f"train.lr_restart: the horizon stages that start at epochs {keep} keep t_hi (clamped to t_max = "
                        f"{ph.t_max:g}, or repeated): the learning rate restarts and decays there without a new horizon")
    if float(tc.causal_eps_rel) > 0 and not (tc.causal or tc.rad_causal is True):
        warn.append("train.causal_eps_rel > 0 without train.causal or train.rad_causal: the eps it sets is not used")
    if tc.rad_causal is True and tc.sampler != "rad":
        warn.append(f"train.rad_causal with train.sampler = {tc.sampler!r}: no effect (RAD only)")
    ew = tc.eq_weights
    if ew is not None:
        if not (isinstance(ew, (list, tuple)) and len(ew) == 5 and all(
                isinstance(w, numbers.Real) and not isinstance(w, bool) and math.isfinite(float(w)) and float(w) >= 0
                for w in ew)):
            bad.append(f"train.eq_weights must be None or 5 finite weights >= 0 of (mass, species, mom_x, mom_y, energy), "
                       f"not {ew!r}")
        elif not any(float(w) > 0 for w in ew):
            bad.append("train.eq_weights are all 0, which leaves no PDE residual (train.w_stage1[0] = 0 drops the PDE loss)")
    t_min = float(ph.t_min)
    if not (math.isfinite(t_min) and 0.0 <= t_min < float(ph.t_max)):
        bad.append(f"physics.t_min = {t_min:g} must be finite with 0 <= t_min < t_max = {float(ph.t_max):g}")
    elif t_min > 0:
        # window k >= 1 of a chain (rtpinn.chain)
        if m.ansatz != "hard_ic":
            bad.append("physics.t_min > 0 (a chain window) needs model.ansatz = 'hard_ic': the window starts from the "
                       "previous window's state through the hard map")
        if tc.horizon:
            bad.append("physics.t_min > 0 (a chain window) takes no train.horizon: its stages are times from t = 0, and "
                       "the windows of the chain replace it")
        if float(tc.causal_eps_rel) > 0:
            bad.append("physics.t_min > 0 (a chain window): train.causal_eps_rel needs the frozen loss of the initial "
                       "state at t = 0; set train.causal_eps instead")
        if math.isfinite(float(m.scalar_phi_power)) and float(m.scalar_phi_power) != 1.0:
            warn.append(f"physics.t_min > 0 (a chain window) with model.scalar_phi_power = {float(m.scalar_phi_power):g}: "
                        "phi^q (q > 1) fixes Y_t = T_t = p_t = 0 at t_min, where the flow already moves (the chain's "
                        "default for windows k >= 1 is q = 1, which leaves them free)")
    if m.ansatz == "hard_ic":
        if not m.output_scaling:
            bad.append("ansatz 'hard_ic' needs model.output_scaling = True (IC and BC terms in units of U0)")
        if ph.ic_pressure != "mean":
            bad.append("ansatz 'hard_ic' needs physics.ic_pressure = 'mean' (its p0 is physics.mean_log_pressure)")
        if tc.weighting != "fixed" or float(tc.w_stage1[2]) != 0.0:
            bad.append("ansatz 'hard_ic' needs train.weighting = 'fixed' with w_bc = train.w_stage1[2] = 0 "
                       "(u = 0 at the walls is exact)")
        if tc.ic_Y_loss != "mse":
            bad.append("ansatz 'hard_ic' needs train.ic_Y_loss = 'mse' (BCE would read N5 as a logit)")
        if not m.hard_p0 and float(tc.w_stage1[1]) <= 0:
            bad.append("ansatz 'hard_ic' with model.hard_p0 = False needs an IC weight train.w_stage1[1] > 0: a uniform "
                       "factor on p and rho multiplies every PDE residual, so only the IC term keeps the loss from "
                       "driving both to 0")
        if float(m.ic_tau) <= 0:
            bad.append("model.ic_tau must be > 0")
        if ph.wall_bc != "nopenetration":
            warn.append(f"ansatz 'hard_ic' with physics.wall_bc = {ph.wall_bc!r}: v = 0 at the walls is not imposed "
                        "(w_bc = 0); 'nopenetration' is recommended")
        if not m.periodic_y:
            warn.append("ansatz 'hard_ic' without model.periodic_y: periodicity in y is not imposed (w_bc = 0)")
    if bad:
        raise ValueError(f"[{cfg.name}] invalid configuration: " + "; ".join(bad))
    return warn


class Trainer:
    def __init__(self, cfg: RunCfg, run_dir=None, device="cpu", verbose=True, start=None):
        """`start` is the previous window, a trained RTNet, for window k >= 1 of a chain (rtpinn.chain), else None."""
        self.cfg = cfg
        tc = cfg.train
        for msg in check_options(cfg):
            if verbose:
                print(f"WARNING [{cfg.name}] {msg}", flush=True)
        if tc.eq_weights is not None and type(self).losses is not Trainer.losses:
            raise ValueError(f"[{cfg.name}] train.eq_weights is applied by Trainer.losses; {type(self).__name__} computes "
                             "its own losses without it")
        if start is None and float(cfg.physics.t_min) > 0:
            raise ValueError(f"[{cfg.name}] physics.t_min = {cfg.physics.t_min:g} > 0 is a window of a time-marching chain, "
                             "which starts from the previous window: train it with rtpinn.chain (python -m rtpinn chain)")
        if tc.threads:
            torch.set_num_threads(int(tc.threads))
        self.device = resolve_device(device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False  # keep FP32 matmuls in full precision
            torch.backends.cudnn.allow_tf32 = False
        self.dtype = _dtype(tc.dtype)
        self.verbose = verbose
        self.run_dir = Path(run_dir) if run_dir else Path(cfg.out_root) / cfg.name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(tc.seed)
        self.phys = cfg.physics
        self.model = RTNet(cfg.model, self.phys, dtype=self.dtype, seed=tc.seed).to(self.device)
        if start is not None:
            self.model.set_start(start)
        self.opt = build_optimizer(self.model, tc)
        self.sched = build_scheduler(self.opt, tc)
        self.weights = Lz.Weights(tc)
        self.epoch = 0
        self.wall = 0.0
        # in a chain window, the band share of the t = t_min points lies around the start interface
        self.X_ic = S.initial(self.phys, tc.n_ic, tc.seed, self.dtype, self.device,
                              band_frac=tc.ic_band_frac, band_width=tc.ic_band_width)
        n_band = int(round(tc.ic_band_frac * tc.n_ic))
        self.X_ic = self._start_band(self.X_ic, tc.n_ic - n_band, tc.n_ic, tc.ic_band_width, "startic", 0)
        self.B = S.boundary(self.phys, tc.n_bc, tc.seed, self.dtype, self.device)
        self.X_pde = None
        self.lbfgs_done = 0
        self.lbfgs_opt = None
        self._log_fields = None
        self.band_net = 0.0  # fraction of the band points in the network's mixing layer ('net' band)
        # causal eps = causal_eps_rel / L_f, with L_f the PDE loss of the initial state held fixed in time. L_f does not
        # depend on the network, so a resumed training gets the same eps. A flat interface keeps train.causal_eps.
        self.causal_eps, self.frozen_L = tc.causal_eps, None
        kappa = float(tc.causal_eps_rel)
        if kappa > 0:
            flat = Lz.flat_interface(self.phys)
            # always with the 'ic' band, since the 'net' band depends on the network
            self.frozen_L = 0.0 if flat else Lz.frozen_loss(self.phys, S.interior(
                self.phys, tc.n_pde, tc.seed, 0, self.dtype, self.device, t_hi=self.t_hi(0), band_frac=tc.pde_band_frac,
                band_width=tc.pde_band_width, t_power=tc.pde_t_power), tc.residual_norm,
                eq_weights=tc.eq_weights)
            if self.frozen_L > 0 and math.isfinite(self.frozen_L):
                self.causal_eps = kappa / self.frozen_L
                msg = (f"causal eps = causal_eps_rel / L_f = {kappa:g} / {self.frozen_L:.4e} = {self.causal_eps:.4g} "
                       "(L_f: frozen initial state on the first PDE draw with the 'ic' band)")
            else:
                why = "a flat interface, e.g. the inverse problem's nominal one" if flat else "not positive and finite"
                msg = (f"L_f = {self.frozen_L:g} ({why}): causal_eps_rel ignored, causal eps = causal_eps = "
                       f"{self.causal_eps:g}")
            if verbose:
                print(f"[{cfg.name}] {msg}", flush=True)

    # ---- points ----
    @property
    def chained(self):
        """True for window k >= 1 of a chain (rtpinn.chain)."""
        return self.model.start is not None

    def t_hi(self, epoch):
        """Time horizon t_hi at `epoch` (horizon_t_hi)."""
        return horizon_t_hi(self.cfg.train, self.phys.t_max, epoch)

    def _start_band(self, X, lo, hi, width, stream, epoch):
        """Move rows lo:hi of X into the band |psi_s| <= width Delta of a chain window's start interface (t is kept).
        Rows for which sampling.level_band finds no point stay around eta0. Without a start, X is returned unchanged."""
        if not self.chained or hi <= lo:
            return X
        tc, t0 = self.cfg.train, self.phys.t_min
        P = S.level_band(self.phys, lambda xy: self.model.start_level_set(torch.cat([torch.full_like(xy[:, :1], t0), xy], 1)),
                         hi - lo, width, tc.seed, stream, epoch, self.dtype, self.device, pool=int(tc.pde_band_pool))
        out = X.clone()
        out[lo:lo + P.shape[0], 1:3] = P
        return out

    def _follows_net(self, epoch):
        """True if the draw at `epoch` uses the 'net' band (from epoch pde_band_warm on)."""
        tc = self.cfg.train
        return tc.pde_band == "net" and epoch >= int(tc.pde_band_warm) and tc.pde_band_frac > 0

    def _net_band(self, X, epoch, stream, opts):
        """Move the band share of the draw X into the mixing layer of the current network (sampling.net_band)."""
        tc = self.cfg.train
        X, n_net = S.net_band(self.phys, self.model.mass_fraction, X, tc.pde_band_frac, tc.seed, stream, epoch,
                              t_hi=opts["t_hi"], t_power=opts["t_power"], pool=int(tc.pde_band_pool))
        n_band = int(round(tc.pde_band_frac * X.shape[0]))
        self.band_net = n_net / n_band if n_band else 0.0
        return X

    def _draw_pde(self, epoch):
        tc = self.cfg.train
        # one distribution for the LHS draw and the RAD pool
        opts = {"t_hi": self.t_hi(epoch), "band_frac": tc.pde_band_frac, "band_width": tc.pde_band_width,
                "t_power": tc.pde_t_power}
        net = self._follows_net(epoch)
        if tc.pde_band == "net" and not net:
            self.band_net = 0.0  # 'ic' band during the warm-up
        if tc.sampler == "lhs" or epoch == 0:
            X = S.interior(self.phys, tc.n_pde, tc.seed, epoch, self.dtype, self.device, **opts)
            X = self._start_band(X, 0, int(round(tc.pde_band_frac * X.shape[0])), tc.pde_band_width, "startband", epoch)
            return self._net_band(X, epoch, "netband", opts) if net else X
        if tc.sampler == "rad":
            cand = S.pool(self.phys, tc.rad_pool * tc.n_pde, tc.seed, epoch, self.dtype, self.device, **opts)
            cand = self._start_band(cand, 0, int(round(tc.pde_band_frac * cand.shape[0])), tc.pde_band_width, "startpool",
                                    epoch)
            if net:
                cand = self._net_band(cand, epoch, "netpool", opts)
            sq = []
            for i in range(0, cand.shape[0], 8192):
                _, r = Lz.pde_residuals(self.model, self.phys, cand[i:i + 8192], tc.residual_norm)
                # weighted as in the PDE loss
                sq.append(Lz.squared_residual({k: v.detach() for k, v in r.items()}, tc.eq_weights))
            sq = torch.cat(sq, 0)
            if tc.rad_causal:
                # causal weights from the bin losses of the pool itself
                b, Lb = Lz.causal_bin_losses(cand[:, 0], sq[:, 0], tc.causal_bins, opts["t_hi"], self.phys.t_min)
                sq = sq * Lz.causal_weights(Lb, self.causal_eps)[b].unsqueeze(1)
            return S.rad_select(cand, sq, tc.n_pde, tc.rad_k, tc.rad_c, tc.seed, epoch)
        raise ValueError(tc.sampler)

    def _points_for_epoch(self, epoch):
        tc = self.cfg.train
        horizon_changed = epoch > 0 and self.t_hi(epoch) != self.t_hi(epoch - 1)
        # the 'net' band starts at epoch pde_band_warm, also between two resampling epochs
        band_on = epoch > 0 and self._follows_net(epoch) and not self._follows_net(epoch - 1)
        if self.X_pde is None:
            # only before the first epoch, since a checkpoint stores the current draw
            last = 0 if not tc.resample_every else (epoch // tc.resample_every) * tc.resample_every
            self.X_pde = self._draw_pde(last)
        elif horizon_changed or band_on or (tc.resample_every and epoch % tc.resample_every == 0 and epoch > 0):
            self.X_pde = self._draw_pde(epoch)
        return self.X_pde

    # ---- losses ----
    def losses(self, X_pde):
        tc = self.cfg.train
        ew = tc.eq_weights
        causal = ({"eps": self.causal_eps, "bins": tc.causal_bins, "t_hi": self.t_hi(self.epoch), "t_lo": self.phys.t_min}
                  if tc.causal else None)
        L_pde, pde_parts, _, info = Lz.pde_loss(self.model, self.phys, X_pde, tc.residual_norm, causal, eq_weights=ew)
        if tc.pde_t0_weight > 0:
            # PDE loss at t = t_min, without causal weights, which sets the initial time derivatives. It takes the last
            # pde_t0_points IC points because the band points come last.
            n0 = min(int(tc.pde_t0_points), self.X_ic.shape[0])
            L0, parts0, _, _ = Lz.pde_loss(self.model, self.phys, self.X_ic[self.X_ic.shape[0] - n0:], tc.residual_norm,
                                           eq_weights=ew)
            L_pde = L_pde + tc.pde_t0_weight * L0
            info.update({f"t0_{k}": float(v) for k, v in parts0.items()})
        if tc.pde_band == "net":
            info["band_net"] = float(self.band_net)
        # a chain window starts from the end state of the window before it, which the map holds (L_ic = 0)
        exact = self.model.start_primitives(self.X_ic) if self.chained else None
        L_ic, ic_parts = Lz.ic_loss(self.model, self.phys, self.X_ic, Y_loss=tc.ic_Y_loss, exact=exact)
        L_bc, bc_parts = Lz.bc_loss(self.model, self.phys, self.B)
        return [L_pde, L_ic, L_bc], {"pde": pde_parts, "ic": ic_parts, "bc": bc_parts, "info": info}

    def _extra_terms(self, parts):
        """Regularizers outside the weighting scheme (slope recovery of adaptive activations)."""
        w_sr = self.cfg.model.slope_recovery
        if w_sr > 0:
            S_ = self.model.slope_recovery()
            if S_ is not None:
                parts["info"]["slope_recovery"] = float(S_)
                return w_sr * S_
        return 0.0

    def total_loss(self, X_pde, epoch):
        Ls, parts = self.losses(X_pde)
        if self.weights.needs_update(epoch):
            self.weights.update(self.model, Ls)
        w = self.weights(epoch)
        total = sum(wi * Li for wi, Li in zip(w, Ls)) + self._extra_terms(parts)
        return total, Ls, w, parts

    # ---- logging ----
    def _log(self, epoch, total, Ls, w, parts, lr, dt):
        row = {"epoch": epoch, "total": float(total), "pde": float(Ls[0]), "ic": float(Ls[1]), "bc": float(Ls[2]),
               "w_pde": w[0], "w_ic": w[1], "w_bc": w[2], "lr": lr, "wall_s": round(self.wall, 3), "dt_s": round(dt, 4)}
        for grp in ("pde", "ic", "bc"):
            for k, v in parts[grp].items():
                row[f"{grp}_{k}"] = float(v)
        for k, v in parts["info"].items():
            row[k] = v
        path = self.run_dir / "log.csv"
        new = not path.exists()
        if self._log_fields is None:
            if not new:
                with open(path, newline="") as f:
                    self._log_fields = next(csv.reader(f))
            else:
                self._log_fields = list(row)
        with open(path, "a", newline="") as f:
            wri = csv.DictWriter(f, fieldnames=self._log_fields, extrasaction="ignore")
            if new:
                wri.writeheader()
            wri.writerow(row)
        if self.verbose:
            print(f"[{self.cfg.name}] epoch {epoch:6d}  total {float(total):.3e}  pde {float(Ls[0]):.3e}  "
                  f"ic {float(Ls[1]):.3e}  bc {float(Ls[2]):.3e}  lr {lr:.2e}  wall {self.wall:7.1f}s", flush=True)

    # ---- checkpoints ----
    def save(self, name="ckpt.pt"):
        state = {"epoch": self.epoch, "wall": self.wall, "lbfgs_done": self.lbfgs_done,
                 "model": self.model.state_dict(), "opt": self.opt.state_dict(),
                 "sched": self.sched.state_dict() if self.sched else None,
                 "lbfgs": self.lbfgs_opt.state_dict() if self.lbfgs_opt is not None else None,
                 "X_pde": self.X_pde, "weights": self.weights.state_dict(), "config": self.cfg.to_dict()}
        if self.cfg.train.pde_band == "net":
            state["band_net"] = self.band_net
        tmp = self.run_dir / (name + ".tmp")
        torch.save(state, tmp)
        os.replace(tmp, self.run_dir / name)

    def load(self, name="ckpt.pt") -> bool:
        path = self.run_dir / name
        if not path.exists():
            return False
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["opt"])
        if self.sched and state["sched"]:
            self.sched.load_state_dict(state["sched"])
        self.weights.load_state_dict(state["weights"])
        self.epoch, self.wall, self.lbfgs_done = state["epoch"], state["wall"], state.get("lbfgs_done", 0)
        self.X_pde = state.get("X_pde")
        self.band_net = state.get("band_net", self.band_net)
        if state.get("lbfgs") is not None:
            _, self.lbfgs_opt = lbfgs_stage(self.model, None, 0, self.cfg.train.lbfgs_history, build_only=True)
            self.lbfgs_opt.load_state_dict(state["lbfgs"])
        self._check_config(state.get("config"))
        self._truncate_log(self.epoch + self.lbfgs_done + (self.lbfgs_done > 0))  # the last L-BFGS row has this epoch
        return True

    _CFG_IGNORE = ("threads", "log_every", "ckpt_every", "out_root", "name", "description")

    def _check_config(self, saved):
        """Refuse a checkpoint of another configuration (only warn with RTPINN_STRICT_RESUME=0)."""
        if not saved:
            return
        diff = config_diff(saved, self.cfg, self._CFG_IGNORE)
        if diff:
            msg = f"[{self.cfg.name}] checkpoint config differs from the current one in: {', '.join(diff)}"
            if os.environ.get("RTPINN_STRICT_RESUME", "1") == "1":
                raise RuntimeError(msg + " (use another run folder, or set RTPINN_STRICT_RESUME=0 to resume anyway)")
            print("WARNING " + msg, flush=True)

    def _truncate_log(self, upto):
        """Drop the log rows written after the checkpoint, which will be logged again."""
        path = self.run_dir / "log.csv"
        if not path.exists():
            return
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        keep = lines[:1] + [ln for ln in lines[1:] if ln.strip() and float(ln.split(",", 1)[0]) < upto]
        path.write_text("".join(keep), encoding="utf-8")

    # ---- main loop ----
    def fit(self, resume=True, max_wall_s: float | None = None, stop_epoch: int | None = None):
        """Train to cfg.train.epochs, then with L-BFGS if enabled. `max_wall_s` limits the wall time of all steps [s],
        and `stop_epoch` stops as if interrupted, with a checkpoint but without the final files."""
        tc = self.cfg.train
        if resume and self.load():
            if self.verbose:
                print(f"[{self.cfg.name}] resumed at epoch {self.epoch}", flush=True)
        else:
            (self.run_dir / "log.csv").unlink(missing_ok=True)
        self.cfg.save(self.run_dir / "config.json")
        t_last = time.time()
        while self.epoch < tc.epochs:
            if max_wall_s is not None and self.wall >= max_wall_s:
                break
            if stop_epoch is not None and self.epoch >= stop_epoch:
                self.save()
                return self
            X = self._points_for_epoch(self.epoch)
            t0 = time.time()
            self.opt.zero_grad(set_to_none=True)
            total, Ls, w, parts = self.total_loss(X, self.epoch)
            total.backward()
            if tc.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), tc.grad_clip)
            self.opt.step()
            if self.sched:
                self.sched.step()
            self.wall += time.time() - t0
            if self.epoch % tc.log_every == 0 or self.epoch == tc.epochs - 1:
                lr = self.opt.param_groups[0]["lr"]
                self._log(self.epoch, total.detach(), [L.detach() for L in Ls], list(w), parts, lr, time.time() - t_last)
                t_last = time.time()
            if not math.isfinite(float(total)):
                raise FloatingPointError(f"non-finite loss at epoch {self.epoch}")
            self.epoch += 1
            if self.epoch % tc.ckpt_every == 0:
                self.save()
        if tc.lbfgs_iters and self.epoch >= tc.epochs and self.lbfgs_done < tc.lbfgs_iters:
            self._lbfgs(max_wall_s)
        self.save()
        torch.save(self.model.state_dict(), self.run_dir / "model_final.pt")
        self._summary()
        return self

    def _lbfgs(self, max_wall_s):
        """L-BFGS refinement on a fixed batch with the last loss weights."""
        tc = self.cfg.train
        if self.lbfgs_done > 0 and self.X_pde is not None:
            X = self.X_pde  # resumed, so keep the batch of the curvature history
        else:
            X = self._points_for_epoch(self.epoch)
            self.lbfgs_opt = None  # a new batch needs a new curvature history
        w_final = list(self.weights(self.epoch))

        def closure_loss():
            Ls, parts = self.losses(X)
            return sum(wi * Li for wi, Li in zip(w_final, Ls)), Ls, parts

        chunk = 50
        while self.lbfgs_done < tc.lbfgs_iters:
            if max_wall_s is not None and self.wall >= max_wall_s:
                break
            n = min(chunk, tc.lbfgs_iters - self.lbfgs_done)
            t0 = time.time()
            backup = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            ok, self.lbfgs_opt = lbfgs_stage(self.model, closure_loss, n, tc.lbfgs_history, self.lbfgs_opt)
            self.wall += time.time() - t0
            if not ok:
                # restore the weights from before this chunk and stop
                self.model.load_state_dict(backup)
                self.lbfgs_opt = None
                if self.verbose:
                    print(f"[{self.cfg.name}] L-BFGS produced a non-finite loss; restored and stopped", flush=True)
                break
            self.lbfgs_done += n
            self.save()
            total, Ls, parts = closure_loss()
            self._log(self.epoch + self.lbfgs_done, total.detach(), [L.detach() for L in Ls], w_final, parts, float("nan"), time.time() - t0)

    def _summary(self):
        Ls, parts = self.losses(self._points_for_epoch(max(self.epoch - 1, 0)))
        w = self.weights(self.epoch)
        total = sum(wi * Li for wi, Li in zip(w, Ls))
        summ = {"name": self.cfg.name, "description": self.cfg.description, "epochs": self.epoch,
                "lbfgs_iters": self.lbfgs_done, "wall_s": self.wall, "n_params": self.model.n_params(),
                "final": {"total": float(total), "pde": float(Ls[0]), "ic": float(Ls[1]), "bc": float(Ls[2])},
                "weights": [float(x) for x in w]}
        if float(self.cfg.train.causal_eps_rel) > 0:
            summ.update({"causal_eps_rel": float(self.cfg.train.causal_eps_rel), "frozen_loss": self.frozen_L,
                         "causal_eps": float(self.causal_eps)})
        with open(self.run_dir / "summary.json", "w") as f:
            json.dump(summ, f, indent=2)
        return summ


def config_diff(saved: dict, cfg: RunCfg, ignore=None) -> list:
    """Dotted keys in which a saved configuration (a dict) differs from cfg, except those in `ignore`.
    A key missing in the saved one counts as the dataclass default. `ignore` defaults to Trainer._CFG_IGNORE."""
    ignore = Trainer._CFG_IGNORE if ignore is None else ignore

    def flat(d, pre=""):
        out = {}
        for k, v in d.items():
            if isinstance(v, dict):
                out.update(flat(v, pre + k + "."))
            elif k not in ignore:
                out[pre + k] = v
        return out
    a, b, dflt = flat(saved), flat(cfg.to_dict()), flat(RunCfg().to_dict())
    old = lambda k: a[k] if k in a else dflt.get(k)
    return sorted(k for k in set(a) | set(b) if old(k) != b.get(k))


def resolve_device(device="auto"):
    """The torch device, where 'auto' or None is CUDA if available, else the CPU."""
    if device is None or str(device) == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def load_model(run_dir, device="cpu"):
    """(cfg, model) of a trained network from a run folder, with the final weights and in eval mode."""
    run_dir = Path(run_dir)
    device = resolve_device(device)
    cfg = RunCfg.load(run_dir / "config.json")
    if float(cfg.physics.t_min) > 0:
        raise ValueError(f"{run_dir} is window k >= 1 of a time-marching chain (physics.t_min = {cfg.physics.t_min:g}), "
                         "which needs the windows before it: load it with rtpinn.chain.load_window or load_chain")
    model = RTNet(cfg.model, cfg.physics, dtype=_dtype(cfg.train.dtype), seed=cfg.train.seed)
    state = torch.load(run_dir / "model_final.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return cfg, model.to(device)
