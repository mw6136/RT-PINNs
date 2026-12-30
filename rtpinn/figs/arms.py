"""Table of the inverse problems shown in the figures, called arms, and helpers that read their reports.

Each arm is one training with the folder results/inverse/<folder>, which gets inverse_report.json at the end. The
observations come from a twin (a forward solution of the neural solver in results/growth) or from an iLES.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import common as C


@dataclass(frozen=True)
class Arm:
    """One inverse problem. truth is a twin (a folder of results/growth) or a key of ILES_TRUTHS, noise is relative to
    the standard deviation of the data, map is the 'hard' or 'soft' initial condition, start the 'random' or 'linear'
    guess of the interface, prior the weight of the smoothness prior, and note tells arms with one iLES truth apart."""
    id: str
    folder: str
    truth: str
    data: str
    noise: float
    map: str
    start: str
    prior: float
    note: str = ""

    @property
    def dkey(self):
        """Key of common.INV_COLORS: 'field', 'field_noise', or 'contour'."""
        return "field_noise" if (self.data == "field" and self.noise > 0) else self.data

    @property
    def group(self):
        """Arms with the same group differ only in the prior."""
        return (self.truth, self.dkey, self.map, self.start, self.note)

    def path(self) -> Path:
        return C.INVERSE_ROOT / self.folder

    def report_path(self) -> Path:
        return self.path() / "inverse_report.json"


# benchmarks/nn_counts.py parses the rows of both tables from the text of this file, as _arm(id, folder, ...)
_arm = Arm
# Arms with a twin as truth, in display order: C1 to C3 with the linear twin, S1, S2, and S6 (soft initial condition)
# and C5 to C7 (hard) with the nonlinear twin, and M1 with the multi-mode twin. The suffix r0 means without the prior.
ARMS = (
    _arm("C1", "inv_field_n0_s0_local_twin-lin05_hardp0_t3-6-9-12_hard", "lin05_hardp0", "field", 0.0, "hard", "random", 1e-4),
    _arm("C1r0", "inv_field_n0_s0_local_twin-lin05_hardp0_t3-6-9-12_hard_reg0", "lin05_hardp0", "field", 0.0, "hard", "random", 0.0),
    _arm("C2", "inv_field_n5_s0_local_twin-lin05_hardp0_t3-6-9-12_hard", "lin05_hardp0", "field", 0.05, "hard", "random", 1e-4),
    _arm("C2r0", "inv_field_n5_s0_local_twin-lin05_hardp0_t3-6-9-12_hard_reg0", "lin05_hardp0", "field", 0.05, "hard", "random", 0.0),
    _arm("C3", "inv_contour_n0_s0_local_twin-lin05_hardp0_t3-6-9-12_hard", "lin05_hardp0", "contour", 0.0, "hard", "random", 1e-4),
    _arm("C3r0", "inv_contour_n0_s0_local_twin-lin05_hardp0_t3-6-9-12_hard_reg0", "lin05_hardp0", "contour", 0.0, "hard", "random", 0.0),
    _arm("S1", "inv_field_n0_s0_local_twin-nl05_hardp0_unif_t20", "nl05_hardp0_unif_t20", "field", 0.0, "soft", "random", 1e-4),
    _arm("S2", "inv_contour_n0_s0_local_twin-nl05_hardp0_unif_t20", "nl05_hardp0_unif_t20", "contour", 0.0, "soft", "random", 1e-4),
    _arm("S6r0", "inv_field_n0_s0_local_twin-nl05_hardp0_unif_t20_ti-linear_reg0", "nl05_hardp0_unif_t20", "field", 0.0, "soft", "linear", 0.0),
    _arm("C5", "inv_field_n0_s0_local_twin-nl05_hardp0_unif_t20_hard", "nl05_hardp0_unif_t20", "field", 0.0, "hard", "random", 1e-4),
    _arm("C5r0", "inv_field_n0_s0_local_twin-nl05_hardp0_unif_t20_hard_reg0", "nl05_hardp0_unif_t20", "field", 0.0, "hard", "random", 0.0),
    _arm("C6", "inv_field_n0_s0_local_twin-nl05_hardp0_unif_t20_hard_ti-linear", "nl05_hardp0_unif_t20", "field", 0.0, "hard", "linear", 1e-4),
    _arm("C6r0", "inv_field_n0_s0_local_twin-nl05_hardp0_unif_t20_hard_ti-linear_reg0", "nl05_hardp0_unif_t20", "field", 0.0, "hard", "linear", 0.0),
    _arm("C7r0", "inv_contour_n0_s0_local_twin-nl05_hardp0_unif_t20_hard_ti-linear_reg0", "nl05_hardp0_unif_t20", "contour", 0.0, "hard", "linear", 0.0),
    _arm("M1", "inv_field_n0_s0_local_twin-mm_chain_t2.5-5-7.5-10_hard", "mm_chain", "field", 0.0, "hard", "random", 1e-4),
    _arm("M1r0", "inv_field_n0_s0_local_twin-mm_chain_t2.5-5-7.5-10_hard_reg0", "mm_chain", "field", 0.0, "hard", "random", 0.0),
)
_NPTS = r"$N_\mathrm{pts} = %d$"
# Arms with an iLES as truth: I3, I1, and I4 with the single mode on N_pts = 280, 560, and 1120. E1, E2, and E3 repeat
# I1 with 16 snapshots, with 8192 points per snapshot, and with the first three snapshots. I2b and I2 use the multi-mode
# layer with four and three snapshots.
ILES_ARMS = (
    _arm("I3", "inv_field_n0_s0_local_pyranda-RT_2D_N280_hard_ti-linear_reg0", "iles_single", "field", 0.0, "hard",
         "linear", 0.0, note=_NPTS % 280),
    _arm("I1", "inv_field_n0_s0_local_pyranda-RT_2D_N560_hard_ti-linear_reg0", "iles_single", "field", 0.0, "hard",
         "linear", 0.0, note=_NPTS % 560),
    _arm("I4", "inv_field_n0_s0_local_pyranda-RT_2D_N1120_hard_ti-linear_reg0", "iles_single", "field", 0.0, "hard",
         "linear", 0.0, note=_NPTS % 1120),
    _arm("E1", "inv_field_n0_s0_local_pyranda-RT_2D_N560_dt1_hard_ti-linear_reg0", "iles_single", "field", 0.0,
         "hard", "linear", 0.0, note=_NPTS % 560 + ", E1"),
    _arm("E2", "inv_field_n0_s0_local_pyranda-RT_2D_N560_n8192_hard_ti-linear_reg0", "iles_single", "field", 0.0,
         "hard", "linear", 0.0, note=_NPTS % 560 + ", E2"),
    _arm("E3", "inv_field_n0_s0_local_pyranda-RT_2D_N560_t5-10-15_hard_ti-linear_reg0", "iles_single", "field",
         0.0, "hard", "linear", 0.0, note=_NPTS % 560 + ", E3"),
    _arm("I2b", "inv_field_n0_s0_local_pyranda-RT_2D_mm_N560_hard_reg0", "iles_mm", "field", 0.0, "hard",
         "random", 0.0, note=_NPTS % 560),
    _arm("I2", "inv_field_n0_s0_local_pyranda-RT_2D_mm_N560_t5-10-15_hard_reg0", "iles_mm", "field", 0.0, "hard",
         "random", 0.0, note=_NPTS % 560 + ", 3 snapshots"),
)
ALL_ARMS = ARMS + ILES_ARMS

# title and observation times [solver units] of the twins, in the order of the figure columns
TWINS = {
    "lin05_hardp0": {"title": r"linear twin, $a_0 = 0.05$", "obs": [3.0, 6.0, 9.0, 12.0]},
    "nl05_hardp0_unif_t20": {"title": r"nonlinear twin, $a_0 = 0.5$", "obs": [5.0, 10.0, 15.0, 20.0]},
    "mm_chain": {"title": r"multi-mode twin, $n_m = 2, 3, 5, 7$", "obs": [2.5, 5.0, 7.5, 10.0]},
}

# Names, row titles, and observation times of the iLES truths. case and grid select the simulation that is drawn, and
# phys_run names the training (common.RUNS) with the same physics.
ILES_TRUTHS = {
    "iles_single": {"name": "iLES, single mode",
                    "row": "iLES, single mode\n" + _NPTS % 560, "obs": [5.0, 10.0, 15.0, 20.0],
                    "case": "single", "grid": 560, "phys_run": "chain"},
    "iles_mm": {"name": "iLES, multi-mode",
                "row": "iLES, multi-mode\n" + _NPTS % 560, "obs": [5.0, 10.0, 15.0, 20.0],
                "case": "mm", "grid": 560, "phys_run": "mm_chain"},
}
TRUTHS = {**TWINS, **ILES_TRUTHS}
# (truth, data) columns of the LaTeX table for the arms with an iLES truth
ILES_TABLE = {
    "I3": (r"iLES, $N_\mathrm{pts} = 280$", "field"),
    "I1": (r"iLES, $N_\mathrm{pts} = 560$", "field"),
    "I4": (r"iLES, $N_\mathrm{pts} = 1120$", "field"),
    "E1": (r"iLES, $N_\mathrm{pts} = 560$", "field, 16 snapshots (E1)"),
    "E2": (r"iLES, $N_\mathrm{pts} = 560$", "field, 8192 points (E2)"),
    "E3": (r"iLES, $N_\mathrm{pts} = 560$", r"field, $t = 5$, 10, 15 (E3)"),
    "I2b": (r"iLES multi-mode, $N_\mathrm{pts} = 560$", "field"),
    "I2": (r"iLES multi-mode, $N_\mathrm{pts} = 560$", r"field, $t = 5$, 10, 15"),
}


@dataclass
class ArmState:
    """An arm and its report. The state is 'report', or 'training' without a readable report."""
    arm: Arm
    state: str
    report: dict | None = None

    @property
    def id(self):
        return self.arm.id

    @property
    def done(self):
        return self.state == "report"


# ---- reports ----
def load_report(arm):
    """ArmState of one arm. A report that does not parse counts as missing, as the trainer may be writing it."""
    p = arm.report_path()
    if not p.exists():
        return ArmState(arm, "training")
    try:
        rep = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return ArmState(arm, "training")
    if not isinstance(rep, dict):
        return ArmState(arm, "training")
    return ArmState(arm, "report", rep)


def load_reports(arms=ARMS, log=print):
    """ArmState of every arm, in the order given."""
    states = [load_report(a) for a in arms]
    missing = [s.id for s in states if not s.done]
    if missing:
        log(f"[arms] no report of {', '.join(missing)}")
    return states


def main_arms(states):
    """One finished arm per group: the arm without the smoothness prior, else the arm with it."""
    groups, order = {}, []
    for s in states:
        g = s.arm.group
        if g not in groups:
            groups[g] = []
            order.append(g)
        groups[g].append(s)
    out = []
    for g in order:
        ss = groups[g]
        pick = next((s for s in ss if s.arm.prior == 0.0 and s.done), None)
        pick = pick or next((s for s in ss if s.arm.prior != 0.0 and s.done), None)
        if pick is not None:
            out.append(pick)
    return out


def by_truth(states):
    """{truth: [ArmState]} in the order of TRUTHS."""
    out = {t: [] for t in TRUTHS}
    for s in states:
        out.setdefault(s.arm.truth, []).append(s)
    return out


# ---- histories ----
def amp_history(rep):
    """Training history of a report: epoch [n], ratio = a_m/a_m,true [n, modes] (NaN for modes that the truth does not
    have), and delta_ratio = Delta/Delta_true [n]."""
    H = rep.get("history") or []
    c = np.array([h["c"] for h in H], float) if H else np.zeros((0, len(rep.get("modes", []))))
    s = np.array([h["s"] for h in H], float) if H else np.zeros_like(c)
    a = np.hypot(c, s)
    a_true = np.asarray(rep.get("a_true", np.hypot(rep["c_true"], rep["s_true"])), float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(a_true > 0, a / np.where(a_true > 0, a_true, 1.0), np.nan)
    d_true = float(rep.get("delta_true", np.nan))
    delta = np.array([np.nan if h.get("delta") is None else float(h["delta"]) for h in H], float)
    return {"epoch": np.array([int(h["epoch"]) for h in H], int), "ratio": ratio, "delta_ratio": delta / d_true}


def eta0(rep, y, which="rec", Ly: float = 2.0 * math.pi):
    """Initial interface eta_0(y) - L_x/2 = sum_m [c_m cos(m k1 y) + s_m sin(m k1 y)] with k1 = 2 pi / L_y, from the
    recovered ('rec') or the true ('true') coefficients."""
    c, s = np.asarray(rep[f"c_{which}"], float), np.asarray(rep[f"s_{which}"], float)
    m = np.asarray(rep["modes"], float)
    y = np.asarray(y, float)
    ang = np.multiply.outer(y, m * (2.0 * math.pi / float(Ly)))
    return np.cos(ang) @ c + np.sin(ang) @ s


def _icfg(rep):
    from ..inverse import InverseCfg
    known = set(InverseCfg.__dataclass_fields__)
    inv = {k: v for k, v in (rep.get("inverse") or {}).items() if k in known}
    return InverseCfg(**inv)


def theta_lr(rep):
    """Factor on the learning rates of the interface parameters at every epoch (inverse.theta_lr_factor)."""
    from ..inverse import theta_lr_factor
    icfg = _icfg(rep)
    epochs = int(rep.get("epochs") or 4000)
    freeze = int(round(float(icfg.freeze_frac) * epochs))
    return np.array([theta_lr_factor(icfg, e, epochs, freeze) for e in range(epochs)], float)


def lr_decay_epoch(rep, level: float = 0.1):
    """First epoch after the peak at which theta_lr has fallen to `level`, None for constant learning rates."""
    if _icfg(rep).lr_ic_schedule == "constant":
        return None
    f = theta_lr(rep)
    k = int(np.argmax(f))
    below = np.nonzero(f[k:] <= level)[0]
    return int(k + below[0]) if below.size else None


def truth_fit(state):
    """Fit of a finished arm to its truth over time, {n_pts, modes, rows: [{t, Y_err, amp, amp_twin}]}, from the report,
    else from the file of cache.soft_truth_fit, else None."""
    if not state.done:
        return None
    tf = state.report.get("truth_fit")
    if tf:
        return tf
    p = C.CACHE / "inverse" / state.arm.folder / "truth_fit.json"
    return json.loads(p.read_text()) if p.exists() else None


# styles by initial condition and start, in legend order (keys of common.MAP_LS)
STYLE_KEYS = ("hard", "soft", "linear", "soft_linear")
STYLE_LABELS = {"hard": "hard IC", "soft": "soft IC", "linear": "linear start", "soft_linear": "soft IC, linear start"}


def style_key(arm):
    """Style of an arm, one of STYLE_KEYS. 'linear' is a hard initial condition with the linear start."""
    if arm.start == "linear":
        return "soft_linear" if arm.map == "soft" else "linear"
    return "soft" if arm.map == "soft" else "hard"


def arm_style(arm):
    """{color, ls, bar} of an arm: the color by data type, the line style and the bar fill (kwargs of ax.bar) by initial
    condition and start."""
    col = C.INV_COLORS[arm.dkey]
    key = style_key(arm)
    ls = C.MAP_LS[key]
    if key == "soft_linear":
        bar = dict(facecolor="white", edgecolor=col, hatch="////..", lw=0.8)
    elif key == "soft":
        bar = dict(facecolor="white", edgecolor=col, hatch="////", lw=0.8)
    elif key == "linear":
        bar = dict(facecolor=col, edgecolor="white", hatch="..", lw=0.0)
    else:
        bar = dict(facecolor=col, edgecolor=col, lw=0.4)
    return {"color": col, "ls": ls, "bar": bar}
