"""Toolbox for all figures: style, axis labels, colors, data access, reference curves, label placement, and output.

Times are in solver units. The figures plot them over tau_0 (time_scale), widths over lambda_0 = L_y/4 (width_scale),
and velocities over U_0 = lambda_0 / tau_0 (scales).
"""
from __future__ import annotations

import json
import math
import os
import re
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.legend import Legend  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import Bbox, ScaledTranslation  # noqa: E402

from .. import plotting as P  # noqa: E402
from .. import rtdiag as R  # noqa: E402

# ---- paths ----
CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("RTPINN_DATA") or CODE).resolve()  # the folder that holds results/
RESULTS = ROOT / "results"
FIG_ROOT = RESULTS / "figures"  # <stem>.pdf and <stem>.png, such as main/growth.pdf
CACHE = FIG_ROOT / "cache"  # evaluations that the figures read
PYRANDA_ROOT = RESULTS / "pyranda"  # one folder RT_2D_...N<N> per iLES
_ILES_SKIPPED = set()
INVERSE_ROOT = RESULTS / "inverse"


# ---- style ----
# font sizes by role [pt]: box for parameter lines, note for labels inside the axes, and panel for panel letters
FS = dict(P.FS, box=9.0, note=7.5, panel=10.0, title=8.0)
# line widths [pt], with frame for the gray frame around a map panel
LW = dict(P.LW, frame=2.0)
# figure sizes [in]
FIGSIZE = dict(P.FIGSIZE, grid2x3=(7.0, 5.2))
WIDTH_DOUBLE = 7.0
OPEN_MEW = 2.0  # edge width of open markers [pt]
FADE_ALPHA = 0.3  # opacity of a curve beyond the validated window of the solver (plot_trusted)
# line width factor beyond the validated window
FADE_LW = 2.0 / 3.0
SPAN_COLOR = "0.82"  # shading beyond the validated window (mark_spans)
FRAME_COLOR = SPAN_COLOR  # frame of a map panel beyond the validated window (frame_panel)
LOG_CUT = 1e-20  # the limits of a log axis ignore smaller values (round-off)
FLOOR = 1e-12  # values at or below it are drawn there, as open markers (floor_markers)
FLOOR_TEXT = r"$\leq 10^{-12}$"  # label of the line at FLOOR
REF_ON_BLACK = "0.45"  # reference lines beside black data (ref_color)
# gap between a label inside the axes and a spine with ticks [pt], 1.5 more than the length of a major tick
TEXT_CLEAR_PT = 5.0
# pad of the patch behind a label [font sizes]
NOTE_PAD = 0.15


# ---- color maps ----
# color map, limits, and color-bar ticks of all maps of Y_h
Y_CMAP = "jet"
Y_LIM = (0.0, 1.0)
Y_TICKS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
# color map of profiles at successive instants, continued from its dark end to black (time_colors)
TIME_CMAP = "Blues"
# part of the map in use, without the light end that is hard to see on white
TIME_CMAP_RANGE = {"Blues": (0.30, 1.0)}
# color of the exact initial state
EXACT_COLOR = "#FF0000"


def lightness(color):
    """CIE lightness L* of an sRGB color, from 0 (black) to 100 (white)."""
    rgb = np.array(mpl.colors.to_rgb(color))
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    Y = float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])
    return 116.0 * Y ** (1.0 / 3.0) - 16.0 if Y > 216.0 / 24389.0 else 24389.0 / 27.0 * Y


def _time_black_share(key):
    """Share of the time ramp that fades the map to black, set so that the lightness falls evenly along the ramp."""
    lo, hi = TIME_CMAP_RANGE[key]
    base = mpl.colormaps[key]
    return min(0.5, max(0.05, lightness(base(hi)) / max(lightness(base(lo)), 1e-9)))


def _time_rgba(key, f):
    """RGBA [len(f), 4] of the time ramp at the positions f, from 0 (first instant) to 1 (last instant, black)."""
    f = np.clip(np.atleast_1d(np.asarray(f, float)), 0.0, 1.0)
    lo, hi = TIME_CMAP_RANGE[key]
    base = mpl.colormaps[key]
    share = _time_black_share(key)
    head = f <= 1.0 - share + 1e-12
    out = np.empty((f.size, 4))
    out[head] = base(lo + (hi - lo) * np.minimum(f[head] / (1.0 - share), 1.0))
    w = np.clip((f[~head] - (1.0 - share)) / share, 0.0, 1.0)  # 0 at the dark end of the map, 1 at black
    dark = np.asarray(base(hi), float)[:3]
    out[~head] = np.c_[np.clip(np.outer(1.0 - w, dark), 0.0, 1.0), np.ones(w.size)]
    return out


def time_colors(n):
    """n hex colors for profiles at successive instants, from light blue to black."""
    f = np.linspace(0.0, 1.0, int(n)) if int(n) > 1 else np.array([0.0])
    return [mpl.colors.to_hex(c) for c in _time_rgba(TIME_CMAP, f)]


def use_style():
    """Set the style of all figures. Call it before creating a figure."""
    P.use_style()
    mpl.rcParams.update({"legend.scatterpoints": 1, "axes.titlesize": FS["title"], "hatch.linewidth": 0.7})


# ---- notation ----
SOLVER_LABELS = {"baseline": "PINN, baseline", "soft": "PINN, soft IC", "hard": "PINN, hard IC",
                 "chain": "PINN, hard IC, marching"}
# time marching with windows of 20 time units, drawn for comparison
EXTRA_LABELS = {"chain_w20": r"PINN, hard IC, marching,$\,\approx\,1.1\,\tau_0$ windows"}
LABELS = {
    # position, time, and growth
    "time": r"Time $t/\tau_0$ [-]", "height": r"Height $x$ [-]", "lateral": r"Lateral position $y$ [-]",
    "h": r"Mixing width $h/\lambda_0$ [-]", "hdot": r"Growth velocity $\dot{h}/U_0$ [-]",
    "Frb": r"Froude number $\mathrm{Fr}_b$ [-]",
    "alpha": r"Growth parameter $\alpha$ [-]", "tips": r"Tip amplitude $a/\lambda_0$ [-]",
    # theta is the global mixing fraction, and Theta the profile over x
    "theta": r"Mixing fraction $\bar{\Theta}$ [-]", "Theta": r"Mixing fraction $\Theta$ [-]",
    "Xbar": r"Heavy-fluid fraction $\overline{Y}_{\!h}$ [-]",
    "Y": r"Mass fraction $Y_h$ [-]", "rho_bar": r"Density $\overline{\rho}$ [-]",
    "omega": r"Vorticity $\omega_z\tau_0$ [-]",
    "uspur": r"Velocity $|\mathbf{u}|_\mathrm{rms}/U_0$ [-]",
    # (d_x p_bar + rho_bar g) / (rho_bar g), which is zero in hydrostatic balance
    "resid_n": r"Residual $1 + \partial_x\overline{p}/(\overline{\rho}\,g)$ [-]",
    # eta is the column height L_x - int Y_h dx, and eta0 the initial interface eta_0(y)
    "eta": r"Interface $\eta - L_x/2$ [-]", "eta0": r"Interface $\eta_0 - L_x/2$ [-]",
    "mode_no": r"Mode number $n_m$ [-]", "a4": r"Mode amplitude $a_4/a_0$ [-]",
    "am": r"Amplitude $a_m/a_m(0)$ [-]", "a4_ratio": r"Ratio $a_4/(a_0\,\cosh(\gamma\, t))$ [-]",
    "gamma": r"Growth rate $\gamma\,\tau_0$ [-]",
    # training and errors, with L_f the PDE loss of the frozen initial state
    "loss": r"Loss $\mathcal{L}$ [-]", "loss_pde": r"Loss $\mathcal{L}_\mathrm{PDE}$ [-]",
    "share": r"Loss share $\omega_i\mathcal{L}_i/\mathcal{L}$ [-]",
    "epoch": r"Epoch [-]", "wall": r"Wall time $t_\mathrm{wall}$ [h]",
    "llf": r"Ratio $\mathcal{L}_\mathrm{PDE}/\mathcal{L}_\mathrm{f}$ [-]",
    "ic_err": r"IC error $\varepsilon_0$ [-]", "bc_err": r"BC error $\varepsilon_b$ [-]",
    "growth20": r"Growth $a_4/a_0$ [-]",
    # Bayesian optimization
    "nw": r"Width $n_\mathrm{w}$ [-]", "nd": r"Depth $n_\mathrm{d}$ [-]", "J": r"Growth score $J$ [-]",
    "trial": r"Trial [-]",
    # mixing measures (rtpinn.mixing)
    "length": r"Interface length $L_c/L_y$ [-]", "mixedfrac": r"Mixed-fluid share $f_m$ [-]",
    "pdf": r"Probability density $P$ [-]", "spec_Y": r"Spectrum $E_Y$ [-]",
    "b": r"Correlation $b$ [-]", "ax": r"Mass flux $a_x/U_0$ [-]", "Rii": r"Normal stress $R_{ii}/U_0^2$ [-]",
    # inverse problem
    "amp": r"Amplitude $a_m$ [-]", "ratio_a": r"Ratio $a_m/a_{m,\mathrm{true}}$ [-]",
    "ratio_delta": r"Ratio $\Delta/\Delta_\mathrm{true}$ [-]",
    "ratio_at": r"Ratio $a_m(t)/a_{m,\mathrm{true}}(t)$ [-]",
    "err_amp": r"Amplitude error [-]", "err_phase": r"Phase error [rad]", "err_thick": r"Thickness error [-]",
    "false_energy": r"False energy [-]",
}


# integral sign with the space that mathtext needs in front of the integrand
INT = r"\int\;\;"


# labels with the definition of the quantity, for axes that are long enough (def_label)
LABELS_DEF = {
    "h": (r"Mixing width $h/\lambda_0$, "
          rf"$h \equiv 4{INT}\overline{{Y}}_{{\!h}}(1 - \overline{{Y}}_{{\!h}})\,\mathrm{{d}}x$ [-]"),
    "alpha": r"Growth parameter $\alpha \equiv \dot{h}^2/(4\mathrm{A_t}\,g\,h)$ [-]",
    "Frb": r"Froude number $\mathrm{Fr}_b \equiv \dot{a}_b/(\mathrm{A_t}\,g\,\lambda_0/(1 + \mathrm{A_t}))^{1/2}$ [-]",
    "theta": (rf"Mixing fraction $\bar{{\Theta}} \equiv {INT}\overline{{Y_hY_\ell}}\,\mathrm{{d}}x/"
              rf"{INT}\overline{{Y}}_{{\!h}}(1 - \overline{{Y}}_{{\!h}})\,\mathrm{{d}}x$ [-]"),
    "Theta": r"Mixing fraction $\Theta \equiv 4\,\overline{Y_hY_\ell}$ [-]",
    # defines the r of RESID_TWIN_LABEL
    "resid_n": r"Residual $r \equiv 1 + \partial_x\overline{p}/(\overline{\rho}\,g)$ [-]",
    # second moments
    "b": r"Correlation $b \equiv \overline{\rho}\,\overline{(1/\rho)} - 1$ [-]",
    "ax": r"Mass flux $a_x/U_0$, $a_x \equiv \overline{\rho^{\prime}u^{\prime}}/\overline{\rho}$ [-]",
}


def def_label_lines(key, two_line=False):
    """LABELS_DEF[key], with the words on a line of their own if two_line. None for a key without a definition."""
    s = LABELS_DEF.get(key)
    if s is None or not two_line:
        return s
    i = s.find("$")
    return s if i <= 0 else s[:i].rstrip(" ,") + "\n" + s[i:]


def def_label(ax, key, two_line=False):
    """Set the y label of ax to LABELS_DEF[key] if it fits the height of the axes (two_line also tries two lines), else
    to LABELS[key]. Call it after finish_grid. Returns the text."""
    for s in (def_label_lines(key), def_label_lines(key, True) if two_line else None):
        if s:
            ax.set_ylabel(s)
            if ax.yaxis.label.get_window_extent(_renderer(ax.figure)).height <= ax.bbox.height:  # needs no redraw
                return s
    ax.set_ylabel(LABELS[key])
    return LABELS[key]


def def_labels(items, two_line=False):
    """def_label for several (ax, key) of one figure, with one common new layout. Returns the texts."""
    fig = items[0][0].figure
    before = [ax.yaxis.label.get_text() for ax, _ in items]
    got = [def_label(ax, key, two_line) for ax, key in items]
    if got != before and relayout(fig):
        again = [def_label(ax, key, two_line) for ax, key in items]
        if again != got:
            relayout(fig)
        got = again
    return got


def scales(phys):
    """(tau_0, lambda_0, U_0), with lambda_0 = L_y/4 for any initial modes, tau_0 = sqrt(lambda_0 / (A_t g)), and
    U_0 = lambda_0 / tau_0."""
    return P._scales(phys)


def time_scale(phys):
    """Time scale tau_0, by which plotted times are divided."""
    return scales(phys)[0]


def width_scale(phys):
    """Length scale lambda_0 = L_y/4, by which plotted widths are divided."""
    return scales(phys)[1]


def t_text(t, tau0):
    r"""Text '$t/\tau_0 = 0.56$' of the time t [solver units]."""
    return rf"$t/\tau_0 = {float(t) / float(tau0):.2f}$"


def iles_label(N):
    return rf"iLES, $N_\mathrm{{pts}} = {int(N)}$"


# ---- palettes and line styles ----
# neural solvers
FWD_COLORS = {"baseline": "#0000FF", "soft": "#DAA520", "hard": "#008080", "chain": "#8B0000"}
# time marching with windows of 20 time units
CHAIN_W20_COLOR = "#781ec3"
EXTRA_COLORS = {"chain_w20": CHAIN_W20_COLOR}
# iLES by grid N_pts
ILES_COLORS = {140: "#332288", 280: "#9467bd", 560: "#8c564b", 1120: "#2ca02c"}
# inverse problems by data type
INV_COLORS = {"field": "#D55E00", "field_noise": "#CC79A7", "contour": "#56B4E9"}
INV_DATA_LABELS = {"field": "field", "field_noise": "field, noise 5 [%]", "contour": "contour"}
# SOAP has the color of the soft-IC solver, which is trained with it
OPT_COLORS = {"adam": "#7570B3", "soap": FWD_COLORS["soft"]}
OPT_LS = {"tanh": "-", "siren": (0, (6, 3))}
# tau_0 of the default problem (L_y = 2 pi, A_t = 0.5, g = 0.01), 17.72 time units
TAU0_DEFAULT = math.sqrt((2.0 * math.pi / 4.0) / (0.5 * 0.01))


# dash patterns of the reference lines [pt]
LS = {
    "theory": (0, (6, 3)),  # linear theory of the diffuse interface
    "sharp": (0, (1.2, 2.0)),  # linear theory of a sharp interface
    "level": (0, (6, 3)),  # horizontal levels
    "truth": (0, (6, 3)),  # true values of the inverse problems
    "pass": (0, (6, 3)),  # pass level L_PDE/L_f = 0.5
    "frozen": (0, (1.2, 2.0)),  # frozen initial state, L_PDE/L_f = 1
    "no_growth": (0, (1.2, 2.0)),  # no growth, a/a_0 = 1
    "floor": (0, (1.2, 2.0)),  # floor line of floor_markers
    "event": (0, (6, 2, 1.5, 2, 1.5, 2)),  # training events and observation times
    "window": (0, (6, 2, 1.5, 2, 1.5, 2)),  # window edges of time marching
    "iles": (0, (6, 2, 1.5, 2)),  # values of an iLES
    "quad": (0, (3.0, 1.5)),  # self-similar growth
    "transition": (0, (9.0, 2.0, 3.0, 2.0)),  # turbulent transition
}
EXACT_LS = LS["truth"]


def exact_kw():
    """Line keywords of the exact initial state, drawn on top of the curves and marked as a reference (gid 'ref')."""
    return dict(color=EXACT_COLOR, ls=EXACT_LS, lw=LW["ref"], gid="ref", zorder=6)


def exact_sample(label):
    """Legend handle of the exact initial state."""
    return sample(label, color=EXACT_COLOR, ls=EXACT_LS, lw=LW["ref"])


COMP_LS = {"pde": (0, (6, 3)), "ic": (0, (1.2, 2.0)), "bc": (0, (6, 2, 1.5, 2))}
TIP_LS = {"bubble": "-", "spike": (0, (6, 3))}
# inverse problems by initial condition and start (arms.style_key)
MAP_LS = {"hard": "-", "soft": (0, (1.2, 2.0)), "linear": (0, (6, 2, 1.5, 2)), "soft_linear": (0, (6, 2, 6, 2, 1.5, 2))}
MODE_MARKERS = {2: "o", 3: "s", 5: "^", 7: "v"}
# multi-mode and single-mode neural solvers, and iLES
GROUP_MARKERS = {"pinn_mm": "o", "single": "s", "iles": "^"}


# ---- registry of trainings ----
# folders of the trainings, relative to ROOT
RUNS = {
    # single mode n_m = 4, a_0 = 0.5
    "baseline": "results/runs/baseline_local",
    "soft": "results/runs/enhanced_local",
    "hard": "results/growth/nl05_hardp0_unif_t20",
    # time marching with windows of 5 time units to t = 30, and with windows of 20 time units to t = 100
    "chain": "results/growth/nl05_chain_w5",
    "chain_w20": "results/growth/nl05_chain_w20",
    # multi-mode n_m = 2, 3, 5, 7
    "mm_soft": "results/runs/mm_twin_local",
    "mm_hard": "results/growth/mm_hardp0",
    "mm_chain": "results/growth/mm_chain",
    # linear growth of a single mode, a_0 = 0.01 (lin01) and 0.05 (lin05)
    "lin01_baseline": "results/runs/linear_baseline_local",
    "lin01_soft": "results/runs/linear_enhanced_local",
    "lin01_hard": "results/growth/lin01_hard",
    "lin05_soft": "results/growth/lin05_soft",
    "lin05_hard": "results/growth/lin05_hardp0",
    # optimizer and activation, with the soft IC
    "adam_tanh": "results/runs/adam_tanh_local",
    "adam_siren": "results/runs/adam_siren_local",
    "soap_tanh": "results/runs/enhanced_local",
    "soap_siren": "results/runs/soap_siren_local",
}
# keys of the trainings in the palettes and label tables
RUN_KEYS = {"baseline": "baseline", "soft": "soft", "hard": "hard", "chain": "chain", "chain_w20": "chain_w20",
            "mm_soft": "soft", "mm_hard": "hard", "mm_chain": "chain",
            "lin01_baseline": "baseline", "lin01_soft": "soft", "lin01_hard": "hard", "lin05_soft": "soft",
            "lin05_hard": "hard"}
# rows of the ablation from the top (label, folder), where a plus sign adds one enhancement to the row above
ABLATION = [
    ("baseline", "results/runs/baseline_local"),
    ("+ scaling and Xavier", "results/runs/c1_nondim_local"),
    ("+ Fourier features", "results/runs/c2_fourier_local"),
    ("+ interface IC points", "results/runs/c3_icband_local"),
    ("+ grad-norm weights", "results/runs/c4_gradnorm_local"),
    ("+ RAD sampling", "results/runs/c5_rad_local"),
    ("+ SOAP", "results/runs/c6_soap_local"),
    ("+ FP64", "results/runs/enhanced_local"),
    ("+ L-BFGS", "results/runs/enhanced_lbfgs_local"),
    ("hard IC", "results/growth/nl05_hardp0_unif_t20"),
    ("hard IC, marching", RUNS["chain"]),
]


def run_path(name_or_path) -> Path:
    """Absolute path of a key of RUNS, or of a path relative to ROOT."""
    p = RUNS.get(str(name_or_path), name_or_path)
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def chain_edges(rd):
    """Window edges [0, t_1, ..., t_K] of a time-marching chain (chain.json), or None for a single network."""
    p = run_path(rd) / "chain.json"
    if not p.exists():
        return None
    return [float(v) for v in json.loads(p.read_text())["windows"]]


# ---- validated windows ----
# (t_ok, t_marg) of the marching solvers [solver units]. Up to t_ok, the PDE loss stays below half that of the
# frozen initial state. Curves are faded beyond t_ok and end at t_marg (plot_trusted).
TRUST = {"nl05_chain_w5": (17.5, 30.0), "nl05_chain_w20": (20.0, 40.0), "mm_chain": (15.0, 15.0)}


def trust_window(name, t_max):
    """(t_ok, t_marg) of a training by folder name, both t_max if TRUST has no entry."""
    if name in TRUST:
        a, b = TRUST[name]
        return float(a), float(b)
    t = float(t_max)
    return t, t


# ---- cases ----
class Case:
    """A case to plot: label, data d, color, kind ('pinn' or 'iles'), path, name (folder), key (palette), phys
    (Physics), windows (edges of a chain), t_end (last sample), and the validated window t_ok and t_marg (see TRUST, by
    default t_end). Times are in solver units."""

    def __init__(self, label, d, color, kind="pinn", path=None, *, name=None, key=None, phys=None, t_ok=None,
                 t_marg=None, windows=None):
        self.label, self.d, self.color, self.kind, self.path = label, d, color, kind, path
        self.name = name if name is not None else (Path(path).name if path is not None else label)
        self.key, self.phys, self.windows = key, phys, windows
        t = d.get("t") if isinstance(d, dict) else None
        self.t_end = float(t[-1]) if t is not None and len(t) else None
        te = self.t_end if self.t_end is not None else math.inf
        self.t_ok = float(t_ok) if t_ok is not None else te
        self.t_marg = float(t_marg) if t_marg is not None else te


# ---- data of the neural solvers ----
# grid N_pts on which the bubble and spike tips of the neural solvers are measured, since their interface can be
# thinner than a cell of the grid of eval.npz
TIPS_N = 1120
TIPS_FILE = f"tips_n{TIPS_N}.npz"
TIPS_VERSION = 1


def fine_tips(rd, d):
    """Tips {t, a_b, a_s, n_pts} of a run folder on the TIPS_N grid (cache.save_tips), or None without a valid file.
    A file is valid if its copy of the tips in eval.npz equals those in d, the arrays of eval.npz."""
    rd = run_path(rd)
    p = CACHE / rd.name / TIPS_FILE
    if not p.exists():
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            f = {k: np.asarray(z[k], float) for k in ("t", "a_b", "a_s", "a_b_eval", "a_s_eval")}
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return None
    if meta.get("tips_version") != TIPS_VERSION or int(meta.get("params", {}).get("n_pts", -1)) != TIPS_N:
        return None
    if f["t"].size == 0:
        return None
    t = np.asarray(d["t"], float)
    idx = np.clip(np.searchsorted(t, f["t"] - 1e-9), 0, t.size - 1)
    if np.any(np.abs(t[idx] - f["t"]) > 1e-9):
        return None
    for k in ("a_b", "a_s"):
        if not np.array_equal(np.asarray(d[k], float)[idx], f[k + "_eval"], equal_nan=True):
            return None
    return {"t": f["t"], "a_b": f["a_b"], "a_s": f["a_s"], "n_pts": TIPS_N}


def load_eval(rd):
    """(d, info) of a run folder: the arrays of eval.npz, with the tips of fine_tips added as tips_t, tips_a_b,
    tips_a_s, and tips_n_pts if there are any, and eval.json (or None)."""
    rd = run_path(rd)
    with np.load(rd / "eval.npz") as z:
        d = {k: z[k] for k in z.files}
    ft = fine_tips(rd, d)
    if ft is not None:
        d["tips_t"], d["tips_a_b"], d["tips_a_s"] = ft["t"], ft["a_b"], ft["a_s"]
        d["tips_n_pts"] = int(ft["n_pts"])
    ij = rd / "eval.json"
    return d, (json.loads(ij.read_text()) if ij.exists() else None)


def load_config(rd):
    """Configuration (RunCfg) of a run or chain folder."""
    from ..config import RunCfg
    return RunCfg.load(run_path(rd) / "config.json")


def case_from_dir(rd, key=None):
    """Case of a run or chain folder (a key of RUNS or a path), with the label and color of the palette `key` and the
    validated window of TRUST."""
    path = run_path(rd)
    d, _ = load_eval(path)
    cfg = load_config(path)
    t_end = float(d["t"][-1])
    t_ok, t_marg = trust_window(path.name, t_end)
    lab = SOLVER_LABELS.get(key) or EXTRA_LABELS.get(key, path.name)
    col = FWD_COLORS.get(key) or EXTRA_COLORS.get(key, "0.5")
    return Case(lab, d, col, "pinn", path, name=path.name, key=key, phys=cfg.physics,
                t_ok=min(t_ok, t_end), t_marg=min(t_marg, t_end), windows=chain_edges(path))


def load_case(name):
    """Case of a key of RUNS."""
    return case_from_dir(name, key=RUN_KEYS.get(name))


def read_log(path):
    """log.csv of a training as a dict of float arrays."""
    return P.read_log(path)


def snapshot_index(c, t, key="t_s"):
    """Index of time t in the snapshots (key 't_s') or samples ('t') of a case or data dict, or None if absent."""
    ts = np.asarray(c.d.get(key, []) if isinstance(c, Case) else c.get(key, []), float)
    if ts.size == 0:
        return None
    i = int(np.argmin(np.abs(ts - float(t))))
    return i if abs(ts[i] - float(t)) <= 1e-6 else None


# ---- iLES ----
# perf.json status of a simulation that has ended
ILES_ENDED = ("done", "nan", "invalid_dt")
# standard interface thickness 2 L_x / ILES_DELTA_N and acoustic CFL number of the iLES
ILES_DELTA_N = 256.0
ILES_CFL = 1.0


def _read_json(path):
    """A JSON file as a dict, None if it is missing or not readable."""
    try:
        out = json.loads(Path(path).read_text())
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    return out if isinstance(out, dict) else None


def _iles_status(rd):
    """(status, content) of perf.json in an iLES folder, ('running', {}) without a readable file."""
    perf = _read_json(Path(rd) / "perf.json")
    if not perf:
        return "running", {}
    return str(perf.get("status") or "unknown"), perf


def _iles_log(key, msg):
    if key not in _ILES_SKIPPED:
        _ILES_SKIPPED.add(key)
        print(msg)


def iles_fork(rd):
    """Record {parent, t, cfl_parent, cfl_child, ...} of an iLES that continues another one from the checkpoint at
    time t (fork.json), or None if it started at t = 0."""
    return _read_json(Path(rd) / "fork.json")


def superseded_by(rd):
    """Folder of the iLES that continues rd from a checkpoint (iles_fork), or None."""
    rd = Path(rd)
    if not rd.parent.exists():
        return None
    for p in sorted(rd.parent.iterdir()):
        if p == rd or not p.is_dir():
            continue
        f = iles_fork(p)
        if f is not None and f["parent"] == rd.name:
            return p
    return None


def iles_cases(phys, case="single", grids=None):
    """One Case per grid N_pts (all, or those in `grids`), coarse to fine, of the finished iLES with the 'single' or
    'mm' interface. The standard folder of a grid comes before the variants, and an iLES that another one continues is
    skipped. The cases also have variant (True for another thickness or CFL number)."""
    from ..reference import find_pyranda, load_pyranda
    if not PYRANDA_ROOT.exists():
        return []
    out = []
    for N, dirs in sorted(find_pyranda(PYRANDA_ROOT, case=case, ic_pressure=phys.ic_pressure).items()):
        if grids and int(N) not in {int(g) for g in grids}:
            continue
        for rd in (Path(p) for p in dirs):
            child = superseded_by(rd)
            if child is not None:
                _iles_log(f"{rd.name}:superseded", f"[figures] iLES {rd.name}: superseded by {child.name} (continued "
                                                    "from its checkpoint after it stopped), skipped")
                continue
            status, _ = _iles_status(rd)
            if status not in ILES_ENDED:
                _iles_log(rd.name, f"[figures] iLES {rd.name}: not finished, skipped")
                continue
            d = load_pyranda(rd, phys)
            t = np.asarray(d.get("t", []), float)
            if t.size < 2:
                _iles_log(f"{rd.name}:short", f"[figures] iLES {rd.name}: {t.size} sample(s) (status {status}), "
                                              "skipped")
                continue
            meta = d.get("meta") or {}
            fork = iles_fork(rd)
            cfl = fork["cfl_parent"] if fork else meta.get("CFL", ILES_CFL)  # that of the first part, if continued
            t_end = float(t[-1])
            c = Case(iles_label(N), d, ILES_COLORS.get(int(N), "0.3"), "iles", rd, name=rd.name,
                     key=f"iles_{N}", phys=phys, t_ok=t_end, t_marg=t_end)
            c.variant = meta.get("delta_n", ILES_DELTA_N) != ILES_DELTA_N or cfl != ILES_CFL
            out.append(c)
            break
    return out


def _dump_time(f):
    """Time [solver units] in the name fields_t<t>.npz of an iLES field file."""
    return float(Path(f).stem.removeprefix("fields_t"))


def require_iles(phys, case="single", grids=None):
    """iles_cases(...), or NeedsData if there are none."""
    cs = iles_cases(phys, case, grids)
    if not cs:
        raise NeedsData("iLES")
    return cs


_FIELDS = OrderedDict()


def iles_fields(c, t, grids=(280,)):
    """Fields {x, y, rho, u, v, p, Yh, T} of an iLES at time t [solver units], or None without a snapshot then. The grid
    N_pts must be in `grids`, since the files of the fine grids are large. The last four snapshots stay in memory."""
    path = Path(c.path)
    m = re.search(r"N(\d+)$", path.name)
    if grids and (m is None or int(m.group(1)) not in grids):
        raise ValueError(f"iles_fields: dumps are loaded for N in {tuple(grids)} only, not {path.name}")
    key = (str(path), round(float(t), 6))
    if key in _FIELDS:
        _FIELDS.move_to_end(key)
        return _FIELDS[key]
    found = next((f for f in sorted(path.glob("fields_t*.npz")) if abs(_dump_time(f) - float(t)) <= 1e-6), None)
    if found is None:
        return None
    with np.load(found) as z:
        fld = {k: z[k] for k in z.files}
    _FIELDS[key] = fld
    while len(_FIELDS) > 4:
        _FIELDS.popitem(last=False)
    return fld


def snapshot(c, key, t, grids=None):
    """(x, y, F [nx, ny]) of a case at time t [solver units], or None without a snapshot then. key is 'rho', 'u', 'v',
    'p', 'Y' (Y_h), 'omega' (dv/dx - du/dy), or 'dp' (p minus the y-average), and grids is that of iles_fields."""
    if key == "omega":
        su, sv = snapshot(c, "u", t, grids), snapshot(c, "v", t, grids)
        if su is None or sv is None:
            return None
        from ..mixing import vorticity
        return su[0], su[1], vorticity(su[0], su[1], su[2], sv[2])
    if key == "dp":
        s = snapshot(c, "p", t, grids)
        return None if s is None else (s[0], s[1], s[2] - s[2].mean(1, keepdims=True))
    if c.kind == "pinn":
        i = snapshot_index(c, t)
        if i is None or (key + "_s") not in c.d:
            return None
        return np.asarray(c.d["x"], float), np.asarray(c.d["y"], float), np.asarray(c.d[key + "_s"][i], float)
    f = iles_fields(c, t) if grids is None else iles_fields(c, t, grids=tuple(grids))
    if f is None:
        return None
    return f["x"], f["y"], np.asarray(f[{"Y": "Yh"}.get(key, key)], float)


# grid N_pts of the field maps of the neural solvers
FIELD_N = 280


def on_iles_grid(c, times, log=print):
    """Neural-solver case with the fields at `times` evaluated on the iLES grid with N_pts = FIELD_N, for maps only,
    since x and y then differ from the grid of the profiles."""
    import copy
    from . import cache as K
    out = copy.copy(c)
    out.d = {**c.d, **K.pinn_snapshots_at(c.path, [float(t) for t in times], FIELD_N, log=log)}
    return out


def cache_json(run, fname):
    """Content of the file <run>/<fname> of rtpinn.figs.cache (run is a folder name). Raises NeedsData without it."""
    p = CACHE / run / fname
    if not p.exists():
        raise NeedsData(f"cache {run}/{fname} (python -m rtpinn.figs.cache --all)")
    return json.loads(p.read_text())


# ---- series ----
def comp_profiles(prof, i=None):
    """Profiles (overline{Y_h}, Theta = 4 overline{Y_h Y_l}) of a data dict, at time index i for arrays [nt, nx]."""
    b, xx = np.asarray(prof["Ybar"], float), np.asarray(prof["YYbar"], float)
    if i is not None:
        b, xx = b[i], xx[i]
    return b, 4.0 * xx


def tip_series(d, sel):
    """(a_b, a_s, n_pts) at the times d['t'][sel]. The tips of the fine grid (load_eval) are taken if they cover
    every time, else the stored ones with n_pts None. A mix of both would put a step into the Froude number."""
    t = np.asarray(d["t"], float)[sel]
    tt = d.get("tips_t")
    if tt is not None and t.size and np.size(tt):
        tt = np.asarray(tt, float)
        idx = np.clip(np.searchsorted(tt, t - 1e-9), 0, tt.size - 1)
        if np.all(np.abs(tt[idx] - t) <= 1e-6):
            return (np.asarray(d["tips_a_b"], float)[idx], np.asarray(d["tips_a_s"], float)[idx],
                    int(d.get("tips_n_pts", TIPS_N)))
    return np.asarray(d["a_b"], float)[sel], np.asarray(d["a_s"], float)[sel], None


def comp_series(d, phys, comp="Y", t_end=None):
    """Growth series of an eval.npz or load_pyranda dict up to t_end, for the mass (comp 'Y') or volume fraction ('V').
    The width is h = 4 int Ybar(1 - Ybar) dx or 6 int Vbar(1 - Vbar) dx, theta the global mixing fraction, T = t/tau_0,
    and _n marks a division by lambda_0 or U_0. Fr_b is None for several modes."""
    if comp not in ("Y", "V"):
        raise ValueError(f"comp must be 'Y' or 'V', not {comp!r}")
    win_time = 5.0
    tau0, lam0, U0 = scales(phys)
    t = np.asarray(d["t"], float)
    te = float(t[-1]) if t_end is None else float(t_end)
    sel = t <= te + 1e-9
    t = t[sel]
    x = np.asarray(d["x"], float)
    if comp == "Y":
        bar, XX = np.asarray(d["Ybar"], float)[sel], np.asarray(d["YYbar"], float)[sel]
        h = np.asarray(d["h_Y4"], float)[sel]
    else:
        bar, XX = np.asarray(d["Vbar"], float)[sel], np.asarray(d["VVbar"], float)[sel]
        h = np.asarray(d["h"], float)[sel]
    g = R.growth_series(t, h, phys.At, phys.gx, win_time)
    hdot = np.asarray(g["hdot"], float)
    tiny = 1e-9 * float(np.nanmax(np.abs(hdot))) if np.isfinite(hdot).any() else 0.0
    alpha = np.where(hdot > tiny, np.asarray(g["alpha"], float), np.nan)  # hdot(0) = 0 up to round-off
    theta = R.trapz(XX, x) / np.maximum(R.trapz(bar * (1.0 - bar), x), 1e-300)
    single = sum(1 for m in phys.modes if abs(float(m[1])) > 0) == 1
    a_b, a_s, tips_n = tip_series(d, sel)
    Fr_b = None
    if single:
        v_ref = math.sqrt(phys.At * abs(phys.gx) * lam0 / (1.0 + phys.At))
        ok = np.isfinite(a_b)
        Fr_b = np.full_like(a_b, np.nan)
        if ok.all() and t.size > 1:
            Fr_b = R.time_derivative(t, a_b, win_time) / v_ref
    return {"t": t, "T": t / tau0, "h": h, "h_n": h / lam0, "hdot": hdot, "hdot_n": hdot / U0,
            "alpha": alpha, "Fr_b": Fr_b, "a_b": a_b, "a_s": a_s, "a_b_n": a_b / lam0, "a_s_n": a_s / lam0,
            "tips_n_pts": tips_n, "theta": theta}


# entries of comp_series with one value per time
SERIES_KEYS = ("t", "T", "h", "h_n", "hdot", "hdot_n", "alpha", "Fr_b", "a_b", "a_s", "a_b_n", "a_s_n", "theta")


def cut_series(s, t_end):
    """A comp_series dict cut at t_end after the derivatives, which therefore use the record beyond the cut."""
    t = np.asarray(s["t"], float)
    keep = t <= float(t_end) + 1e-9
    out = dict(s)
    for k in SERIES_KEYS:
        if s.get(k) is not None:
            out[k] = np.asarray(s[k])[keep]
    return out


def spurious_velocity(d, phys, t: float = 0.0):
    """(x, |u|_rms(x)/U_0) of the snapshot at time t, with the rms over y."""
    i = snapshot_index(d, t)
    if i is None:
        raise ValueError(f"spurious_velocity: no snapshot at t = {t:g}")
    u, v = np.asarray(d["u_s"][i], float), np.asarray(d["v_s"][i], float)
    return np.asarray(d["x"], float), np.sqrt(np.mean(u * u + v * v, axis=1)) / scales(phys)[2]


# ---- hydrostatic residual and exact initial state ----
# y limits and ticks of the hydrostatic residual
RESID_LIM = (-1.0, 1.0)
RESID_TICKS = (-1.0, -0.5, 0.0, 0.5, 1.0)


def hydro_residual(x, p_bar, rho_bar, gx):
    """Residual 1 + d_x pbar/(rhobar g) of mean profiles [..., nx], which is 0 in hydrostatic balance (g = -gx)."""
    x = np.asarray(x, float)
    p, rho = np.asarray(p_bar, float), np.asarray(rho_bar, float)
    r = np.gradient(p, x, axis=-1) - rho * float(gx)
    with np.errstate(divide="ignore", invalid="ignore"):
        return r / (rho * abs(float(gx)))


# y label of the twin axis (resid_twin)
RESID_TWIN_LABEL = r"Residual $r$, iLES [-]"
_NICE = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)


def resid_twin_lim(arrays):
    """((-L, L), ticks) for resid_twin. L is the largest |value| in arrays, rounded up to a nice number (_NICE)."""
    v = np.concatenate([np.ravel(np.asarray(a, float)) for a in arrays]) if len(arrays) else np.zeros(0)
    v = np.abs(v[np.isfinite(v)])
    m = float(v.max()) if v.size and v.max() > 0 else 1.0
    k = math.floor(math.log10(m))
    L = next(n * 10.0 ** k for n in _NICE if n * 10.0 ** k >= m * (1.0 - 1e-9))
    loc = mpl.ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 4, 5, 10], symmetric=True)
    ticks = [float(t) for t in loc.tick_values(-L, L) if -L - 1e-12 * L <= t <= L + 1e-12 * L]
    return (-L, L), ticks


def twins_of(ax):
    """Twin axes that resid_twin added to ax."""
    return [t for t in getattr(ax, "_rt_twins", ()) if t.figure is not None]


def resid_twin(ax, lim, ticks):
    """Right twin axis of ax for the iLES residual with the given limits and ticks, under the curves of ax."""
    tw = ax.twinx()
    tw.set_zorder(ax.get_zorder() - 0.5)
    ax.patch.set_visible(False)  # the patch would hide the twin under ax
    tw.grid(False)
    tw.set_ylim(*lim)
    tw.yaxis.set_major_locator(mpl.ticker.FixedLocator(list(ticks)))
    tw.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    fmt = mpl.ticker.ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((-2, 3))  # small values get a common factor above the axis
    tw.yaxis.set_major_formatter(fmt)
    tw.yaxis.get_offset_text().set_fontsize(FS["tick"])
    tw.tick_params(axis="y", which="both", left=False, right=True, labelleft=False, labelright=True,
                   labelsize=FS["tick"])
    ax.tick_params(axis="y", which="both", right=False)
    tw.set_ylabel(RESID_TWIN_LABEL, fontsize=FS["label"])
    tw._rt_twin_of = ax
    ax._rt_twins = twins_of(ax) + [tw]
    return tw


def exact_fields(phys, n_pts: int = 280):
    """Exact initial fields {x [nx], y [ny], rho, u, v, p, Y [nx, ny]} on the iLES grid of n_pts."""
    import torch
    x, y = R.grid(phys, n_pts)
    X, Yg = np.meshgrid(x, y, indexing="ij")
    q = phys.initial_state(torch.tensor(X), torch.tensor(Yg))
    rho, u, v, p, Y = (a.numpy() for a in q)
    return {"x": x, "y": y, "rho": rho, "u": u, "v": v, "p": p, "Y": Y}


def exact_record(phys, n_pts: int = 560):
    """(x, y, profiles, eta_c, rho) of the exact initial state on the iLES grid of n_pts (rtdiag.snapshot_record)."""
    f = exact_fields(phys, n_pts)
    _, prof, eta = R.snapshot_record(*(f[k] for k in ("x", "y", "rho", "u", "v", "p", "Y")), phys)
    return f["x"], f["y"], prof, eta, f["rho"]


# ---- linear growth ----
def gamma_m(phys, m):
    """Linear growth rate of mode m (also fractional) of the diffuse interface, from the Rayleigh equation."""
    from ..evaluate import growth_rate
    return growth_rate(phys, m)


def sigma_m(phys, m):
    """Linear growth rate (A_t g k_m)^(1/2) of mode m of a sharp interface, with k_m = 2 pi m / L_y."""
    return math.sqrt(phys.At * abs(phys.gx) * 2.0 * math.pi * float(m) / phys.Ly)


def initial_modes(phys):
    """[(n_m, |a_m|)] of the initial modes with a nonzero amplitude."""
    return [(int(m[0]), abs(float(m[1]))) for m in phys.modes if abs(float(m[1])) > 0]


def dominant_mode(phys):
    """(n_m, |a_m|) of the initial mode with the largest amplitude."""
    return max(initial_modes(phys), key=lambda v: v[1])


def linear_end(phys, m, a0):
    """End of the linear range of mode m, the time at which k_m a0 cosh(gamma_m t) = 1 (0 if k_m a0 >= 1)."""
    ka = 2.0 * math.pi * float(m) / phys.Ly * float(a0)
    return 0.0 if ka >= 1.0 else math.acosh(1.0 / ka) / gamma_m(phys, m)


def fit_growth_rate(t, a, a0, t_fit: float = 7.5):
    """Least-squares gamma of arccosh(a/a0) = gamma t over 0 < t <= t_fit, None without growth or data at t_fit."""
    t, a = np.asarray(t, float), np.asarray(a, float)
    r = a / float(a0)
    ok = np.isfinite(r) & (t > 0) & (t <= t_fit + 1e-9)
    if not ok.any() or t[np.isfinite(r)].max() < t_fit - 1e-9:
        return None
    if float(np.interp(t_fit, t[np.isfinite(r)], r[np.isfinite(r)])) <= 1.0:
        return None
    y = np.arccosh(np.maximum(r[ok], 1.0))
    return float(np.sum(t[ok] * y) / np.sum(t[ok] ** 2))


# ---- self-similar growth ----
# reference growth parameter hdot^2/(4 A_t g h) of self-similar 2-D mixing, within the range of the literature
ALPHA_REF = 0.05
# band about ALPHA_REF, shaded behind the data
ALPHA_BAND = (0.04, 0.06)
BAND_COLOR = "#e5f5e0"


def _num(v):
    return f"{float(v):.3g}"


def quad_text(kind):
    """Label of the self-similar reference, with the word 'quadratic' for the width curve (kind 'h')."""
    v = rf"{_num(ALPHA_REF)} \pm {_num(0.5 * (ALPHA_BAND[1] - ALPHA_BAND[0]))}"
    core = rf"$\bar{{\alpha}} = {v}$"
    return ("quadratic, " + core) if kind == "h" else core


# ---- turbulent transition ----
# smoothing window of d(Theta-bar)/dt [solver units]
TRANSITION_WIN = 5.0
# label of the transition line, with \dfrac since \frac would shrink the letters
TRANSITION_TEXT = r"$\left.\dfrac{\mathrm{d}\bar{\Theta}}{\mathrm{d}t}\right|_\mathrm{max}$"
# a layer whose d(Theta-bar)/dt stays below this has no transition [solver units]
TRANSITION_MIN_RATE = 1e-6
# the transition is the first local maximum of d(Theta-bar)/dt that reaches this fraction of the largest value, which
# belongs to a later burst on some grids
TRANSITION_FRAC = 0.75


@dataclass(frozen=True)
class Transition:
    """Turbulent transition of a case at time t with the width h [solver units], on the iLES grid N (N_pts or None).
    phys is the Physics of the case, and top the time of the largest d(Theta-bar)/dt."""
    t: float
    h: float
    N: int | None
    phys: object
    top: float

    @property
    def T(self):
        """t/tau_0, the position on a time axis."""
        return self.t / time_scale(self.phys)


def _grid_of_name(name):
    """N_pts at the end of an iLES folder name (RT_2D_mm_N560 -> 560), None without one."""
    m = re.search(r"N(\d+)$", str(name or ""))
    return int(m.group(1)) if m else None


def _iles_grid(c):
    """N_pts of an iLES case from the folder name, None without one."""
    p = getattr(c, "path", None)
    return _grid_of_name(Path(p).name) if p is not None else None


def transition_time(c, comp="Y"):
    """Turbulent transition of a case, or the earliest one over a list of cases, None without one.
    It is the first strong maximum of d(Theta-bar)/dt (TRANSITION_FRAC), with comp as in comp_series. The last half of
    the smoothing window is left out, since the derivative is one-sided there."""
    if not isinstance(c, Case):
        found = [transition_time(one, comp) for one in c]
        return min((tr for tr in found if tr is not None), key=lambda tr: (tr.t, -(tr.N or 0)), default=None)
    t = np.asarray(c.d.get("t", []), float)
    if t.size < 3:
        return None
    s = comp_series(c.d, c.phys, comp=comp)
    t, th, h = s["t"], np.asarray(s["theta"], float), np.asarray(s["h"], float)
    rate = R.time_derivative(t, th, TRANSITION_WIN)
    ok = np.isfinite(rate) & np.isfinite(h) & (t <= t[-1] - 0.5 * TRANSITION_WIN + 1e-9)
    if not ok.any():
        return None
    idx = np.flatnonzero(ok)
    r = rate[idx]
    top = float(np.max(r))
    if not top > TRANSITION_MIN_RATE:  # Theta-bar never rises
        return None
    i_top = int(idx[np.argmax(r)])
    i = i_top
    for k in range(len(r)):
        left = r[k - 1] if k > 0 else -np.inf
        right = r[k + 1] if k + 1 < len(r) else -np.inf
        if r[k] >= TRANSITION_FRAC * top and r[k] >= left and r[k] >= right:
            i = int(idx[k])
            break
    return Transition(t=float(t[i]), h=float(h[i]), N=_iles_grid(c), phys=c.phys, top=float(t[i_top]))


def quadratic_from(t, tr, phys, alpha=ALPHA_REF):
    """Self-similar width alpha A_t g (t - t_v)^2 through the transition tr, NaN before it [solver units]."""
    t = np.asarray(t, float)
    Ag = float(phys.At) * abs(float(phys.gx))
    t_v = tr.t - math.sqrt(max(tr.h, 0.0) / (alpha * Ag))  # virtual origin
    return np.where(t >= tr.t - 1e-12, alpha * Ag * (t - t_v) ** 2, np.nan)


# ---- placement ----
# gids that are no obstacle for placement (gray shading, band of the self-similar reference)
SKIP_GIDS = ("span", "ref_band")
# gids that are not data for ref_color
REF_GIDS = ("ref", "span", "sample", "ref_band")


def _is_none(v):
    return v is None or (isinstance(v, str) and v.lower() in ("none", "", " "))


def _renderer(fig):
    return fig.canvas.get_renderer()


def _stroke(lw):
    """Largest of the line widths lw [pt], 0 for None."""
    a = np.atleast_1d(np.asarray(lw if lw is not None else 0.0, float))
    return float(np.nanmax(a)) if a.size else 0.0


def overlaps(ax, bb, skip=(), ignore=SKIP_GIDS):
    """True if the display bbox bb touches a visible artist of ax or of the twin axes, with strokes and markers at
    full size. Artists in skip or with a gid in ignore do not count."""
    return any(_overlaps_one(a, bb, skip, ignore) for a in [ax] + twins_of(ax))


def _overlaps_one(ax, bb, skip=(), ignore=SKIP_GIDS):
    from matplotlib.collections import PathCollection
    fig = ax.figure
    r = _renderer(fig)
    k = fig.dpi / 72.0
    for ln in ax.get_lines():
        if ln in skip or not ln.get_visible() or ln.get_gid() in ignore:
            continue
        path = ln.get_transform().transform_path(ln.get_path())
        if not _is_none(ln.get_linestyle()):
            hw = 0.5 * _stroke(ln.get_linewidth()) * k
            if path.intersects_bbox(bb.padded(hw) if hw > 0 else bb, filled=False):
                return True
        if not _is_none(ln.get_marker()):
            v = path.vertices[np.all(np.isfinite(path.vertices), axis=1)]
            mew = _stroke(ln.get_markeredgewidth()) if not _is_none(ln.get_markeredgecolor()) else 0.0
            pad = 0.5 * (ln.get_markersize() + mew) * k
            if v.size and bb.padded(pad).count_contains(v) > 0:
                return True
    for coll in ax.collections:
        if coll in skip or not coll.get_visible() or coll.get_gid() in ignore:
            continue
        hw = 0.5 * _stroke(coll.get_linewidth()) * k if len(coll.get_edgecolor()) else 0.0
        offs = coll.get_offsets()
        if isinstance(coll, PathCollection) and len(offs):
            pts = coll.get_offset_transform().transform(offs)
            pts = pts[np.all(np.isfinite(pts), axis=1)]
            sz = coll.get_sizes()
            pad = (0.5 * math.sqrt(float(np.max(sz))) * k if len(sz) else 0.0) + hw
            if pts.size and bb.padded(pad).count_contains(pts) > 0:
                return True
            continue
        tr = coll.get_transform()
        filled = len(coll.get_facecolor()) > 0
        for path in coll.get_paths():
            if tr.transform_path(path).intersects_bbox(bb.padded(hw) if hw > 0 else bb, filled=filled):
                return True
    for p in ax.patches:
        if p in skip or not p.get_visible() or p.get_gid() in ignore:
            continue
        ec = p.get_edgecolor()
        hw = 0.5 * _stroke(p.get_linewidth()) * k if (ec is not None and len(ec) == 4 and ec[3] > 0) else 0.0
        if bb.overlaps(p.get_window_extent(r).padded(hw) if hw > 0 else p.get_window_extent(r)):
            return True
    others = list(ax.texts) + list(ax.artists) + ([ax.get_legend()] if ax.get_legend() else [])
    for other in others:
        if other in skip or not other.get_visible() or other.get_gid() in ignore:
            continue
        if isinstance(other, Text) and not other.get_text():
            continue
        ext = label_extent(other, r) if isinstance(other, Text) else other.get_window_extent(r)
        if bb.overlaps(ext):
            return True
    return False


def label_extent(t, renderer=None):
    """Display extent of a text, background patch included."""
    r = renderer if renderer is not None else _renderer(t.figure)
    bb = t.get_window_extent(r)
    patch = t.get_bbox_patch()
    if patch is not None and patch.get_visible():
        t.update_bbox_position_size(r)
        bb = Bbox.union([bb, patch.get_window_extent(r)])
    return bb


def _row_axes(ax):
    """ax and the visible axes in the same row, with a vertical overlap above a quarter of the smaller height."""
    p = ax.get_position()
    out = [ax]
    for o in ax.figure.axes:
        if o is ax or not o.get_visible():
            continue
        q = o.get_position()
        if min(p.y1, q.y1) - max(p.y0, q.y0) > 0.25 * min(p.height, q.height):
            out.append(o)
    return out


def row_end_axes(ax):
    """The axes in the row of ax that ends farthest right."""
    best, x1 = ax, ax.get_position().x1
    for o in _row_axes(ax):
        q = o.get_position().x1
        if q > x1 + 1e-9:
            best, x1 = o, q
    return best


def relayout(fig):
    """Repeat the tight layout of finish_grid, so that artists outside the axes get room, and settle the notes.
    Returns False for a figure without a stored layout, such as one of map_grid."""
    rect = getattr(fig, "_rt_rect", None)
    if rect is None:
        return False
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig.tight_layout(rect=rect, **getattr(fig, "_rt_pads", {}))
    if getattr(fig, "_rt_gaps", None) in ("each", "rows"):
        gap_layout(fig)
    settle_notes(fig)
    return True


def gap_layout(fig):
    """Re-space a grid so that each gap only holds the labels beside it, where tight_layout makes all gaps equally wide.
    gaps='each' of finish_grid keeps the columns aligned, and gaps='rows' fits the column gaps of each row separately.
    Legends between the rows are placed in their gap."""
    axes = [a for a in fig.axes if a.get_visible() and getattr(a, "_rt_twin_of", None) is None
            and a.get_subplotspec() is not None]
    if not axes:
        return
    gs = axes[0].get_subplotspec().get_gridspec()
    cells = {}
    for a in axes:
        ss = a.get_subplotspec()
        if ss.get_gridspec() is not gs or len(ss.rowspan) != 1 or len(ss.colspan) != 1:
            return
        cells[a] = (ss.rowspan.start, ss.colspan.start)
    nr, nc = gs.get_geometry()
    k = fig.dpi / 72.0
    fs = float(mpl.rcParams["font.size"])
    wp, hp = (float(fig._rt_pads[key]) * fs * k for key in ("w_pad", "h_pad"))
    W, H = fig.bbox.width, fig.bbox.height
    for _ in range(2):  # twice, since the tick labels may change with the panel size
        r = _renderer(fig)
        ext = {}
        for a in axes:
            tb = Bbox.union([a.get_tightbbox(r)] + [t.get_tightbbox(r) for t in twins_of(a)])
            bb = a.bbox
            ext[a] = (max(0.0, bb.x0 - tb.x0), max(0.0, tb.x1 - bb.x1), max(0.0, bb.y0 - tb.y0),
                      max(0.0, tb.y1 - bb.y1))
        col = lambda j: [a for a in axes if cells[a][1] == j]        # noqa: E731
        row = lambda i: [a for a in axes if cells[a][0] == i]        # noqa: E731
        if not col(0) or not col(nc - 1) or not row(0) or not row(nr - 1):
            return
        x0, x1 = min(a.bbox.x0 for a in col(0)), max(a.bbox.x1 for a in col(nc - 1))
        y0, y1 = min(a.bbox.y0 for a in row(nr - 1)), max(a.bbox.y1 for a in row(0))
        def col_gaps(members):
            return [max([ext[a][1] for a in members if cells[a][1] == j] + [0.0])
                    + max([ext[a][0] for a in members if cells[a][1] == j + 1] + [0.0]) + wp for j in range(nc - 1)]

        per_row = getattr(fig, "_rt_gaps", None) == "rows"
        cg = {i: col_gaps(row(i) if per_row else axes) for i in range(nr)}
        rg = [max([ext[a][2] for a in row(i)] + [0.0]) + max([ext[a][3] for a in row(i + 1)] + [0.0]) + hp
              for i in range(nr - 1)]
        row_legends = getattr(fig, "_rt_row_legends", {})
        for i, leg in row_legends.items():
            rg[i - 1] += 2.0 * LEGEND_GAP_PT * k - hp + leg.get_window_extent(r).height
        wr = list(gs.get_width_ratios() or [1.0] * nc)
        hr = list(gs.get_height_ratios() or [1.0] * nr)
        aws, ah = {i: (x1 - x0) - sum(cg[i]) for i in range(nr)}, (y1 - y0) - sum(rg)
        if min(aws.values()) <= 0 or ah <= 0:
            return
        ws = {i: [aws[i] * w / sum(wr) for w in wr] for i in range(nr)}
        hs = [ah * h / sum(hr) for h in hr]
        xs = {i: [x0 + sum(ws[i][:j]) + sum(cg[i][:j]) for j in range(nc)] for i in range(nr)}
        tops = [y1 - sum(hs[:i]) - sum(rg[:i]) for i in range(nr)]
        for a in axes:
            i, j = cells[a]
            new = [xs[i][j] / W, (tops[i] - hs[i]) / H, ws[i][j] / W, hs[i] / H]
            if np.abs(np.asarray(a.get_position().bounds) - np.asarray(new)).max() > 1e-6:
                a.set_position(new)  # the twin axes follow
                a.set_in_layout(True)  # set_position takes the axes out of the layout
        for i, leg in row_legends.items():
            y = tops[i] + max([ext[a][3] for a in row(i)] + [0.0]) + LEGEND_GAP_PT * k
            leg.set_bbox_to_anchor((0.5, y / H), transform=fig.transFigure)


def settle_notes(fig):
    """Place the labels of label_level and vline_label that stand outside the axes again on the current layout."""
    if getattr(fig, "_rt_settling", False):  # placing a label may call relayout
        return
    fig._rt_settling = True
    for ax in fig.axes:
        for t in list(ax.texts):
            if getattr(t, "_rt_place", None) is not None and not t._rt_inside:
                t._rt_place()
    fig._rt_settling = False


def _has_span(ax):
    return any(p.get_gid() == "span" and p.get_visible() for p in ax.patches)


def crosses_spines(ax, bb):
    """True if the display bbox bb reaches beyond a spine of ax by more than 0.5 pt."""
    t = 0.5 * ax.figure.dpi / 72.0
    a = ax.bbox
    return bb.x0 < a.x0 - t or bb.x1 > a.x1 + t or bb.y0 < a.y0 - t or bb.y1 > a.y1 + t


def place(ax, make: Callable, prefer, fallback="margin", spans="avoid_first"):
    """Add an artist with make(loc, host=None, **kw) at the first free location of prefer and return (artist, loc).
    spans 'avoid_first' keeps it off the gray shading if possible, and 'avoid' always. The fallback is 'margin' (a
    reserved strip or right of the row) or None (no artist)."""
    fig = ax.figure
    off_span = tuple(g for g in SKIP_GIDS if g != "span")  # with these, the shading is an obstacle
    passes = [off_span] if spans == "avoid" else ([off_span] if _has_span(ax) else []) + [SKIP_GIDS]
    for ignore in passes:
        for loc in prefer:
            art = make(loc)
            fig.canvas.draw()
            bb = art.get_window_extent(_renderer(fig))
            # a wide artist may reach across a spine, where overlaps() sees no obstacle
            if not crosses_spines(ax, bb) and not overlaps(ax, bb.padded(2.0 * fig.dpi / 72.0), skip=(art,),
                                                           ignore=ignore):
                return art, loc
            art.remove()
    if fallback is None:
        return None, None
    anchor = getattr(fig, "_rt_box_anchor", None)
    if anchor is not None:  # strip reserved in the figure, such as box_width of map_grid
        art = make("upper left", host=fig, bbox_to_anchor=anchor, bbox_transform=fig.transFigure)
    else:
        host = row_end_axes(ax)
        fig.canvas.draw()
        r = _renderer(fig)
        x_right = max([host.bbox.x1] + [o.get_tightbbox(r).x1 for o in _row_axes(host)])
        art = make("upper left", host=host, bbox_to_anchor=(1.0, 1.0), bbox_transform=host.transAxes
                   + ScaledTranslation((x_right - host.bbox.x1) / fig.dpi, 0.0, fig.dpi_scale_trans))
    art.set_clip_on(False)  # a clipped artist would get no room in the tight layout
    relayout(fig)
    return art, "margin"


def param_box(ax, params=(), notes=(), prefer=("upper left", "lower left", "center left", "upper right", "lower right"),
              fallback="margin", spans="avoid_first"):
    """White text box at the first free location, with the lines of notes (words) above those of params ('symbol =
    value'). prefer, fallback, and spans are those of place. Returns (box, loc)."""
    rows = [(s, FS["note"]) for s in notes] + [(s, FS["box"]) for s in params]
    fig = ax.figure
    r = _renderer(fig)
    widths = []
    for s, size in rows:
        t = Text(0, 0, s, fontsize=size)
        t.set_figure(fig)
        widths.append(t.get_window_extent(r).width * 72.0 / fig.dpi)
    pitch = 1.25 * FS["box"]
    asc, desc = 0.8 * FS["box"], 0.35 * FS["box"]
    H = asc + (len(rows) - 1) * pitch + desc
    W = max(widths) if widths else 1.0

    def make(loc, host=None, **kw):
        da = DrawingArea(W, H, 0, 0, clip=False)
        for i, (s, size) in enumerate(rows):
            da.add_artist(Text(0, H - asc - i * pitch, s, fontsize=size, va="baseline", ha="left"))
        ab = AnchoredOffsetbox(loc=loc, child=da, pad=0.25, borderpad=0.5, frameon=True, **kw)
        ab.patch.set(facecolor="white", edgecolor="none")
        (ax if host is None else host).add_artist(ab)
        return ab

    return place(ax, make, prefer, fallback, spans=spans)


def legend(ax, handles, prefer=("upper left", "lower right", "upper right", "lower left", "center right",
                                "center left"), fallback="margin", spans="avoid_first", **kw):
    """Legend of ax at the first free location, with prefer, fallback, and spans of place. Returns (legend, loc)."""
    def make(loc, host=None, **kw2):
        if host is None or host is ax:
            return ax.legend(handles=handles, loc=loc, **kw, **kw2)
        leg = Legend(host, handles, [h.get_label() for h in handles], loc=loc, **kw, **kw2)
        host.add_artist(leg)
        return leg
    return place(ax, make, prefer, fallback, spans=spans)


def box_lines(phys, keys=("nm", "a", "At", "Re"), notes=("miscible",)):
    """Lines (params, notes) of param_box for a Physics, with keys among 'nm', 'a', 'At', 'g', 'Delta', and 'Re'.
    notes holds 'miscible' or any other text."""
    ms = [(int(m[0]), abs(float(m[1]))) for m in phys.modes if abs(float(m[1])) > 0]
    lines = {
        "nm": rf"$n_m = {', '.join(str(n) for n, _ in ms)}$",
        "a": (rf"$a_0 = {ms[0][1]:g}$" if len(ms) == 1 else rf"$a_m = {', '.join(f'{a:g}' for _, a in ms)}$"),
        "At": rf"$\mathrm{{A_t}} = {phys.At:g}$",
        "g": rf"$g = {abs(phys.gx):g}$",
        "Delta": rf"$\Delta = {phys.delta:.3f}$",
        "Re": (r"$\mathrm{Re} = \infty$" if not phys.viscous else rf"$\mathrm{{Re}} = {phys.Re:g}$"),
    }
    nt = {"miscible": "2-D, miscible"}
    return [lines[k] for k in keys], [nt.get(n, n) for n in notes]


def box_somewhere(axs, params, notes):
    """Parameter box in the first panel of axs with a free location, else in the right margin of the first row. Call it
    after the layout and the data."""
    for ax in axs:
        if param_box(ax, params=params, notes=notes, fallback=None)[0] is not None:
            return
    param_box(axs[0], params=params, notes=notes, prefer=(), fallback="margin")


# ---- notes inside the axes ----
# gap between a note and any obstacle [pt]
NOTE_GAP_PT = 1.0
# smallest gap between a note and a spine [pt]
MIN_SPINE_GAP_PT = 2.0
# ticks this close to a note along the spine count as beside it [pt]
TICK_MARGIN_PT = 1.5


def _tick_zones(ax):
    """Inward ticks of ax, {side of the axes: positions along the spine} [px]."""
    out = {}
    for axis, sides, tr, col, (lo, hi) in (
            (ax.xaxis, ("bottom", "top"), ax.get_xaxis_transform(), 0, (ax.bbox.x0, ax.bbox.x1)),
            (ax.yaxis, ("left", "right"), ax.get_yaxis_transform(), 1, (ax.bbox.y0, ax.bbox.y1))):
        for ticks, locs in ((axis.get_major_ticks(), axis.get_majorticklocs()),
                            (axis.get_minor_ticks(), axis.get_minorticklocs())):
            locs = np.asarray(locs, float)
            if not locs.size or not len(ticks):
                continue
            tk = ticks[0]
            pts = np.c_[locs, np.zeros_like(locs)] if col == 0 else np.c_[np.zeros_like(locs), locs]
            with np.errstate(all="ignore"):
                pos = tr.transform(pts)[:, col]
            pos = pos[np.isfinite(pos) & (pos >= lo - 0.5) & (pos <= hi + 0.5)]
            for side, line in zip(sides, (tk.tick1line, tk.tick2line)):
                if line.get_visible() and tk.tick1line.get_markersize() > 0 and pos.size:
                    out[side] = np.concatenate([out.get(side, np.array([])), pos])
    return out


def _inside_clear(ax, bb, clear_px, zones):
    """True if the display bbox bb lies inside the axes, MIN_SPINE_GAP_PT from every spine and clear_px from a spine
    with ticks beside bb. zones is the result of _tick_zones."""
    a, e = ax.bbox, 0.25
    k = ax.figure.dpi / 72.0
    g = MIN_SPINE_GAP_PT * k
    if bb.x0 < a.x0 + g - e or bb.x1 > a.x1 - g + e or bb.y0 < a.y0 + g - e or bb.y1 > a.y1 - g + e:
        return False
    m = TICK_MARGIN_PT * k
    for side, pos in zones.items():
        if side == "top":
            near, lo, hi = bb.y1 > a.y1 - clear_px + e, bb.x0, bb.x1
        elif side == "bottom":
            near, lo, hi = bb.y0 < a.y0 + clear_px - e, bb.x0, bb.x1
        elif side == "left":
            near, lo, hi = bb.x0 < a.x0 + clear_px - e, bb.y0, bb.y1
        else:
            near, lo, hi = bb.x1 > a.x1 - clear_px + e, bb.y0, bb.y1
        if near and np.any((pos >= lo - m) & (pos <= hi + m)):
            return False
    return True


def _above_axes(ax, t, x_data, gap_pt):
    """Put the note t above the axes beside the line at x_data, clear of other texts and panels. Returns t."""
    fig = ax.figure
    r = _renderer(fig)
    k = fig.dpi / 72.0
    t.set_bbox(None)
    t.set_annotation_clip(False)
    _set_spot(t, (0.0, 1.0), "axes fraction", (0.0, 1.5), "left", "bottom")
    ext = t.get_window_extent(r)
    w, h = ext.width, ext.height
    xd = float(ax.transData.transform((x_data, 0.0))[0])
    pref = xd + gap_pt * k
    letter = Text(0, 0, "(m)", fontsize=FS["panel"])
    letter.set_figure(fig)
    zone = letter.get_window_extent(r).width + 3.0 * k
    lo, hi = ax.bbox.x0 + zone, ax.bbox.x1 - w
    allowed = (xd - gap_pt * k - w, xd + gap_pt * k)  # from left of the line to right of it
    if max(lo, allowed[0]) <= min(hi, allowed[1]):
        lo, hi = max(lo, allowed[0]), min(hi, allowed[1])
    rows = 3
    band = Bbox.from_extents(ax.bbox.x0 - w, ax.bbox.y1 + 0.5, ax.bbox.x1 + w, ax.bbox.y1 + rows * (h + 1.5 * k) + 3 * k)
    obs = []
    for a in fig.axes:  # texts that reach into the band, such as titles and other notes
        if not a.get_visible():
            continue
        for o in a.texts:
            if o is t or not o.get_visible() or not o.get_text():
                continue
            bb = label_extent(o, r)
            if bb.overlaps(band) and (a is not ax or bb.y1 > ax.bbox.y1 + 0.5):
                obs.append(bb)
        if a is not ax:  # other panels with their tick and axis labels
            bb = a.get_tightbbox(r, bbox_extra_artists=[])
            if bb is not None and bb.overlaps(band):
                obs.append(bb)
    movable = []  # figure legends and texts (a new layout moves the panels below them)
    for o in list(fig.texts) + list(fig.legends):
        if o.get_visible() and (not isinstance(o, Text) or o.get_text()):
            bb = o.get_window_extent(r)
            if bb.overlaps(band):
                movable.append(bb)
    best, needs_room = None, False
    for fixed in (obs + movable, obs):  # clear of everything, else of texts and panels only
        for row in range(rows):
            y0 = ax.bbox.y1 + 1.5 * k + row * (h + 1.5 * k)
            cands = [pref] + [o.x1 + 3.0 * k for o in fixed] + [o.x0 - 3.0 * k - w for o in fixed]
            cands = sorted({min(max(c, lo), max(lo, hi)) for c in cands}, key=lambda c: abs(c - pref))
            for x in cands:
                bb = Bbox.from_extents(x, y0, x + w, y0 + h)
                if not any(bb.overlaps(o) for o in fixed) and (fixed is obs or bb.y1 <= fig.bbox.y1):
                    best = (x, row)
                    needs_room = fixed is obs and (any(bb.overlaps(o) for o in movable) or bb.y1 > fig.bbox.y1)
                    break
            if best is not None:
                break
        if best is not None:
            break
    # without a free spot, the preferred one
    x, row = best if best is not None else (min(max(pref, lo), max(lo, hi)), 0)
    dy = 1.5 + row * (h / k + 1.5)
    if x <= ax.bbox.x0 + zone + 11.0 * k:  # near the panel letter, anchored to the left edge (11 pt of slack)
        _set_spot(t, (0.0, 1.0), "axes fraction", ((x - ax.bbox.x0) / k, dy), "left", "bottom")
    elif x + w >= ax.bbox.x1 - 0.5:  # at the right end, anchored to the right edge
        _set_spot(t, (1.0, 1.0), "axes fraction", ((x + w - ax.bbox.x1) / k, dy), "right", "bottom")
    else:  # elsewhere, anchored to the line
        _set_spot(t, (x_data, 1.0), ("data", "axes fraction"), ((x + 0.5 * w - xd) / k, dy), "center", "bottom")
    if needs_room:  # the new layout makes room below the figure legend
        relayout(fig)
    return t


def span_under(ax, bb):
    """True if the display bbox bb touches the gray shading of mark_spans."""
    r = _renderer(ax.figure)
    return any(p.get_gid() == "span" and p.get_visible() and bb.overlaps(p.get_window_extent(r)) for p in ax.patches)


def _backing_color(ax, bb, mode):
    """Patch color of a note at bb, which is SPAN_COLOR on the shading, else white (mode 'white') or None."""
    if span_under(ax, bb):
        return SPAN_COLOR
    return "white" if mode == "white" else None


def _set_spot(t, xy, coords, off, ha, va):
    t.xy = xy
    t.xycoords = coords
    t.xyann = (float(off[0]), float(off[1]))
    t.set_ha(ha)
    t.set_va(va)


def _shift_for_patch(off, ha, va, pad_pt):
    """The offset off [pt] moved away from the anchor by the padding pad_pt of the patch."""
    dx, dy = off
    dx += pad_pt if ha == "left" else (-pad_pt if ha == "right" else 0.0)
    dy += pad_pt if va == "bottom" else (-pad_pt if va == "top" else 0.0)
    return dx, dy


def _try_spots(ax, t, spots, backing="auto", skip=(), accept=None):
    """Move the note t to the first free spot of spots = [(xy, xycoords, (dx, dy) [pt], ha, va)].
    A free spot lies inside the axes, clear of the ticks, touches nothing but the artists in skip, and passes
    accept(extent). backing='white' puts a white patch behind the note. Returns False if no spot is free."""
    fig = ax.figure
    fig.canvas.draw()  # once, since only the note moves
    r = _renderer(fig)
    k = fig.dpi / 72.0
    clear = TEXT_CLEAR_PT * k
    zones = _tick_zones(ax)
    pad_note = NOTE_PAD * float(t.get_fontsize())
    for xy, coords, off, ha, va in spots:
        t.set_bbox(None)
        _set_spot(t, xy, coords, off, ha, va)
        col = _backing_color(ax, t.get_window_extent(r), backing)
        if col is not None:
            _set_spot(t, xy, coords, _shift_for_patch(off, ha, va, pad_note), ha, va)
            t.set_bbox(dict(boxstyle=f"square,pad={NOTE_PAD}", facecolor=col, edgecolor="none"))
            col2 = _backing_color(ax, t.get_window_extent(r), backing)  # the shift may change what lies under it
            if col2 != col:
                t.set_bbox(dict(boxstyle=f"square,pad={NOTE_PAD}", facecolor=col2 or "white", edgecolor="none"))
        bb = label_extent(t, r)
        if (_inside_clear(ax, bb, clear, zones) and (accept is None or accept(bb))
                and not overlaps(ax, bb.padded(NOTE_GAP_PT * k), skip=(t,) + tuple(skip))):
            return True
    t.set_bbox(None)
    return False


def _level_lines(ax, y):
    """Horizontal reference lines (gid 'ref') of ax at the data height y."""
    out = []
    for ln in ax.get_lines():
        if ln.get_gid() != "ref" or not ln.get_visible():
            continue
        try:
            yd = np.asarray(ln.get_ydata(), float)
        except (TypeError, ValueError):
            continue
        if yd.size and np.all(np.isfinite(yd)) and np.allclose(yd, float(y), rtol=1e-9, atol=0.0):
            out.append(ln)
    return out


def _segment_fracs(ax, within):
    """Ends of the data range within = (x0, x1) as axes fractions, clipped to the visible range."""
    lo, hi = sorted(ax.get_xlim())
    a, b = sorted(float(v) for v in within)
    return (min(max(a, lo), hi) - lo) / (hi - lo), (min(max(b, lo), hi) - lo) / (hi - lo)


def label_level(ax, y, text, xs=(0.98, 0.02, 0.5), fallback="margin", within=None):
    """Label the horizontal level y with small black text just above it, at the first free x of xs [axes fraction].
    within = (x0, x1) [data units] keeps the label over that stretch. Without a free spot, the label goes right of
    the axes (fallback 'margin') or is left out (None). Returns the text or None."""
    fig = ax.figure
    fs = FS["note"]
    t = ax.annotate(text, xy=(xs[0], y), xycoords=("axes fraction", "data"), xytext=(0, 1.5),
                    textcoords="offset points", ha="left", va="bottom", color="k", fontsize=fs)
    accept = None
    if within is not None:
        def accept(bb):
            xa, xb = sorted(float(ax.transData.transform((v, 0.0))[0]) for v in within)
            return bb.x0 >= xa - 0.5 and bb.x1 <= xb + 0.5

    def spots():
        W = ax.bbox.width * 72.0 / fig.dpi
        clear = TEXT_CLEAR_PT
        seg = _segment_fracs(ax, within) if within is not None else None
        out = []
        for x in xs:
            if seg is None:
                ha = "right" if x > 0.7 else ("left" if x < 0.3 else "center")
            else:  # at an end of the stretch, the text extends into it
                ha = "right" if x >= seg[1] - 0.03 else ("left" if x <= seg[0] + 0.03 else "center")
            dx = 0.0
            if ha == "right":
                dx = min(0.0, (W - clear) - x * W)
            elif ha == "left":
                dx = max(0.0, clear - x * W)
            out.append(((x, y), ("axes fraction", "data"), (dx, 1.5), ha, "bottom"))
        return out

    def place_it():
        t._rt_inside = _try_spots(ax, t, spots(), skip=_level_lines(ax, y), accept=accept)
        if t._rt_inside:
            return t
        if fallback is None:
            t.remove()
            return None
        _set_spot(t, (1.0, y), ("axes fraction", "data"), (3, 0), "left", "center")
        t.set_annotation_clip(False)
        relayout(fig)
        return t

    out = place_it()
    t._rt_place = place_it
    return out


def ref_color(ax):
    """Color of the reference lines in ax: black, or gray (REF_ON_BLACK) if ax has black data.
    Call it after drawing the data. Artists with a gid of REF_GIDS are not data."""
    def black(c):
        try:
            return mpl.colors.to_hex(c) == "#000000"
        except (ValueError, TypeError):
            return False

    for ln in ax.get_lines():
        if ln.get_gid() in REF_GIDS or not ln.get_visible():
            continue
        if not _is_none(ln.get_linestyle()) and black(ln.get_color()):
            return REF_ON_BLACK
        if not _is_none(ln.get_marker()) and (black(ln.get_markeredgecolor()) or black(ln.get_markerfacecolor())):
            return REF_ON_BLACK
    for coll in ax.collections:
        if coll.get_gid() in REF_GIDS or not coll.get_visible():
            continue
        for arr in (coll.get_facecolor(), coll.get_edgecolor()):
            if len(arr) and any(black(c[:3]) and c[3] > 0 for c in np.atleast_2d(arr)):
                return REF_ON_BLACK
    for p in ax.patches:
        if p.get_gid() in REF_GIDS or not p.get_visible():
            continue
        if p.get_fill() and black(p.get_facecolor()[:3]):
            return REF_ON_BLACK
    return "k"


def _line_hits(ln, bb, extra_px=0.0):
    """True if the line ln, widened by extra_px on each side, touches the display bbox bb."""
    path = ln.get_transform().transform_path(ln.get_path())
    hw = 0.5 * _stroke(ln.get_linewidth()) * ln.figure.dpi / 72.0 + extra_px
    return path.intersects_bbox(bb.padded(hw) if hw > 0 else bb, filled=False)


# ---- drawing the self-similar growth and the transition ----
def quad_sample(color="k"):
    """Legend handle of the self-similar reference curve."""
    return sample(quad_text("h"), color=color, ls=LS["quad"], lw=LW["ref"])


def draw_quadratic_from(ax, tr, phys):
    """Draw the self-similar width alpha A_t g (t - t_v)^2 from the transition tr on, as h/lambda_0 against t/tau_0.
    The curve of ALPHA_REF and the band of ALPHA_BAND pass through the iLES width at the transition. Set the limits
    first. Returns the lines, an empty list if tr is None or beyond the axis."""
    if tr is None:
        return []
    ts, hs = time_scale(phys), width_scale(phys)
    te = max(ax.get_xlim()) * ts
    if not te > tr.t:
        return []
    t = np.linspace(tr.t, te, 241)
    col = ref_color(ax)
    lo, hi = (quadratic_from(t, tr, phys, alpha) / hs for alpha in ALPHA_BAND)
    ax.fill_between(t / ts, lo, hi, color=BAND_COLOR, lw=0, zorder=0.4, gid="ref_band")
    lines = ax.plot(t / ts, quadratic_from(t, tr, phys) / hs, color=col, ls=LS["quad"], lw=LW["ref"], gid="ref",
                    zorder=2.6, scalex=False, scaley=False)
    return lines


def alpha_level_from(ax, tr):
    """Draw the level ALPHA_REF and the band ALPHA_BAND of the growth parameter against t/tau_0 from the transition tr
    on. Set the limits first. Returns the lines, an empty list if tr is None or beyond the axis."""
    if tr is None:
        return []
    col = ref_color(ax)
    x0, x1 = float(tr.T), max(ax.get_xlim())
    if not x1 > x0:
        return []
    ax.fill_between([x0, x1], [min(ALPHA_BAND)] * 2, [max(ALPHA_BAND)] * 2, color=BAND_COLOR, lw=0, zorder=0.4,
                    gid="ref_band")
    lines = ax.plot([x0, x1], [ALPHA_REF] * 2, color=col, ls=LS["quad"], lw=LW["ref"], gid="ref", zorder=2.6,
                    scalex=False, scaley=False)
    return lines


def mark_transition(ax, tr):
    """Draw a vertical line at the turbulent transition tr on a t/tau_0 axis. Set the limits first. Returns the line,
    or None if tr is None or beyond the axis."""
    if tr is None:
        return None
    lo, hi = sorted(ax.get_xlim())
    if not lo < tr.T < hi:
        return None
    line = ax.axvline(tr.T, color=ref_color(ax), ls=LS["transition"], lw=LW["ref"], gid="ref", zorder=1.5)
    return line


# ---- axis limits and log ticks ----
def log_limits(arrays, floor=None, min_decades: float = 1.0, pad_dec=None, quarter: bool = True):
    """Limits (lo, hi) of a log axis around the values of arrays above LOG_CUT, at least min_decades wide, or None.
    Values up to `floor` count as the floor. pad_dec [decades] is the margin. quarter rounds out to quarter decades."""
    vals = []
    for a in arrays:
        v = np.ravel(np.asarray(a, float))
        v = v[np.isfinite(v)]
        if floor is not None:
            low = v <= floor
            if low.any():
                vals.append(np.array([float(floor)]))
            v = v[~low]
        vals.append(v[v > LOG_CUT])
    v = np.concatenate(vals) if vals else np.array([])
    if v.size == 0:
        return None
    lo, hi = math.log10(float(v.min())), math.log10(float(v.max()))
    if hi - lo < min_decades:
        c = 0.5 * (lo + hi)
        lo, hi = c - 0.5 * min_decades, c + 0.5 * min_decades
    pad = max(0.1, 0.05 * (hi - lo)) if pad_dec is None else float(pad_dec)
    lo, hi = lo - pad, hi + pad
    if quarter:
        lo, hi = math.floor(lo * 4) / 4, math.ceil(hi * 4) / 4
    return 10.0 ** lo, 10.0 ** hi


def log_labels_fit(ax, axis, lim):
    """Number of decade labels that fit along an axis with the limits lim, at least 2."""
    lo, hi = sorted(lim)
    fig = ax.figure
    r = _renderer(fig)
    exps = range(math.ceil(math.log10(lo) - 1e-9), math.floor(math.log10(hi) + 1e-9) + 1)
    e = max(exps, key=lambda v: len(str(v)), default=0)
    probe = Text(0, 0, rf"$10^{{{e}}}$", fontsize=mpl.rcParams["xtick.labelsize" if axis == "x" else "ytick.labelsize"])
    probe.set_figure(fig)
    ext = probe.get_window_extent(r)
    if axis == "x":
        gap = 6.0 * fig.dpi / 72.0
        return max(2, int((0.9 * ax.bbox.width + gap) // (ext.width + gap)))
    return max(2, int(0.9 * ax.bbox.height // (1.6 * ext.height)))


def sparse_log_ticks(ax, axis="x", max_labels: int = 5):
    """Label every k-th decade of a log axis, at most max_labels and no more than fit. The others get minor ticks."""
    lo, hi = sorted(ax.get_xlim() if axis == "x" else ax.get_ylim())
    a = ax.xaxis if axis == "x" else ax.yaxis
    max_labels = max(2, min(int(max_labels), log_labels_fit(ax, axis, (lo, hi))))
    d0, d1 = math.ceil(math.log10(lo) - 1e-9), math.floor(math.log10(hi) + 1e-9)
    k = max(1, math.ceil((d1 - d0 + 1) / max_labels))
    start = d1 - k * ((d1 - d0) // k)  # the top decade keeps a label
    a.set_major_locator(mpl.ticker.FixedLocator([10.0 ** e for e in range(start, d1 + 1, k)]))
    a.set_major_formatter(mpl.ticker.LogFormatterSciNotation())
    a.set_minor_locator(mpl.ticker.FixedLocator([10.0 ** e for e in range(d0, d1 + 1) if (e - start) % k]))
    a.set_minor_formatter(mpl.ticker.NullFormatter())


def set_log_lim(ax, arrays, axis="y", max_labels: int = 5, **kw):
    """Set a log scale with the limits log_limits(arrays, **kw). A range of up to 2.2 decades gets labels at 1, 2,
    and 5, a longer one at most max_labels decade labels. Returns the limits or None."""
    lim = log_limits(arrays, **kw)
    if lim is None:
        return None
    if axis == "y":
        ax.set_yscale("log")
        ax.set_ylim(*lim)
    else:
        ax.set_xscale("log")
        ax.set_xlim(*lim)
    if math.log10(lim[1] / lim[0]) <= 2.2:
        P._log_ticks(ax, axis)
    else:
        n_lab = math.floor(math.log10(lim[1]) + 1e-9) - math.ceil(math.log10(lim[0]) - 1e-9) + 1
        if n_lab > min(int(max_labels), log_labels_fit(ax, axis, lim)):
            sparse_log_ticks(ax, axis, max_labels)
    return lim


def auto_lim(ax, lo=None, pad: float = 0.05, skip_gids=("ref", "span", "sample")):
    """Fit the y limits to the lines inside the x limits, with a margin of pad times the range. lo fixes the lower end,
    and lines with a gid of skip_gids do not count. Returns (lo, hi) or None."""
    vals = []
    a, b = sorted(ax.get_xlim())
    for ln in ax.get_lines():
        if ln.get_gid() in skip_gids or not ln.get_visible():
            continue
        x, y = (np.asarray(v, float) for v in ln.get_data())
        if x.shape == y.shape:
            vals.append(y[np.isfinite(y) & np.isfinite(x) & (x >= a) & (x <= b)])
    v = np.concatenate(vals) if vals else np.array([])
    if v.size == 0:
        return None
    vlo = float(v.min()) if lo is None else float(lo)
    vhi = float(v.max())
    span = (vhi - vlo) or abs(vhi) or 1.0
    res = (vlo - (pad * span if lo is None else 0.0), vhi + pad * span)
    ax.set_ylim(*res)
    return res


# ---- faded curves, shading, and vertical lines ----
def plot_trusted(ax, c, t, y, t_scale=None, **kw):
    """Plot y(t) of case c against t/t_scale (default tau_0) up to c.t_marg, faded beyond the validated window
    (t > c.t_ok). kw go to ax.plot. Returns the lines."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    ts = t_scale if t_scale is not None else time_scale(c.phys)
    kw.setdefault("color", c.color)
    ok = t <= c.t_ok + 1e-9
    lines = ax.plot(t[ok] / ts, y[ok], **kw)
    late = np.flatnonzero(~ok & (t <= c.t_marg + 1e-9))
    if late.size:  # starts at the last validated point
        sel = slice(max(late[0] - 1, 0), late[-1] + 1)
        kf = dict(kw, alpha=FADE_ALPHA, lw=FADE_LW * kw.get("lw", mpl.rcParams["lines.linewidth"]))
        kf.setdefault("solid_capstyle", "butt")
        kf.setdefault("dash_capstyle", "butt")
        lines += ax.plot(t[sel] / ts, y[sel], **kf)
    return lines


def faded_at(c, t, **kw):
    """Line keywords kw for a curve of case c at time t, faded as in plot_trusted if t > c.t_ok."""
    if float(t) <= c.t_ok + 1e-9:
        return kw
    return dict(kw, alpha=FADE_ALPHA, lw=FADE_LW * mpl.rcParams["lines.linewidth"], solid_capstyle="butt",
                dash_capstyle="butt")


def mark_spans(ax, c, tau0, t_end):
    """Shade a t/tau_0 axis beyond the validated window of case c, from c.t_ok to t_end. Set the limits first."""
    xl = ax.get_xlim()
    lo, hi = sorted(xl)
    a = max(float(c.t_ok), lo * tau0)
    b = min(float(t_end), hi * tau0)
    if b > a + 1e-9:
        ax.axvspan(a / tau0, b / tau0, facecolor=SPAN_COLOR, edgecolor="none", lw=0, zorder=0.2, gid="span")
    ax.set_xlim(xl)  # the shading must not move the limits


def mark_windows(ax, edges, tau0, t_end):
    """Draw the window edges 0 < t < t_end of a time-marching chain on a t/tau_0 axis."""
    col = ref_color(ax)
    for e in edges:
        if 0 < e < t_end - 1e-9:
            ax.axvline(e / tau0, color=col, ls=LS["window"], lw=LW["thin"], gid="ref", zorder=1.5)


_VSPOTS = {"tr": (1.0, "left", "top"), "tl": (1.0, "right", "top"), "br": (0.0, "left", "bottom"),
           "bl": (0.0, "right", "bottom")}


def vline_label(ax, x, text, order=("tr", "tl", "br", "bl"), gap_pt: float = 2.0):
    """Label the vertical line at data x with small black text at the first free spot of `order`, else above the axes.
    'tr', 'tl', 'br', and 'bl' are at the top or bottom, gap_pt [pt] right or left of the line. Returns the text."""
    fs = FS["note"]
    t = ax.annotate(text, xy=(x, 1.0), xycoords=("data", "axes fraction"), xytext=(gap_pt, 0.0),
                    textcoords="offset points", ha="left", va="top", fontsize=fs, color="k")

    def spots():
        c = TEXT_CLEAR_PT
        out = []
        for key in order:
            yy, ha, va = _VSPOTS[key]
            out.append(((x, yy), ("data", "axes fraction"), (gap_pt if ha == "left" else -gap_pt,
                                                             -c if va == "top" else c), ha, va))
        return out

    def place_it():
        t._rt_inside = _try_spots(ax, t, spots())
        if t._rt_inside:
            t.set_annotation_clip(True)
            return t
        return _above_axes(ax, t, x, gap_pt)

    out = place_it()
    t._rt_place = place_it
    return out


def mark_event(ax, x, text=None, ls=None, lw=None, color=None):
    """Draw a vertical line at data x, thin and dash-dot-dot by default, with the label `text` if given."""
    ax.axvline(x, color=color or ref_color(ax), ls=ls or LS["event"], lw=lw or LW["thin"], gid="ref", zorder=1.5)
    if text:
        vline_label(ax, x, text)


# ---- markers, labels, and grids ----
def open_ms(ms=None):
    """Size [pt] of an open marker whose white core matches a filled marker of size ms (default lines.markersize)."""
    return (mpl.rcParams["lines.markersize"] if ms is None else float(ms)) + OPEN_MEW


def floor_markers(ax, x, y, marker="o", label=True, **kw):
    """Plot the points (x, y) in black, filled where x is above FLOOR, else open and at FLOOR. The first open markers in
    ax add a dotted line at FLOOR, with its value if `label`."""
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    low = np.isfinite(x) & (x <= FLOOR)
    hi = np.isfinite(x) & ~low
    if hi.any():
        ax.plot(x[hi], y[hi], ls="none", marker=marker, color="k", mec="k", mfc="k",
                ms=mpl.rcParams["lines.markersize"], **kw)
    if low.any():
        ax.plot(np.full(low.sum(), FLOOR), y[low], ls="none", marker=marker, color="k", mec="k", mfc="white",
                mew=OPEN_MEW, ms=open_ms(), zorder=4.5, **kw)
        if getattr(ax, "_rt_floor", None) is None:
            ax._rt_floor = ax.axvline(FLOOR, color=ref_color(ax), ls=LS["floor"], lw=LW["ref"], gid="ref", zorder=1.5)
            if label:
                vline_label(ax, FLOOR, FLOOR_TEXT, order=("tr", "br"))


def sample(label, color="k", ls="-", lw=None, marker=None, **kw):
    """Legend handle, a Line2D without data. An open marker (mfc='white') gets OPEN_MEW and open_ms() by default."""
    kw.setdefault("mec", color)
    if marker is not None and kw.get("mfc") == "white":
        kw.setdefault("mew", OPEN_MEW)
        kw.setdefault("ms", open_ms())
    return Line2D([], [], color=color, ls=ls, lw=LW["data"] if lw is None else lw, marker=marker, label=label,
                  gid="sample", **kw)


def panel_label(ax, s):
    """Panel letter s, such as '(a)', above the left end of the axes."""
    return ax.text(0.0, 1.02, s, transform=ax.transAxes, ha="left", va="bottom", fontsize=FS["panel"])


def panel_title(ax, text, above_letter: bool = False):
    """Title centered above the axes, one line higher with above_letter, where it clears the panel letter."""
    off = 3.0 + (1.25 * FS["panel"] if above_letter else 0.0)
    return ax.annotate(text, xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, off),
                       textcoords="offset points", ha="center", va="bottom", fontsize=FS["title"],
                       annotation_clip=False)


def time_label(ax, t, tau0):
    r"""Label '$t/\tau_0 = 1.13$' above the right end of the axes."""
    return ax.text(1.0, 1.02, t_text(t, tau0), transform=ax.transAxes, ha="right", va="bottom",
                   fontsize=FS["title"])


def frame_panel(ax):
    """Gray frame around a map panel that shows a time beyond the validated window.
    The edge of the background patch is twice as wide as the frame because the map covers the inner half."""
    ax.patch.set_edgecolor(FRAME_COLOR)
    ax.patch.set_linewidth(2.0 * LW["frame"])
    ax.patch.set_joinstyle("miter")


def column_headers(fig, axs, times, tau0, row_titles=None, flags=None):
    """Headers above the columns and rotated titles left of the rows of a map grid. Returns {'headers', 'rows'}.
    times has one time or string per column, or one list per row for a header above every panel. flags holds the (row,
    column) of the panels that get a gray frame."""
    A = np.asarray(axs, dtype=object)
    sz = FS["title"]
    out = {"headers": [], "rows": []}
    cells = ([(i, j, tt) for i, row in enumerate(times) for j, tt in enumerate(row)]
             if isinstance(times[0], (list, tuple, np.ndarray)) else [(0, j, tt) for j, tt in enumerate(times)])
    for i, j, tt in cells:
        txt = tt if isinstance(tt, str) else t_text(tt, tau0)
        out["headers"].append(A[i, j].annotate(txt, xy=(0.5, 1.0), xycoords="axes fraction",
                                               xytext=(0, 2.0 + LW["frame"]),  # clear of a gray frame
                                               textcoords="offset points", ha="center", va="bottom", fontsize=sz,
                                               annotation_clip=False))
    if row_titles:
        fig.canvas.draw()
        r = _renderer(fig)
        for i, title in enumerate(row_titles):
            ax = A[i, 0]
            tb = ax.get_tightbbox(r)
            off = (ax.bbox.x0 - tb.x0) * 72.0 / fig.dpi + 3.0
            out["rows"].append(ax.annotate(title, xy=(0.0, 0.5), xycoords="axes fraction", xytext=(-off, 0),
                                           textcoords="offset points", rotation=90, ha="right", va="center",
                                           fontsize=sz, multialignment="center", annotation_clip=False))
    for (i, j) in sorted(flags or ()):
        frame_panel(A[i, j])
    return out


def map_grid(nrows, ncols, phys, width: float = WIDTH_DOUBLE, left: float = 0.8, right: float = 0.82,
             top: float = 0.3, bottom: float = 0.45, wspace: float = 0.10, hspace: float = 0.24,
             xticks=(0, 4, 8), yticks=(0, 3, 6), box_width: float = 0.0):
    """Grid of map panels with equal aspect on [0, L_x] x [0, L_y], axis labels, and a color-bar axes at the right.
    Width, margins, and gaps are in inches, and the height of the figure follows. box_width reserves a strip at the
    right edge for a parameter box or legend. Returns (fig, axs [nrows, ncols], cax)."""
    Lx, Ly = phys.Lx, phys.Ly
    box_width = max(0.0, float(box_width))
    pw = (width - left - right - box_width - (ncols - 1) * wspace) / ncols
    if pw <= 0:
        raise ValueError(f"map_grid: no room for {ncols} panels in {width} in (left {left}, right {right}, box_width "
                         f"{box_width}, wspace {wspace})")
    ph = pw * Ly / Lx
    H = top + bottom + nrows * ph + (nrows - 1) * hspace
    fig = plt.figure(figsize=(width, H))
    axs = np.empty((nrows, ncols), dtype=object)
    pad = 3.0 + LW["frame"]
    for i in range(nrows):
        for j in range(ncols):
            x0, y0 = left + j * (pw + wspace), H - top - (i + 1) * ph - i * hspace
            ax = fig.add_axes([x0 / width, y0 / H, pw / width, ph / H])
            ax.set_xlim(0, Lx)
            ax.set_ylim(0, Ly)
            ax.set_aspect("equal")
            ax.grid(False)
            ax.set_xticks(list(xticks))
            ax.set_yticks(list(yticks))
            ax.tick_params(labelbottom=(i == nrows - 1), labelleft=(j == 0), pad=pad)
            axs[i, j] = ax
    gx1 = left + ncols * pw + (ncols - 1) * wspace
    cax = fig.add_axes([(gx1 + 0.08) / width, bottom / H, 0.09 / width, (H - top - bottom) / H])
    cax.tick_params(labelsize=FS["tick"])
    cax.set_xticks([])  # until fig.colorbar draws the bar
    fig.text(0.5 * (left + gx1) / width, 0.04 / H, LABELS["height"], ha="center", va="bottom",
             fontsize=FS["label"])
    fig.text(0.04 / width, (bottom + 0.5 * (H - top - bottom)) / H, LABELS["lateral"], rotation=90, ha="left",
             va="center", fontsize=FS["label"])
    if box_width > 0:
        fig._rt_box_anchor = ((width - box_width) / width, (H - top) / H)  # top left of the strip [figure fraction]
    return fig, axs, cax


def draw_map(ax, x, y, F, **kw):
    """Map of the field F [nx, ny] with x horizontal. kw go to ax.pcolormesh. Returns the mesh.
    The first row in y is repeated one period higher, which closes the periodic seam."""
    x, y, F = np.asarray(x, float), np.asarray(y, float), np.asarray(F, float)
    if y.size > 1:
        y = np.concatenate([y, [y[0] + (y[1] - y[0]) * y.size]])
        F = np.concatenate([F, F[:, :1]], axis=1)
    kw.setdefault("shading", "gouraud")
    kw.setdefault("rasterized", True)
    return ax.pcolormesh(x, y, F.T, **kw)


# gap between the frame of a figure legend and the top of the canvas [pt]
LEGEND_EDGE_PT = 0.5
# tight_layout pads of the panel grids [font sizes]
GRID_PADS = dict(pad=0.3, w_pad=0.6, h_pad=0.6)
# gap between a figure legend and the panels with their letters and titles [pt]
LEGEND_GAP_PT = 4.0


def finish_grid(fig, axs, handles=None, ncol=4, letters=True, legend_kw=None, row_legends=None, **pads):
    """Add panel letters and a figure legend above the panels, and fit the tight layout below it. Returns the legend.
    pads go to tight_layout (default GRID_PADS), and gaps='each' or 'rows' also applies gap_layout. With gaps,
    row_legends = {row: legend keywords} adds legends above the rows from 1 on."""
    fig._rt_gaps = pads.pop("gaps", None)
    pads = {**GRID_PADS, **pads}
    axl = [a for a in np.ravel(np.asarray(axs, dtype=object)) if a is not None and a.get_visible()]
    if letters and len(axl) > 1:
        for a, s in zip(axl, "abcdefghijklmnopqrstuvwxyz"):
            panel_label(a, f"({s})")
    top, leg = 1.0, None
    H = fig.get_size_inches()[1]
    if handles:
        leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=min(ncol, len(handles)),
                         bbox_transform=fig.transFigure, borderaxespad=0.0, **(legend_kw or {}))
        lw = float(leg.get_frame().get_linewidth())
        leg.set_bbox_to_anchor((0.5, 1.0 - (0.5 * lw + LEGEND_EDGE_PT) / 72.0 / H), transform=fig.transFigure)
        fig.canvas.draw()
        y0 = leg.get_window_extent(_renderer(fig)).y0 / fig.bbox.height
        pad_pt = float(pads["pad"]) * float(mpl.rcParams["font.size"])  # added by tight_layout inside the rectangle
        top = min(1.0, y0 - max(0.0, LEGEND_GAP_PT - pad_pt) / 72.0 / H)
    if row_legends:
        if fig._rt_gaps not in ("each", "rows"):
            raise ValueError("row_legends needs gaps='each' or 'rows'")
        fig._rt_row_legends = {
            int(i): fig.legend(**{**dict(loc="lower center", bbox_to_anchor=(0.5, 0.5), borderaxespad=0.0,
                                         bbox_transform=fig.transFigure), **kw}) for i, kw in row_legends.items()}
    fig._rt_rect = (0.0, 0.0, 1.0, top)
    fig._rt_pads = dict(pads)
    relayout(fig)
    return leg


# ---- output ----
class NeedsData(Exception):
    """Raised by a figure function when data (`what`) are missing, so that scripts/make_figures.py skips the figure."""

    def __init__(self, what="data"):
        super().__init__(what)
        self.what = what


@dataclass
class FigContext:
    """Argument of a figure function: a log function and the output folder."""
    log: Callable = print
    root: Path = FIG_ROOT


PDF_INFO = {"Author": "Michael D. Walker"}  # document properties of the saved PDFs


def save_fig(fig, stem, log=print):
    """Save fig as <stem>.pdf and <stem>.png (600 dpi) in FIG_ROOT, log the size, and close fig.
    The canvas is not cropped, which would change the width and thus the printed font size."""
    path = FIG_ROOT / stem
    path.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(path.with_suffix(".pdf"), metadata=PDF_INFO)
        fig.savefig(path.with_suffix(".png"), dpi=600)
    W, H = fig.get_size_inches()
    log(f"[save_fig] {stem}: {W:.2f} x {H:.2f} in")
    plt.close(fig)


def text_width(s, role="label"):
    """Width [in] of the string s at the font size of a role (key of FS)."""
    fig = plt.figure(figsize=(1, 1))
    try:
        t = fig.text(0, 0, s, fontsize=FS[role])
        fig.canvas.draw()
        return t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    finally:
        plt.close(fig)
