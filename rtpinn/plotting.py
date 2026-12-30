"""Figure style (matplotlib 'classic' with one font size per role) and helpers shared by the modules of rtpinn/figs."""
from __future__ import annotations

import math

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---- sizes: fonts and lines in pt, figures in inches (double column) ----
FS = dict(label=10.0, tick=8.0, legend=8.0)
LW = dict(data=1.5, ref=1.2, axes=0.8, grid=0.4, thin=0.8)
FIGSIZE = dict(wide=(7.0, 2.6), grid2x2=(7.0, 5.2), grid2x2_tall=(7.0, 5.6))


def use_style():
    import logging
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    plt.style.use("classic")
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "cm", "mathtext.default": "it",
        "font.size": FS["tick"], "axes.labelsize": FS["label"], "axes.titlesize": FS["label"],
        "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"], "legend.fontsize": FS["legend"],
        "lines.linewidth": LW["data"], "lines.markersize": 4.5, "lines.markeredgewidth": 0.8,
        "axes.linewidth": LW["axes"], "axes.labelpad": 3.0,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 2.0, "ytick.minor.size": 2.0,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "xtick.major.pad": 3.0, "ytick.major.pad": 3.0,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.linestyle": "--", "grid.linewidth": LW["grid"], "grid.color": "k", "grid.alpha": 0.2,
        "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "k", "legend.framealpha": 1.0,
        "legend.borderpad": 0.4, "legend.labelspacing": 0.35, "legend.handlelength": 2.0,
        "legend.handletextpad": 0.6, "legend.numpoints": 1, "legend.borderaxespad": 0.5,
        "axes.autolimit_mode": "data", "axes.xmargin": 0.0, "axes.ymargin": 0.02,
        "axes.formatter.use_mathtext": True, "axes.formatter.useoffset": False,
        "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 600,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
        "image.cmap": "viridis",
    })


# ---- data access ----
def read_log(path):
    """log.csv as a dict of float arrays."""
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    arr = np.atleast_2d(np.genfromtxt(path, delimiter=",", skip_header=1))
    return {k: arr[:, i] for i, k in enumerate(header)}


def _log_ticks(ax, axis="y", max_decades=2.2):
    """Label a log axis shorter than max_decades at 1, 2, and 5 times the powers of ten, not at the powers alone."""
    lo, hi = ax.get_ylim() if axis == "y" else ax.get_xlim()
    lo, hi = min(lo, hi), max(lo, hi)
    if lo <= 0 or math.log10(hi / lo) > max_decades:
        return
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(mpl.ticker.LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
    a.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_locator(mpl.ticker.LogLocator(base=10.0, subs=tuple(float(i) for i in range(2, 10))))
    a.set_minor_formatter(mpl.ticker.NullFormatter())


def _scales(phys):
    """(tau0, lambda_ref, U0) of all figures, with lambda_ref = Ly/4 for any initial modes,
    tau0 = sqrt(lambda_ref / (At g)), and U0 = sqrt(At g lambda_ref)."""
    lam = phys.Ly / 4.0
    Ag = phys.At * abs(phys.gx)
    return math.sqrt(lam / Ag), lam, math.sqrt(Ag * lam)


def rayleigh_growth_rate(phys, k, n=8000):
    """Linear growth rate s at wavenumber k of the tanh interface, from the incompressible Rayleigh equation
    (rho w_x)_x - k^2 rho w = -(g k^2 / s^2) rho_x w with w = 0 at both walls, on n interior points."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    x = np.linspace(0.0, phys.Lx, n + 2)
    h = x[1] - x[0]
    Y = 0.5 * (1.0 + np.tanh((x - 0.5 * phys.Lx) / phys.delta))
    rho = phys.p_ref / ((Y * phys.R_h + (1 - Y) * phys.R_l) * phys.T0)
    rf = 0.5 * (rho[:-1] + rho[1:])
    A = sp.diags([-rf[1:-1] / h ** 2, (rf[:-1] + rf[1:]) / h ** 2 + k ** 2 * rho[1:-1], -rf[1:-1] / h ** 2], [-1, 0, 1], format="csc")
    B = sp.diags((rho[2:] - rho[:-2]) / (2 * h), 0, format="csc")
    mu = eigsh(B, k=1, M=A, which="LA")[0][0]
    return math.sqrt(abs(phys.gx) * k ** 2 * mu)
