"""Make the videos of the iLES and of the neural solvers, each as an MP4 and a GIF file in results/videos.

    python -m rtpinn.figs.videos [NAME ...] [--list] [--no-gif] [--stills] [--max-frames N] [--threads 2] [--out DIR]

They need the iLES frames in results/pyranda/*/video and the trained networks, and a video without them is skipped.
The solver fields are cached in %LOCALAPPDATA%/rtpinn/video_cache, or in ~/rtpinn/video_cache without that variable.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

from . import common as C  # noqa: E402
from .mixing_figs import DIFF_CMAP, DIFF_TICKS, DY_LABEL, _hyphen_tick  # noqa: E402

OUT = C.RESULTS / "videos"
CACHE = Path(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")) / "rtpinn" / "video_cache"
W_LAND = 7.0  # [in]
DPI = 1920 / W_LAND  # 1920 px wide
CRF = 18
GIF_SCALE = 0.375  # GIF width over video width
HOLD_S = 1.0  # the last frame is held this long [s]
FS_HEAD = 10.0  # time above the panels
FS_CBT = 7.0  # tick labels of the color bars
CB_PAD, CB_W, CB_LAB = 0.36, 0.09, 0.26  # [in] color bar: room for the tick labels, bar, label
CB_BLOCK = CB_PAD + CB_W + CB_LAB
L_MARG, B_MARG, R_MARG = 0.42, 0.42, 0.04  # [in] left, bottom, and right margins
T_TITLES = 0.50  # [in] top margin, for the panel titles and the time
ROW_GAP, COL_GAP = 0.10, 0.12  # [in]
STACK_GAP = 0.32  # [in] row gap of stacked maps
LAB_OFF_Y, LAB_OFF_X = 0.19, 0.21  # [in] distance of the axis labels from the axes
MARK_LS = (0, (1.0, 1.5))  # line at the current time or epoch
LEVEL_LS = C.LS["level"]  # level where the recovered value equals the true one
INV_COLOR = C.INV_COLORS["field"]
MARK_Z = 6  # z order of the points at the current time, above that line
TOL = ["#4477AA", "#228833", "#CCBB44", "#EE6677", "#66CCEE", "#AA3377"]  # Paul Tol, bright scheme
INV_SINGLE = "results/inverse/inv_field_n0_s0_local_pyranda-RT_2D_N560_hard_ti-linear_reg0"
INV_MM = "results/inverse/inv_field_n0_s0_local_pyranda-RT_2D_mm_N560_hard_reg0"
CASE_WORDS = {"single": "single mode", "mm": "multi-mode"}
INV_LABEL = "PINN, hard IC, inverse"
WALL_GAP = 0.1  # distance of the contour Y_h = 1/2 from a wall that counts as contact
WALL_SCAN = 1.0  # time step of the search for wall contact
WALL_RULE = 2  # part of the cache key, to be raised when touches() changes
ROLL_XL = (3.05, 5.55)  # vortex roll-up maps, range of x
ROLL_YL = (math.pi / 8, 5 * math.pi / 8)  # range of y, one wavelength around a spike
ROLL_OM_LIN, ROLL_OM_MAX = 1.0, 100.0  # vorticity scale: linear within +-1, logarithmic up to +-100
ROLL_T_END = 20.0  # end of the first window of the solver chain_w20
ROLL_TICK_W = 0.12  # [in] extra room for the y tick labels
ROLL_ROW_GAP = 0.22  # [in] row gap
# names of the marching solvers with windows of 5 and 20 time units (tau_0 = 17.7 time units)
W20_LABEL = C.EXTRA_LABELS["chain_w20"]  # map title
W5_LEGEND = r"PINN,$\,\approx\,0.25\,\tau_0$ windows"  # legend
W20_LEGEND = r"PINN,$\,\approx\,1.1\,\tau_0$ windows"
W20_FIRST = r"PINN, one$\,\approx\,1.1\,\tau_0$ window"  # map title of the first window alone


@dataclass
class Video:
    name: str
    kind: str  # 'maps' | 'compare' | 'vortex_rollup' | 'training'
    case: str  # 'single' | 'mm'
    title: str  # shown by --list
    runs: tuple = ()  # iLES folders in results/pyranda
    grid: tuple = (1, 1)  # 'maps': rows and columns
    labels: tuple = ()  # 'maps': panel titles
    solver: str = ""  # key of common.RUNS, or a folder
    solver_label: str = ""  # map title, by default the name of the solver in the figures
    legend_label: str = ""  # 'compare': shorter name for the legend
    reverse: bool = False  # 'compare': play backward in time
    fps: float = 10.0


VIDEOS = [
    Video("iles_single_vs_multimode_N1120_Yh", "maps", "single", "Single mode above multi-mode, iLES N1120 (portrait)",
          runs=("RT_2D_cfl0.5_N1120", "RT_2D_mm_N1120"), grid=(2, 1),
          labels=(r"iLES, $N_\mathrm{pts} = 1120$, single mode", r"iLES, $N_\mathrm{pts} = 1120$, multi-mode"), fps=10),
    Video("solver_single_vs_iles", "compare", "single",
          "Single mode: the marching neural solver against iLES N560, to the solver's wall contact",
          runs=("RT_2D_N560",), solver="chain", legend_label=W5_LEGEND, fps=8),
    Video("solver_single_w20_vs_iles", "compare", "single",
          "Single mode: the marching neural solver with windows of about 1.1 tau_0 against iLES N560, to the end "
          "of the iLES",
          runs=("RT_2D_N560",), solver="chain_w20", solver_label=W20_LABEL, legend_label=W20_LEGEND, fps=8),
    Video("solver_multimode_vs_iles", "compare", "mm",
          "Multi-mode: the marching neural solver against iLES N560, to the solver's wall contact",
          runs=("RT_2D_mm_N560",), solver="mm_chain", legend_label=W5_LEGEND, fps=6),
    Video("vortex_rollup_single_Yh_vorticity", "vortex_rollup", "single",
          "Vortex roll-up stage, single mode: Y_h and vorticity over one wavelength, iLES N560 and the two marching "
          "solvers",
          runs=("RT_2D_N560",), solver="chain", fps=5),
    Video("inverse_N560_reverse", "compare", "single",
          "Inverse problem, single mode, played backward: from the last snapshot to the recovered initial condition",
          runs=("RT_2D_N560",), solver=INV_SINGLE, solver_label=INV_LABEL, reverse=True, fps=8),
    Video("inverse_multimode_reverse", "compare", "mm",
          "Inverse problem, multi-mode, played backward: from the last snapshot to the recovered initial condition",
          runs=("RT_2D_mm_N560",), solver=INV_MM, solver_label=INV_LABEL, reverse=True, fps=6),
    Video("inverse_training_IC_multimode", "training", "mm",
          "Inverse problem, multi-mode: the initial condition over the training, from a random start",
          runs=("RT_2D_mm_N560",), solver=INV_MM, fps=6),
]
BY_NAME = {v.name: v for v in VIDEOS}


# ---- data ----
def phys_of(case):
    """Physics of the single-mode ('single') or multi-mode ('mm') case, from the config of its marching solver."""
    return C.load_config(C.RUNS["chain" if case == "single" else "mm_chain"]).physics


def run_n(run):
    """N_pts from the name of an iLES folder."""
    m = re.search(r"N(\d+)$", str(run))
    return int(m.group(1)) if m else None


def iles_frames(run):
    """[(t, path)] of the video frames of an iLES, by time."""
    out = []
    for p in (C.PYRANDA_ROOT / run / "video").glob("video_t*.npz"):
        m = re.search(r"video_t(\d+(?:\.\d+)?)\.npz$", p.name)
        if m:
            out.append((float(m.group(1)), p))
    if not out:
        raise FileNotFoundError(f"no video frames in {C.PYRANDA_ROOT / run / 'video'}")
    return sorted(out)


def load_frame(path, keys=("Yh",)):
    """{'x', 'y', keys...} of a frame, with the fields [nx, ny] in float32."""
    with np.load(path) as z:
        out = {"x": np.asarray(z["x"], float), "y": np.asarray(z["y"], float)}
        for k in keys:
            out[k] = np.asarray(z[k], np.float32)
    return out


def width_of(Y, x, lam):
    """h/lambda_0 of a field Y_h [nx, ny], with the mixing width h = 4 int Ybar (1 - Ybar) dx."""
    from ..diagnostics import width_integral
    return float(width_integral(np.asarray(Y, float).mean(axis=1), x)) / lam


# the marching solvers trained further, until they reach a wall
EXTENDED = {"chain": "results/growth/nl05_chain_w5_to_wall", "mm_chain": "results/growth/mm_chain_to_wall"}
EXT_PARENT = {Path(e).name: Path(C.RUNS[k]).name for k, e in EXTENDED.items()}


def solver_dir(solver):
    """Folder of a solver, for a marching solver that of its copy in EXTENDED if the copy reaches a later time."""
    rd = C.run_path(solver)
    ext = EXTENDED.get(str(solver))
    if ext is not None:
        e = C.run_path(ext)
        if (e / "chain.json").exists() and solver_end(e) > solver_end(rd) + 1e-9:
            return e
    return rd


def solver_sources(rd):
    """[[file, bytes, time of change]] of the weights and configs of a solver, the key of the caches."""
    files = sorted(p for p in rd.rglob("*") if p.suffix in (".pt", ".json") and p.is_file())
    return [[p.relative_to(rd).as_posix(), p.stat().st_size, int(p.stat().st_mtime)] for p in files
            if p.name in ("config.json", "chain.json", "inverse_config.json", "start.json") or p.suffix == ".pt"]


def load_solver(rd):
    """Network of a time-marching chain, a single training, or an inverse problem."""
    if (rd / "inverse_config.json").exists():
        from ..inverse import load_inverse
        _, _, model, _ = load_inverse(rd, "cpu")
    else:
        from . import cache as K
        _, model, _ = K.growth_probe().load(rd)
    return model


def solver_info(rd):
    """Times of the observed snapshots of an inverse problem, None for a forward solver."""
    p = rd / "inverse_config.json"
    if not p.exists():
        return None
    return [float(t) for t in json.loads(p.read_text())["obs_times"]]


def solver_end(rd):
    """End of the trained time span, for a chain the end of the last finished window."""
    edges = C.chain_edges(rd)
    if not edges:
        return float(C.load_config(rd).physics.t_max)
    from ..chain import window_name
    k = 0
    while k < len(edges) - 1 and (Path(rd) / window_name(k) / "model_final.pt").exists():
        k += 1
    return float(edges[k])


def _save_cache(path, **arrays):
    """Write the arrays to a temporary file that then replaces the cache.

    If another process holds the cache, a message is printed, and the video is made from the arrays in memory."""
    tmp = path.with_name(f"{path.stem}_{os.getpid()}_tmp.npz")
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    except OSError as e:
        print(f"[videos] cache not written: {e}")
        try:
            tmp.unlink()
        except OSError:
            pass


def solver_Y(rd, times, x, y):
    """Y_h [nt, nx, ny] (float16) of a solver at the times on the grid x, y, from the cache or evaluated."""
    from . import cache as K
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{rd.name}_{x.size}x{y.size}.npz"
    key = json.dumps(solver_sources(rd))
    have = {}
    if path.exists():
        with np.load(path) as z:
            if str(z["key"]) == key and np.array_equal(z["x"], x) and np.array_equal(z["y"], y):
                Y_all = z["Y"]  # read once: every z[...] loads the whole array
                have = {round(float(t), 6): Y_all[i] for i, t in enumerate(z["t"])}
    want = [round(float(t), 6) for t in times]
    missing = [t for t in want if t not in have]
    if missing:
        model = load_solver(rd)
        for i, t in enumerate(missing):
            have[t] = K._eval_Y(model, t, x, y).astype(np.float16)
            if (i + 1) % 50 == 0:
                print(f"[videos] {rd.name}: {i + 1}/{len(missing)} times evaluated", flush=True)
        ts = sorted(have)
        _save_cache(path, t=np.asarray(ts), x=x, y=y, Y=np.stack([have[t] for t in ts]), key=np.array(key))
    return np.stack([np.asarray(have[t], np.float16) for t in want])


def solver_fields(rd, times, x, y, batch=16384):
    """(Y_h, omega_z) [nt, nx, ny] (float32) of a forward solver at the times on the grid x, y, cached as well.

    omega_z = dv/dx - du/dy is computed by automatic differentiation."""
    import torch
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{rd.name}_Yw_{x.size}x{y.size}.npz"
    key = json.dumps(solver_sources(rd))
    have = {}
    if path.exists():
        with np.load(path) as z:
            if str(z["key"]) == key and np.array_equal(z["x"], x) and np.array_equal(z["y"], y):
                Y_all, W_all = z["Y"], z["W"]  # read once: every z[...] loads the whole array
                have = {round(float(t), 6): (Y_all[i], W_all[i]) for i, t in enumerate(z["t"])}
    want = [round(float(t), 6) for t in times]
    missing = [t for t in want if t not in have]
    if missing:
        model = load_solver(rd)
        p0 = next(model.parameters())
        X, Yg = np.meshgrid(np.asarray(x, float), np.asarray(y, float), indexing="ij")
        for t in missing:
            P = torch.tensor(np.stack([np.full(X.size, t), X.ravel(), Yg.ravel()], 1), dtype=p0.dtype)
            Ys, Ws = [], []
            for i in range(0, P.shape[0], batch):
                Xi = P[i:i + batch].clone().requires_grad_(True)
                q = model.primitives(Xi)
                du = torch.autograd.grad(q[1].sum(), Xi, retain_graph=True)[0]
                dv = torch.autograd.grad(q[2].sum(), Xi)[0]
                Ws.append((dv[:, 1] - du[:, 2]).detach().double().cpu().numpy())
                Ys.append(q[4].detach().reshape(-1).double().cpu().numpy())
            have[t] = (np.concatenate(Ys).reshape(X.shape).astype(np.float32),
                       np.concatenate(Ws).reshape(X.shape).astype(np.float32))
        ts = sorted(have)
        _save_cache(path, t=np.asarray(ts), x=x, y=y, Y=np.stack([have[t][0] for t in ts]),
                    W=np.stack([have[t][1] for t in ts]), key=np.array(key))
    return (np.stack([np.asarray(have[t][0], np.float32) for t in want]),
            np.stack([np.asarray(have[t][1], np.float32) for t in want]))


def tips_of(Y, x):
    """(bubble tip, spike tip), the highest and lowest x of the contour Y_h = 1/2, NaN without a crossing."""
    from ..rtdiag import _contour_extremes
    return _contour_extremes(np.asarray(x, float), np.asarray(Y, float), 0.5)


def touches(Y, x, Lx):
    """True if the contour Y_h = 1/2 lies within WALL_GAP of a wall or has passed it.

    Past the wall, a column has no crossing, so the fluid at the nodes next to the walls is checked as well."""
    Y, x = np.asarray(Y, float), np.asarray(x, float)
    xb, xs = tips_of(Y, x)
    if (math.isfinite(xs) and xs <= WALL_GAP) or (math.isfinite(xb) and xb >= Lx - WALL_GAP):
        return True
    lo, hi = x <= WALL_GAP, x >= Lx - WALL_GAP
    return bool((Y[lo] > 0.5).any() or (Y[hi] < 0.5).any())


def first_contact(Ys, x, Lx):
    """Index of the first field that touches a wall, None without contact."""
    for k, Y in enumerate(Ys):
        if touches(Y, x, Lx):
            return k
    return None


def wall_scan(rd, case, t_end):
    """First multiple of WALL_SCAN up to t_end at which a forward solver touches a wall, None without contact.

    It is evaluated on the grid of the iLES with N_pts = 280, and the result is cached."""
    from . import cache as K
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{rd.name}_wall.json"
    key = json.loads(json.dumps({"sources": solver_sources(rd), "gap": WALL_GAP, "step": WALL_SCAN,
                                 "t_end": float(t_end), "rule": WALL_RULE}))
    if path.exists():
        try:
            j = json.loads(path.read_text())
            if j.get("key") == key:
                return j["t_wall"]
        except (ValueError, KeyError):
            pass
    f = load_frame(iles_frames("RT_2D_N280" if case == "single" else "RT_2D_mm_N280")[0][1])
    Lx = phys_of(case).Lx
    model = load_solver(rd)
    t_wall = None
    for k in range(int(math.floor(float(t_end) / WALL_SCAN + 1e-9)) + 1):
        t = k * WALL_SCAN
        if touches(K._eval_Y(model, t, f["x"], f["y"]), f["x"], Lx):
            t_wall = t
            break
    path.write_text(json.dumps({"key": key, "t_wall": t_wall}))
    return t_wall


def ic_field(x, y, modes, c, s, delta, Lx):
    """Y_h = (1 + tanh((x - eta_0)/Delta))/2 [nx, ny] and eta_0 - Lx/2 = sum_m c_m cos(m y) + s_m sin(m y) [ny]."""
    y = np.asarray(y, float)
    eta = sum(float(cm) * np.cos(m * y) + float(sm) * np.sin(m * y) for m, cm, sm in zip(modes, c, s))
    eta = np.asarray(eta, float) * np.ones_like(y)
    return 0.5 * (1.0 + np.tanh((np.asarray(x, float)[:, None] - 0.5 * Lx - eta[None, :]) / float(delta))), eta


# ---- drawing ----
def _style():
    C.use_style()
    mpl.rcParams["axes.unicode_minus"] = False  # write the minus sign as a hyphen
    mpl.rcParams["axes.formatter.use_mathtext"] = False  # mathtext would draw its own minus sign


def _log_ticks(vmax):
    """Ticks of a symmetric log color bar: 0, +-1, +-10, ... up to vmax."""
    p = [10.0 ** e for e in range(0, int(math.floor(math.log10(vmax))) + 1)]
    return [-v for v in reversed(p)] + [0.0] + p


class Canvas:
    """A figure with axes, texts, and color bars placed in inches."""

    def __init__(self, w, h):
        self.W, self.H = float(w), float(h)
        self.fig = plt.figure(figsize=(self.W, self.H))

    def ax(self, x0, y0, w, h):
        return self.fig.add_axes([x0 / self.W, y0 / self.H, w / self.W, h / self.H])

    def text(self, x, y, s, **kw):
        return self.fig.text(x / self.W, y / self.H, s, **kw)

    def map_ax(self, x0, y0, pw, ph, phys, bottom=True, left=True):
        ax = self.ax(x0, y0, pw, ph)
        ax.set_xlim(0, phys.Lx)
        ax.set_ylim(0, phys.Ly)
        ax.grid(False)
        ax.set_xticks([0, 4, 8])
        ax.set_yticks([0, 3, 6])
        ax.tick_params(labelbottom=bottom, labelleft=left, pad=3.0 + C.LW["frame"], labelsize=C.FS["tick"])
        return ax

    def cbar(self, im, x0, y0, h, label, ticks=None, compact=False):
        """Color bar at (x0, y0) with the tick labels on the left, in the shortest form if compact."""
        cax = self.ax(x0, y0, CB_W, h)
        form = mpl.ticker.FuncFormatter(_hyphen_tick) if compact else None
        cb = self.fig.colorbar(im, cax=cax, ticks=ticks, format=form)
        cax.yaxis.set_ticks_position("left")
        cax.yaxis.set_label_position("right")
        cax.tick_params(labelsize=FS_CBT, pad=2.0)
        cb.set_label(label, fontsize=C.FS["label"], labelpad=3.0)
        return cb

    def lateral(self, x_axes, y_lo, y_hi, off=LAB_OFF_Y):
        return self.text(x_axes - off, 0.5 * (y_lo + y_hi), C.LABELS["lateral"], rotation=90, ha="right",
                         va="center", fontsize=C.FS["label"])

    def height(self, x_lo, x_hi, y_axes):
        return self.text(0.5 * (x_lo + x_hi), y_axes - LAB_OFF_X, C.LABELS["height"], ha="center", va="top",
                         fontsize=C.FS["label"])

    def timer(self, x_lo, x_hi, y_panels_top):
        """Text for the time, centered above the panel titles."""
        return self.text(0.5 * (x_lo + x_hi), y_panels_top + 0.24, "", ha="center",
                         va="bottom", fontsize=FS_HEAD)

    def even(self):
        """Set an even number of pixels, which H.264 needs. Agg truncates the size, so it is slightly larger."""
        wpx = 2 * int(round(self.W * DPI / 2.0))
        hpx = 2 * int(round(self.H * DPI / 2.0))
        self.fig.set_size_inches((wpx + 1e-3) / DPI, (hpx + 1e-3) / DPI)


def _image(ax, x, y, F, window=False, **kw):
    """A field [nx, ny] as an image with x horizontal.

    A full map spans the periodic length in y. With window=True, the field is a part of the domain."""
    dx, dy = x[1] - x[0], y[1] - y[0]
    ext = ((x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2) if window
           else (x[0] - dx / 2, x[-1] + dx / 2, 0.0, dy * y.size))
    return ax.imshow(np.asarray(F, np.float32).T, origin="lower", extent=ext, aspect="auto",
                     interpolation="antialiased", **kw)


def _title(ax, text):
    """Panel title on a fixed baseline, so that a subscript does not lift it."""
    return ax.annotate(text, xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 4.5 + C.LW["frame"]),
                       textcoords="offset points", ha="center", va="baseline", fontsize=C.FS["title"],
                       annotation_clip=False)


def _case(v):
    """'Single mode' or 'Multi-mode', for the text above the panels."""
    w = CASE_WORDS[v.case]
    return w[0].upper() + w[1:]


def _curve_axes(ax, x_end, y_max, xlabel=None, ylabel=None, right=False):
    """Limits and labels of a line plot against time or epoch. Returns the line that marks the current one."""
    ax.set_xlim(0.0, 1.025 * x_end)  # room for the last point
    ax.set_ylim(0.0, y_max)
    ax.set_xlabel(xlabel or C.LABELS["time"], fontsize=C.FS["label"])
    ax.set_ylabel(ylabel or C.LABELS["h"], fontsize=C.FS["label"])
    ax.tick_params(labelsize=C.FS["tick"])
    if right:
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
    return ax.axvline(0.0, color="k", ls=MARK_LS, lw=0.8, zorder=5)


def _writer(fps, threads):
    import imageio_ffmpeg
    mpl.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    return FFMpegWriter(fps=fps, codec="libx264", bitrate=-1,
                        extra_args=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white", "-pix_fmt", "yuv420p",
                                    "-crf", str(CRF), "-preset", "slow", "-threads", str(int(threads)),
                                    "-movflags", "+faststart"])


class Render:
    """Writes the frames and the GIF of a video, where update(k) draws frame k of n."""

    def __init__(self, video, cv, n, update, args):
        self.v, self.cv, self.n, self.update, self.args = video, cv, n, update, args

    def run(self):
        out = Path(self.args.out)
        if self.args.max_frames:  # an incomplete video does not replace the full one
            out = out / "_smoke"
        out.mkdir(parents=True, exist_ok=True)
        n = self.n if not self.args.max_frames else min(self.n, self.args.max_frames)
        stills = sorted({0, n // 2, n - 1}) if self.args.stills else []
        hold = 0 if self.args.max_frames else int(round(HOLD_S * self.v.fps))
        path = out / f"{self.v.name}.mp4"
        self.cv.even()
        w = _writer(self.v.fps, self.args.threads)
        with w.saving(self.cv.fig, str(path), DPI):
            for k in range(n):
                self.update(k)
                w.grab_frame(facecolor="white")
                if k in stills:
                    sd = out / "_stills"
                    sd.mkdir(exist_ok=True)
                    self.cv.fig.savefig(sd / f"{self.v.name}_{k:04d}.png", dpi=DPI, facecolor="white")
            for _ in range(hold):
                w.grab_frame(facecolor="white")
        w_px = self.cv.fig.get_size_inches()[0] * DPI
        plt.close(self.cv.fig)
        print(f"[videos] {path.name}: {n} frames")
        if self.args.gif and not self.args.max_frames:
            make_gif(path, out / f"{self.v.name}.gif", 2 * int(round(GIF_SCALE * w_px / 2.0)), self.v.fps)


def make_gif(mp4, gif, width, fps):
    """GIF of an MP4, width px wide, with a palette made from the frames."""
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    vf = (f"fps={fps:g},scale={int(width)}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=192[p];"
          f"[b][p]paletteuse=dither=bayer:bayer_scale=4")
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(mp4), "-vf", vf, "-loop", "0", str(gif)], check=True)
    print(f"[videos] {gif.name}")


# ---- kinds of videos ----
def _smoke(seq, args, reverse=False):
    """The first items of seq, or the last ones if reverse, when --max-frames limits their number."""
    n = args.max_frames
    if n <= 0 or n >= len(seq):
        return seq
    return seq[-n:] if reverse else seq[:n]


LEGEND_LOCS = ("lower right", "upper left", "center right", "lower center", "upper center", "center left")
LEGEND_ROOM = (1.08, 1.16, 1.24, 1.32)  # y limits over the highest point, tried in turn


def _free_legend(ax, curves, pad_pt=5.0, **kw):
    """Put the legend at the first of LEGEND_LOCS that is clear of the curves [(x, y)] by pad_pt points.

    Returns False if there is none, with the legend at the first location."""
    fig = ax.figure
    pts = []
    for x, y in curves:
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.size > 1:
            s = np.linspace(0.0, x.size - 1.0, 8 * (x.size - 1) + 1)
            x, y = np.interp(s, np.arange(x.size), x), np.interp(s, np.arange(y.size), y)
        pts.append(np.column_stack([x, y]))
    P = ax.transData.transform(np.concatenate(pts)) if pts else np.empty((0, 2))
    pad = pad_pt * fig.dpi / 72.0
    for loc in LEGEND_LOCS:
        leg = ax.legend(loc=loc, **kw)
        fig.canvas.draw()  # sets the position of the legend
        r = fig.canvas.get_renderer()
        bb, ab = leg.get_window_extent(r), ax.get_window_extent(r)
        inside = bb.x0 >= ab.x0 - 0.5 and bb.x1 <= ab.x1 + 0.5 and bb.y0 >= ab.y0 - 0.5 and bb.y1 <= ab.y1 + 0.5
        hit = bool(((P[:, 0] >= bb.x0 - pad) & (P[:, 0] <= bb.x1 + pad)
                    & (P[:, 1] >= bb.y0 - pad) & (P[:, 1] <= bb.y1 + pad)).any())
        if inside and not hit:
            return True
    ax.legend(loc=LEGEND_LOCS[0], **kw)
    return False


def _legend_with_room(ax, curves, y_max, **kw):
    """Place the legend with the first y limit of LEGEND_ROOM that leaves a location free."""
    for room in LEGEND_ROOM:
        ax.set_ylim(0.0, room * y_max)
        if _free_legend(ax, curves, **kw):
            return
    ax.set_ylim(0.0, LEGEND_ROOM[0] * y_max)
    _free_legend(ax, curves, **kw)


def common_times(runs):
    """(times that all iLES have in common, [{time: path}] of each iLES)."""
    sets = [{round(t, 6): p for t, p in iles_frames(r)} for r in runs]
    ts = sorted(set.intersection(*[set(s) for s in sets]))
    return ts, sets


def _map_grid(phys, nr, nc):
    """Canvas with nr x nc maps and a color bar beside the top row: (canvas, axes, bar x, bar y range, time text)."""
    pw = (W_LAND - L_MARG - (nc - 1) * COL_GAP - CB_BLOCK - R_MARG) / nc
    ph = pw * phys.Ly / phys.Lx
    W = L_MARG + nc * pw + (nc - 1) * COL_GAP + CB_BLOCK + R_MARG
    H = T_TITLES + nr * ph + (nr - 1) * STACK_GAP + B_MARG
    cv = Canvas(W, H)
    axs = [[cv.map_ax(L_MARG + j * (pw + COL_GAP), H - T_TITLES - (i + 1) * ph - i * STACK_GAP, pw, ph, phys,
                      bottom=(i == nr - 1), left=(j == 0)) for j in range(nc)] for i in range(nr)]
    x_right = L_MARG + nc * pw + (nc - 1) * COL_GAP
    cv.lateral(L_MARG, B_MARG, H - T_TITLES)
    cv.height(L_MARG, x_right, B_MARG)
    head = cv.timer(L_MARG, x_right, H - T_TITLES)
    return cv, axs, x_right + CB_PAD, (H - T_TITLES - ph, H - T_TITLES), head


def build_maps(v, args):
    """Maps of Y_h of several iLES, one frame per common time."""
    _style()
    phys = phys_of(v.case)
    tau0 = C.time_scale(phys)
    times, sets = common_times(v.runs)
    nr, nc = v.grid
    cv, axs, cb_x, (y0, y1), head = _map_grid(phys, nr, nc)
    flat = [a for row in axs for a in row]
    ims = []
    for i in range(len(v.runs)):
        f = load_frame(sets[i][times[0]])
        ims.append(_image(flat[i], f["x"], f["y"], f["Yh"], cmap=C.Y_CMAP, vmin=C.Y_LIM[0], vmax=C.Y_LIM[1]))
        _title(flat[i], v.labels[i])
    cv.cbar(ims[0], cb_x, y0, y1 - y0, C.LABELS["Y"], C.Y_TICKS)

    def update(k):
        t = times[k]
        for i in range(len(v.runs)):
            ims[i].set_data(load_frame(sets[i][t])["Yh"].T)
        head.set_text(C.t_text(t, tau0))

    return Render(v, cv, len(times), update, args)


def _trust(rd):
    """End of the validated window of a solver, infinite without one. A copy in EXTENDED has that of the original."""
    return float((C.TRUST.get(rd.name) or C.TRUST.get(EXT_PARENT.get(rd.name, ""), [math.inf]))[0])


def _solver_label(v):
    return v.solver_label or C.SOLVER_LABELS[C.RUN_KEYS[v.solver]]


def _solver_color(v, inverse):
    if inverse:
        return INV_COLOR
    key = C.RUN_KEYS[v.solver]
    return C.FWD_COLORS.get(key) or C.EXTRA_COLORS[key]


def forward_end(v, rd):
    """End time of the video of a forward solver: the end of the trained time span or the first wall contact."""
    t_end = solver_end(rd)
    t_wall = wall_scan(rd, v.case, t_end)
    return t_end if t_wall is None else min(t_end, t_wall)


def build_compare(v, args):
    """Y_h of the iLES and of a solver, their difference, and both mixing widths against time.

    Beyond the validated window, the maps of the solver are framed, the curve is faded, and the time axis is shaded."""
    _style()
    phys = phys_of(v.case)
    tau0, lam = C.time_scale(phys), C.width_scale(phys)
    rd = solver_dir(v.solver)
    t_ok = _trust(rd)
    obs_t = solver_info(rd)
    t_end = forward_end(v, rd) if obs_t is None else solver_end(rd)
    frames = _smoke([(t, p) for t, p in iles_frames(v.runs[0]) if t <= t_end + 1e-9], args, v.reverse)
    times = [t for t, _ in frames]
    paths = [p for _, p in frames]
    f0 = load_frame(paths[0])
    YS = solver_Y(rd, times, f0["x"], f0["y"])
    k_wall = first_contact(YS, f0["x"], phys.Lx) if obs_t is None else None
    if k_wall is not None:  # end at the first contact
        times, paths, YS = times[:k_wall + 1], paths[:k_wall + 1], YS[:k_wall + 1]
    YI = np.stack([load_frame(p)["Yh"] for p in paths])
    hI = [width_of(Y, f0["x"], lam) for Y in YI]
    hS = [width_of(Y, f0["x"], lam) for Y in YS]
    pw = (W_LAND - L_MARG - COL_GAP - CB_BLOCK - R_MARG) / 2
    ph = pw * phys.Ly / phys.Lx
    H = T_TITLES + 2 * ph + ROW_GAP + B_MARG
    cv = Canvas(W_LAND, H)
    y_top, y_bot = H - T_TITLES - ph, B_MARG
    aI = cv.map_ax(L_MARG, y_top, pw, ph, phys, bottom=False)
    aS = cv.map_ax(L_MARG + pw + COL_GAP, y_top, pw, ph, phys, bottom=False, left=False)
    aD = cv.map_ax(L_MARG, y_bot, pw, ph, phys)
    xh = L_MARG + pw + CB_BLOCK + 0.15  # mixing width, with the y axis on the right
    aH = cv.ax(xh, y_bot, W_LAND - xh - 0.55, ph)
    order = list(range(len(times)))[::-1] if v.reverse else list(range(len(times)))
    k0 = order[0]
    YD = lambda k: YS[k].astype(np.float32) - YI[k]  # noqa: E731
    iI = _image(aI, f0["x"], f0["y"], YI[k0], cmap=C.Y_CMAP, vmin=C.Y_LIM[0], vmax=C.Y_LIM[1])
    iS = _image(aS, f0["x"], f0["y"], YS[k0], cmap=C.Y_CMAP, vmin=C.Y_LIM[0], vmax=C.Y_LIM[1])
    iD = _image(aD, f0["x"], f0["y"], YD(k0), cmap=DIFF_CMAP, vmin=-1.0, vmax=1.0)
    cv.cbar(iI, L_MARG + 2 * pw + COL_GAP + CB_PAD, y_top, ph, C.LABELS["Y"], C.Y_TICKS)
    cv.cbar(iD, L_MARG + pw + CB_PAD, y_bot, ph, DY_LABEL, DIFF_TICKS)
    s_label = _solver_label(v)
    _title(aI, C.iles_label(run_n(v.runs[0])))
    _title(aS, s_label)
    cv.lateral(L_MARG, B_MARG, H - T_TITLES)
    cv.height(L_MARG, L_MARG + pw, B_MARG)
    Tt = np.asarray(times) / tau0
    h_max = max(max(hI), max(hS))
    h_top = LEGEND_ROOM[0] * h_max
    mark = _curve_axes(aH, Tt[-1], h_top, right=True)
    if h_top < 0.6:
        aH.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.1))  # short tick labels
    flag = times[-1] > t_ok + 1e-9  # some frames lie beyond the validated window
    if flag:
        aH.axvspan(t_ok / tau0, aH.get_xlim()[1], facecolor=C.SPAN_COLOR, edgecolor="none", lw=0, zorder=0.2,
                   gid="span")
    cI = C.ILES_COLORS.get(run_n(v.runs[0]), "0.3")
    cS = _solver_color(v, obs_t is not None)
    # a wide line under the thin one of the solver: both show where they agree
    lI, = aH.plot([], [], color=cI, lw=3.0, zorder=2, label=C.iles_label(run_n(v.runs[0])))
    lS, = aH.plot([], [], color=cS, lw=1.5, zorder=3, label=v.legend_label or s_label)
    # beyond the validated window
    lF, = aH.plot([], [], color=cS, lw=1.5 * C.FADE_LW, alpha=C.FADE_ALPHA, zorder=3, solid_capstyle="butt")
    k_ok = int(np.flatnonzero(np.asarray(times) <= t_ok + 1e-9)[-1]) if flag else len(times) - 1
    dI, = aH.plot([], [], "o", color=cI, ms=5, clip_on=False, zorder=MARK_Z)
    dS, = aH.plot([], [], "o", color=cS, ms=4, clip_on=False, zorder=MARK_Z + 1)
    obs = [t for t in (obs_t or []) if t <= times[-1] + 1e-9]
    oI = [hI[int(np.argmin(np.abs(np.asarray(times) - t)))] for t in obs]
    oo = None
    if obs:
        oo, = aH.plot([], [], "o", mfc="none", mec="k", mew=C.OPEN_MEW, ms=C.open_ms(), label="Observed snapshots",
                      clip_on=False, zorder=MARK_Z + 2)
    cv.even()  # final size, needed to place the legend
    _legend_with_room(aH, [(Tt, hI), (Tt, hS)], h_max, fontsize=C.FS["legend"], borderaxespad=1.0)
    head = cv.timer(L_MARG, L_MARG + 2 * pw + COL_GAP, H - T_TITLES)
    head_case = f"{_case(v)}:  "
    framed = [False]

    def update(j):
        k = order[j]
        t = times[k]
        iI.set_data(YI[k].T)
        iS.set_data(YS[k].astype(np.float32).T)
        iD.set_data(YD(k).T)
        if v.reverse:
            lI.set_data(Tt[k:], hI[k:])
            lS.set_data(Tt[k:], hS[k:])
        else:
            lI.set_data(Tt[:k + 1], hI[:k + 1])
            lS.set_data(Tt[:min(k, k_ok) + 1], hS[:min(k, k_ok) + 1])
            if k > k_ok:
                lF.set_data(Tt[k_ok:k + 1], hS[k_ok:k + 1])
        dI.set_data([Tt[k]], [hI[k]])
        dS.set_data([Tt[k]], [hS[k]])
        beyond = t > t_ok + 1e-9
        dS.set_alpha(C.FADE_ALPHA if beyond else 1.0)
        if beyond and not framed[0]:  # the frame then stays
            C.frame_panel(aS)
            C.frame_panel(aD)
            framed[0] = True
        mark.set_xdata([Tt[k], Tt[k]])
        if oo is not None:
            seen = [i for i, to in enumerate(obs) if (to >= t - 1e-9 if v.reverse else to <= t + 1e-9)]
            oo.set_data([obs[i] / tau0 for i in seen], [oI[i] for i in seen])
        head.set_text(head_case + C.t_text(t, tau0))

    return Render(v, cv, len(times), update, args)


def build_vortex_rollup(v, args):
    """Y_h and vorticity over one wavelength: the iLES, the marching solver, and the first window of chain_w20."""
    _style()
    phys = phys_of(v.case)
    tau0 = C.time_scale(phys)
    frames = _smoke([(t, p) for t, p in iles_frames(v.runs[0]) if t <= ROLL_T_END + 1e-9], args)
    times = [t for t, _ in frames]
    paths = [p for _, p in frames]
    f0 = load_frame(paths[0])
    ix = np.flatnonzero((f0["x"] >= ROLL_XL[0] - 1e-9) & (f0["x"] <= ROLL_XL[1] + 1e-9))
    iy = np.flatnonzero((f0["y"] >= ROLL_YL[0] - 1e-9) & (f0["y"] <= ROLL_YL[1] + 1e-9))
    ix = np.arange(max(ix[0] - 1, 0), min(ix[-1] + 2, f0["x"].size))  # one node beyond each edge
    iy = np.arange(iy[0] - 1, iy[-1] + 2)
    xs, ys = f0["x"][ix], f0["y"][iy]
    sub = np.ix_(ix, iy)
    cols = [("iles", C.iles_label(run_n(v.runs[0])), None),
            ("chain", C.SOLVER_LABELS["chain"], solver_dir(v.solver)),
            ("w20", W20_FIRST, solver_dir("chain_w20"))]
    data = {}
    for key, _, rd in cols[1:]:
        data[key] = solver_fields(rd, times, xs, ys)
    t_ok = {key: _trust(rd) for key, _, rd in cols[1:]}
    nc = len(cols)
    L = L_MARG + ROLL_TICK_W  # wider y tick labels
    pw = (W_LAND - L - (nc - 1) * COL_GAP - CB_BLOCK - R_MARG) / nc
    ph = pw * (ROLL_YL[1] - ROLL_YL[0]) / (ROLL_XL[1] - ROLL_XL[0])
    H = T_TITLES + 2 * ph + ROLL_ROW_GAP + B_MARG
    cv = Canvas(W_LAND, H)
    y_top, y_bot = H - T_TITLES - ph, B_MARG
    axs = []
    for i, yb in enumerate((y_top, y_bot)):
        row = []
        for j in range(nc):
            ax = cv.ax(L + j * (pw + COL_GAP), yb, pw, ph)
            ax.set_xlim(*ROLL_XL)
            ax.set_ylim(*ROLL_YL)
            ax.grid(False)
            ax.set_xticks([3.5, 4.5, 5.5])
            ax.set_yticks([0.5, 1.0, 1.5])
            ax.tick_params(labelbottom=(i == 1), labelleft=(j == 0), pad=3.0 + C.LW["frame"],
                           labelsize=C.FS["tick"])
            row.append(ax)
        axs.append(row)
    om_norm = mpl.colors.SymLogNorm(linthresh=ROLL_OM_LIN, linscale=1.0, vmin=-ROLL_OM_MAX, vmax=ROLL_OM_MAX, base=10)

    def fields(k):
        out = []
        f = load_frame(paths[k], ("Yh", "omega"))
        out.append((f["Yh"][sub], f["omega"][sub] * tau0))
        for key, _, _ in cols[1:]:
            out.append((data[key][0][k], data[key][1][k] * tau0))
        return out

    ims = []
    for j, (Yk, Wk) in enumerate(fields(0)):
        iY = _image(axs[0][j], xs, ys, Yk, window=True, cmap=C.Y_CMAP, vmin=C.Y_LIM[0], vmax=C.Y_LIM[1])
        iW = _image(axs[1][j], xs, ys, Wk, window=True, cmap="bwr", norm=om_norm)
        ims.append((iY, iW))
        _title(axs[0][j], cols[j][1])
    x_right = L + nc * pw + (nc - 1) * COL_GAP
    cv.cbar(ims[0][0], x_right + CB_PAD, y_top, ph, C.LABELS["Y"], C.Y_TICKS)
    cv.cbar(ims[0][1], x_right + CB_PAD, y_bot, ph, C.LABELS["omega"], _log_ticks(ROLL_OM_MAX), compact=True)
    cv.lateral(L, B_MARG, H - T_TITLES, off=LAB_OFF_Y + ROLL_TICK_W)
    cv.height(L, x_right, B_MARG)
    head = cv.timer(L, x_right, H - T_TITLES)
    framed = set()

    def update(k):
        t = times[k]
        for j, (Yk, Wk) in enumerate(fields(k)):
            ims[j][0].set_data(np.asarray(Yk, np.float32).T)
            ims[j][1].set_data(np.asarray(Wk, np.float32).T)
            key = cols[j][0]
            if key in t_ok and t > t_ok[key] + 1e-9 and key not in framed:
                C.frame_panel(axs[0][j])
                C.frame_panel(axs[1][j])
                framed.add(key)
        head.set_text(f"{_case(v)}:  " + C.t_text(t, tau0))

    return Render(v, cv, len(times), update, args)


def build_training(v, args):
    """Initial condition recovered by an inverse problem at each logged epoch of the training, beside the true one.

    Below, the initial interface, and the ratios of the mode amplitudes and of the thickness to the true values."""
    _style()
    phys = phys_of(v.case)
    rd = solver_dir(v.solver)
    rep = json.loads((rd / "inverse_report.json").read_text())
    hist, modes = rep["history"], [int(m) for m in rep["modes"]]
    c_t, s_t, d_t = rep["c_true"], rep["s_true"], float(rep["delta_true"])
    f0 = load_frame(iles_frames(v.runs[0])[0][1])
    x, y = f0["x"], f0["y"]
    Y_true, eta_true = ic_field(x, y, modes, c_t, s_t, d_t, phys.Lx)
    a_true = {m: math.hypot(c, s) for m, c, s in zip(modes, c_t, s_t)}
    shown = [m for m in modes if a_true[m] > 1e-9]
    epochs = np.asarray([float(h["epoch"]) for h in hist])
    ratios = {m: np.asarray([math.hypot(h["c"][modes.index(m)], h["s"][modes.index(m)]) / a_true[m] for h in hist])
              for m in shown}
    d_ratio = np.asarray([float(h["delta"]) / d_t for h in hist])
    n_ep = int(rep.get("epochs") or (epochs[-1] + 1))
    pw = (W_LAND - L_MARG - COL_GAP - CB_BLOCK - R_MARG) / 2
    ph = pw * phys.Ly / phys.Lx
    ph2, gap2 = ph - 0.10, 0.52  # [in] height of the line plots, gap above them
    H = T_TITLES + ph + gap2 + ph2 + B_MARG
    cv = Canvas(W_LAND, H)
    y_top, y_bot = H - T_TITLES - ph, B_MARG
    aR = cv.map_ax(L_MARG, y_top, pw, ph, phys)
    aT = cv.map_ax(L_MARG + pw + COL_GAP, y_top, pw, ph, phys, left=False)
    Y0, e0 = ic_field(x, y, modes, hist[0]["c"], hist[0]["s"], hist[0]["delta"], phys.Lx)
    iR = _image(aR, x, y, Y0, cmap=C.Y_CMAP, vmin=C.Y_LIM[0], vmax=C.Y_LIM[1])
    _image(aT, x, y, Y_true, cmap=C.Y_CMAP, vmin=C.Y_LIM[0], vmax=C.Y_LIM[1])
    cv.cbar(iR, L_MARG + 2 * pw + COL_GAP + CB_PAD, y_top, ph, C.LABELS["Y"], C.Y_TICKS)
    _title(aR, f"Recovered initial condition ({INV_LABEL})")
    _title(aT, "True initial condition")
    cv.lateral(L_MARG, y_top, y_top + ph)
    # the line plots below have their own labels
    cv.text(L_MARG + pw + 0.5 * COL_GAP, y_top - LAB_OFF_X, C.LABELS["height"], ha="center", va="top",
            fontsize=C.FS["label"])
    xe = 0.58  # [in] left edge
    aE = cv.ax(xe, y_bot, L_MARG + pw - xe, ph2)
    span = 1.7 * float(np.max(np.abs(eta_true)))  # room for the legend
    aE.set_xlim(0.0, phys.Ly)
    aE.set_ylim(-span, span)
    aE.set_xlabel(C.LABELS["lateral"], fontsize=C.FS["label"])
    aE.set_ylabel(r"Interface $\eta_0 - L_x/2$ [-]", fontsize=C.FS["label"])
    aE.tick_params(labelsize=C.FS["tick"])
    lE, = aE.plot(y, e0, color=INV_COLOR, lw=C.LW["data"], zorder=3, label="Recovered")
    # dashed on top of the other line, so that both show where they agree
    aE.plot(y, eta_true, color="k", ls=C.LS["truth"], lw=C.LW["ref"], zorder=6, label="True")
    aE.legend(loc="upper center", fontsize=C.FS["legend"], ncol=2)
    xc = L_MARG + pw + COL_GAP + 0.52
    aC = cv.ax(xc, y_bot, W_LAND - xc - 0.10, ph2)
    every = [float(np.max(r)) for r in ratios.values()] + [float(np.max(d_ratio))]
    y_hi = max(1.25, 1.08 * max(every))
    mark = _curve_axes(aC, epochs[-1], y_hi, xlabel="Epoch [-]",
                       ylabel=r"Ratio $a_m/a_{m,\mathrm{true}}$, $\Delta/\Delta_\mathrm{true}$ [-]")
    aC.axhline(1.0, color="k", ls=LEVEL_LS, lw=C.LW["ref"], zorder=1, gid="ref")
    curves = []
    for i, m in enumerate(shown):
        ln, = aC.plot([], [], color=TOL[i % len(TOL)], lw=1.4, label=rf"$a_{{{m}}}$")
        curves.append((ln, ratios[m]))
    lD, = aC.plot([], [], color=TOL[5], lw=1.4, label=r"$\Delta$")
    curves.append((lD, d_ratio))
    aC.legend(loc="lower right", fontsize=C.FS["legend"], ncol=min(3, len(curves)))
    # the full curves decide where the label of the level fits
    for ln, r in curves:
        ln.set_data(epochs, r)
    if C.label_level(aC, 1.0, "truth", fallback=None) is None:
        aC.annotate("truth", xy=(0.02, 1.0), xycoords=("axes fraction", "data"), xytext=(0, 1.5),
                    textcoords="offset points", ha="left", va="bottom", fontsize=C.FS["note"], color="k")
    for ln, _ in curves:
        ln.set_data([], [])
    head = cv.timer(L_MARG, L_MARG + 2 * pw + COL_GAP, H - T_TITLES)

    def update(k):
        h = hist[k]
        Yk, ek = ic_field(x, y, modes, h["c"], h["s"], h["delta"], phys.Lx)
        iR.set_data(Yk.T)
        lE.set_data(y, ek)
        for ln, r in curves:
            ln.set_data(epochs[:k + 1], r[:k + 1])
        mark.set_xdata([epochs[k], epochs[k]])
        head.set_text(f"{_case(v)}:  epoch {int(epochs[k]) + (1 if k == len(hist) - 1 else 0)} of {n_ep}")

    return Render(v, cv, len(hist), update, args)


BUILD = {"maps": build_maps, "compare": build_compare, "vortex_rollup": build_vortex_rollup,
         "training": build_training}


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("names", nargs="*", help="videos to make (default: all)")
    ap.add_argument("--list", action="store_true", help="list the videos and exit")
    ap.add_argument("--no-gif", dest="gif", action="store_false", help="skip the GIFs")
    ap.add_argument("--stills", action="store_true", help="also save the first, middle, and last frames as PNG")
    ap.add_argument("--max-frames", type=int, default=0, help="render only this many frames, without a GIF")
    ap.add_argument("--threads", type=int, default=2, help="torch and ffmpeg threads (default 2)")
    ap.add_argument("--out", default=str(OUT), help="output folder (default results/videos)")
    a = ap.parse_args()
    if a.list:
        for v in VIDEOS:
            print(f"{v.name:36s} {v.kind:13s} {v.title}")
        return 0
    import torch
    torch.set_num_threads(int(a.threads))
    names = a.names or [v.name for v in VIDEOS]
    bad = [n for n in names if n not in BY_NAME]
    if bad:
        raise SystemExit(f"unknown video(s): {', '.join(bad)} (see --list)")
    for n in names:
        v = BY_NAME[n]
        try:
            BUILD[v.kind](v, a).run()
        except (C.NeedsData, FileNotFoundError) as exc:
            print(f"[videos] {n}: skipped, needs {getattr(exc, 'what', None) or exc.filename or exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
