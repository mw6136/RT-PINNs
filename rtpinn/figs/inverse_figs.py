"""Figures of the inverse problem: recovered interface, convergence, observed data, and errors.

An arm is one inverse training (arms.py). The truth of an arm is a twin (a trained network) or an iLES.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, MaxNLocator, NullFormatter, NullLocator

from . import arms as A
from . import common as C

PRIOR_LW = 1.2  # outline of a bar with the smoothness prior [pt]
MARK_EPOCHS = 1000  # marker period of the amplitude history [epochs]
MARK_FIRST = 500  # first marker [epoch]
MODE_MS = 4.5  # mode markers [pt]
MODE_MEW = 0.6  # white edge of the mode markers [pt]
ROW3_MS = MODE_MS  # mode markers of the bottom row [pt]
ROW3_END_PT = 2.5  # room between the last sample and the right spine [pt]
MARK_CLEAR_PT = 1.0  # gap between the markers at t = 0 and the tick labels [pt]
N_ETA = 401  # y points of the interface curves
EPOCH_TICKS = (0, 1000, 2000, 3000, 4000)
SUMMARY_LABEL_IN = 1.18  # wider row labels take two lines [in]
ERR_PAD_DEC = 0.15  # room above the largest amplitude error [decades]
ERR_LOW_DEC = 0.3  # least room below the smallest amplitude error [decades]
NOTE_BOX = dict(fc="white", ec="none", pad=1.0)  # background of the notes in the scorecard
HEAD_WEIGHT = "bold"  # group headers of the scorecard
GAP_TOL_IN = 0.004  # tolerance of the column gaps [in]
# style left out of the spectrum: soft IC from random coefficients
SPECTRUM_SKIP = ("soft",)
# color of the Y_h = 1/2 contour on the data maps
DATA_CONTOUR = "white"
# gap between the lateral-position label and the row titles [pt]
DATA_LABEL_GAP_PT = 1.0
# learning rate of the interface parameters, see arms.lr_decay_epoch
LR_DECAY_LABEL = "learning rate at\n0.1 of peak, hard IC"
# label spots in order of preference (common.vline_label)
LR_DECAY_SPOTS = ("bl", "br", "tl", "tr")


# ---- arms, labels, and handles ----
def _done(states):
    return [s for s in states if s.done]


def _columns(states):
    """Twins with at least one finished arm."""
    have = {s.arm.truth for s in states if s.done}
    return [t for t in A.TWINS if t in have]


def _true_idx(rep):
    """Indices in rep['modes'] of the true modes (a_true > 0)."""
    return [i for i, a in enumerate(np.asarray(rep["a_true"], float)) if a > 0]


def _nominal_idx(rep):
    """Index of the largest true mode."""
    return int(np.argmax(np.asarray(rep["a_true"], float)))


def _learns_delta(rep):
    return bool((rep.get("inverse") or {}).get("learn_delta", True))


def arm_label(arm):
    """Row label of an arm: the data type, and what differs from a hard IC, a random start, and no prior."""
    parts = [C.INV_DATA_LABELS[arm.dkey]]
    if arm.map == "soft":
        parts.append("soft IC")
    if arm.start == "linear":
        parts.append("linear start")
    if arm.note:  # grid and data variant of an iLES truth
        parts.append(arm.note)
    if arm.prior != 0.0:
        parts.append("prior")
    return ", ".join(parts)


def _style_present(arms):
    """Map and start styles of the arms in legend order."""
    keys = {A.style_key(a) for a in arms}
    return [k for k in A.STYLE_KEYS if k in keys]


def _style_patch(key):
    """Black bar sample of a map and start style."""
    if key == "soft":
        return Patch(facecolor="white", edgecolor="k", hatch="////", lw=0.8)
    if key == "soft_linear":
        return Patch(facecolor="white", edgecolor="k", hatch="////..", lw=0.8)
    if key == "linear":
        return Patch(facecolor="k", edgecolor="white", hatch="..", lw=0.0)
    return Patch(facecolor="k", edgecolor="k", lw=0.4)


def twin_title(truth):
    """Column title of a twin."""
    return A.TRUTHS[truth]["title"]


def twin_name(truth):
    """Short name of a truth, without amplitude or modes."""
    return A.TRUTHS[truth].get("name") or twin_title(truth).split(", ", 1)[0]


def twin_two_lines(truth):
    """Row title of a truth in two lines."""
    return A.TRUTHS[truth].get("row") or twin_title(truth).replace(", ", "\n", 1)


def _blank():
    """Empty legend slot."""
    return Line2D([], [], ls="none", label=" ", gid="sample")


def _by_rows(rows):
    """(handles, ncol) of a legend whose rows read as the given lists (a legend fills its columns first)."""
    rows = [list(r) for r in rows if r]
    ncol = max(len(r) for r in rows)
    rows = [r + [_blank() for _ in range(ncol - len(r))] for r in rows]
    return [h for col in zip(*rows) for h in col], ncol


def _handles(arms):
    """(handles, ncol) of a line legend: data types in the first row, map and start styles in the second."""
    arms = list(arms)
    colors = [C.sample(C.INV_DATA_LABELS[k], color=C.INV_COLORS[k]) for k in ("field", "field_noise", "contour")
               if any(a.dkey == k for a in arms)]
    styles = [C.sample(A.STYLE_LABELS[k], color="k", ls=C.MAP_LS[k]) for k in _style_present(arms)]
    return _by_rows([colors, styles])


def _pattern_pt(ls):
    """Length [pt] of one period of a dash pattern without the last gap, 0 for a solid line."""
    if isinstance(ls, tuple) and len(ls) == 2 and ls[1]:
        seq = [float(v) for v in ls[1]]
        return sum(seq) - seq[-1]
    return 0.0


def _line_pt(arms):
    """Length [pt] of a line sample that shows the longest pattern of the arms once."""
    return max([_pattern_pt(C.MAP_LS[k]) for k in _style_present(arms)] + [0.0]) + 0.5


def _line_kw(arms):
    """Legend keywords that make the line samples long enough for every pattern of the arms."""
    fs = mpl.rcParams["legend.fontsize"]
    return {"handlelength": max(mpl.rcParams["legend.handlelength"], _line_pt(arms) / float(fs))}


def _spectra_legends(arms, above=False):
    """Keywords of three legends: data types, bar fills and marks (with the triangle if above), and line styles."""
    arms = list(arms)
    colors = [Patch(facecolor=C.INV_COLORS[k], edgecolor=C.INV_COLORS[k], lw=0.4, label=C.INV_DATA_LABELS[k])
               for k in ("field", "field_noise", "contour") if any(a.dkey == k for a in arms)]
    styles = _style_present(arms)
    fills = [_style_patch(k) for k in styles]
    for p, k in zip(fills, styles):
        p.set_label(A.STYLE_LABELS[k])
    marks = []
    if any(a.prior != 0.0 for a in arms):
        marks.append(Patch(facecolor="white", edgecolor="k", lw=PRIOR_LW, label="prior"))
    if above:
        marks.append(C.sample("above truth", color="k", ls="none", marker="^", mfc="white"))
    marks.append(Line2D([], [], ls="none", marker="s", mfc="none", mec="k", mew=C.OPEN_MEW, ms=C.open_ms(),
                        label="truth", gid="sample"))
    lines = [C.sample(A.STYLE_LABELS[k], color="k", ls=C.MAP_LS[k]) for k in styles]
    lines.append(Line2D([], [], color="k", ls=C.LS["truth"], lw=C.LW["ref"], label="truth", gid="sample"))
    symbols, ncol = _by_rows([fills, marks])
    return (dict(handles=colors, ncol=len(colors)), dict(handles=symbols, ncol=ncol),
            dict(handles=lines, ncol=len(lines), **_line_kw(arms)))


# ---- drawing helpers ----
def _bars(ax, x, h, w, arm, w_pt, bottom=0.0):
    """Bars of one arm, outlined in black for an arm with the prior. w_pt is the printed bar width [pt]."""
    st = A.arm_style(arm)
    ax.bar(x, h, width=w, bottom=bottom, align="center", zorder=2.0, **st["bar"])
    if arm.prior != 0.0:
        lw = min(PRIOR_LW, max(0.5, 0.25 * w_pt))
        ax.bar(x, h, width=w, bottom=bottom, align="center", fill=False, edgecolor="k", lw=lw, zorder=2.2)


def _bar_pt(fig, ncols, w_units, x_units, frac=0.78):
    """Approximate printed width [pt] of a bar w_units wide on an axis of length x_units in one of ncols panels."""
    return w_units / x_units * frac * fig.get_size_inches()[0] / ncols * 72.0


def _line(ax, x, y, arm):
    """Line of one arm in the style of arms.arm_style."""
    st = A.arm_style(arm)
    ax.plot(x, y, color=st["color"], ls=st["ls"], lw=C.LW["data"])


def _level_once(axes, y, text):
    """Label the level y in the first panel with a free spot, else beside the last panel."""
    xs = (0.02, 0.98, 0.5)
    for ax in axes:
        t = C.label_level(ax, y, text, xs=xs, fallback=None)
        if t is not None:
            return t
    return C.label_level(axes[-1], y, text, xs=xs)


def _epoch_axis(ax, labels=True):
    ax.set_xlim(0, 4000)
    ax.xaxis.set_major_locator(FixedLocator(EPOCH_TICKS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(labelbottom=labels)


def _gap_ratios(nc, gaps=None):
    """Width ratios of nc equal panels with spacer columns between them; gaps in panel widths (default 0.2)."""
    gaps = [0.2] * (nc - 1) if gaps is None else [float(g) for g in gaps]
    out = []
    for k in range(nc):
        out.append(1.0)
        if k < nc - 1:
            out.append(gaps[k])
    return out


def _fit_column_gaps(fig, axs, gss, iters: int = 4):
    """Fit each spacer column to the widest labels that face it in any row, and repeat the layout until the gaps settle.

    axs [rows, nc] holds the panels, gss the grids with the ratios of _gap_ratios."""
    A = np.asarray(axs, dtype=object)
    if A.ndim != 2 or A.shape[1] < 2:
        return
    nr, nc = A.shape
    wp = float(fig._rt_pads["w_pad"]) * mpl.rcParams["font.size"] / 72.0
    W = fig.get_size_inches()[0]
    for _ in range(int(iters)):
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        need = [0.0] * (nc - 1)
        for i in range(nr):
            for k in range(nc - 1):
                a, b = A[i, k], A[i, k + 1]
                ra = max(0.0, a.get_tightbbox(r).x1 - a.bbox.x1)
                lb = max(0.0, b.bbox.x0 - b.get_tightbbox(r).x0)
                need[k] = max(need[k], (ra + lb) / fig.dpi)
        gaps = [v + wp for v in need]
        pos = [a.get_position() for a in A[0]]
        now = [(pos[k + 1].x0 - pos[k].x1) * W for k in range(nc - 1)]
        if max(abs(g - v) for g, v in zip(gaps, now)) < GAP_TOL_IN:
            break
        panel = ((pos[-1].x1 - pos[0].x0) * W - sum(gaps)) / nc
        if panel <= 0.0:
            break
        ratios = _gap_ratios(nc, [g / panel for g in gaps])
        for gs in gss:
            gs.set_width_ratios(ratios)
        C.relayout(fig)


def _pow2_log_axis(ax, lo, hi):
    """Log y axis with plain numbers at powers of 2."""
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ticks = [2.0 ** k for k in range(-6, 8) if lo <= 2.0 ** k <= hi]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())


# ---- recovered spectrum and interface ----
def amp_errors(rep):
    """Amplitude errors |a_m/a_m,true - 1| of the true modes, and True where the amplitude is above the truth."""
    ti = _true_idx(rep)
    r = np.asarray(rep["a_rec"], float)[ti] / np.asarray(rep["a_true"], float)[ti]
    return np.abs(r - 1.0), r > 1.0


def _err_limits(errs, mark_top=False):
    """Limits of the shared log axis of the errors. mark_top adds room for a triangle on the largest bar."""
    v = np.concatenate([np.ravel(np.asarray(e, float)) for e in errs]) if errs else np.array([])
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return 1e-4, 1.0
    lo = 10.0 ** math.floor(math.log10(float(v.min())) - ERR_LOW_DEC)
    hi = 10.0 ** (math.log10(float(v.max())) + ERR_PAD_DEC + (0.1 if mark_top else 0.0))
    return lo, max(hi, 10.0 * lo)


def spectrum_arms(main):
    """The main arms without the styles in SPECTRUM_SKIP."""
    return [s for s in main if A.style_key(s.arm) not in SPECTRUM_SKIP]


def build_spectra(states):
    """Per twin: spectrum of the main arms, amplitude errors of every finished arm, and interfaces of the main arms."""
    C.use_style()
    done = _done(states)
    if not done:
        raise C.NeedsData("inverse reports (no arm has finished)")
    cols = _columns(states)
    main = A.main_arms(states)
    spec = spectrum_arms(main)
    nc = len(cols)
    errs = {s.id: amp_errors(s.report) for s in done}
    e_max = max(float(e.max()) for e, _ in errs.values())
    e_lo, e_hi = _err_limits([e for e, _ in errs.values()],
                             mark_top=any(bool(np.any(up & (e >= e_max))) for e, up in errs.values()))
    fig = plt.figure(figsize=(C.WIDTH_DOUBLE, 7.5))
    gs = fig.add_gridspec(3, nc, height_ratios=[1.0, 1.04, 1.2])
    axs = np.empty((3, nc), dtype=object)
    yy = np.linspace(0.0, 2.0 * math.pi, N_ETA)
    shown, above = [], False
    for j, t in enumerate(cols):
        every = [s for s in done if s.arm.truth == t]
        mains = [s for s in main if s.arm.truth == t]
        bars = [s for s in spec if s.arm.truth == t]
        shown += every
        rep0 = every[0].report
        modes = np.asarray(rep0["modes"], int)
        at = np.asarray(rep0["a_true"], float)
        ti = _true_idx(rep0)
        # spectrum
        ax = axs[0, j] = fig.add_subplot(gs[0, j])
        nb = max(len(bars), 1)
        w = min(0.8 / nb, 0.5)
        top = float(at.max())
        for k, s in enumerate(bars):
            a = np.asarray(s.report["a_rec"], float)
            _bars(ax, modes - 0.5 * w * nb + w * (k + 0.5), a, w, s.arm,
                  w_pt=_bar_pt(fig, nc, w, len(modes) + 0.2))
            top = max(top, float(a.max()))
        ax.plot(modes[ti], at[ti], ls="none", marker="s", mfc="none", mec=C.ref_color(ax), mew=C.OPEN_MEW,
                ms=C.open_ms(), zorder=6, gid="ref")
        ax.set_xlim(modes[0] - 0.6, modes[-1] + 0.6)
        ax.xaxis.set_major_locator(FixedLocator(modes))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(0.0, 1.12 * top)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.set_xlabel(C.LABELS["mode_no"])
        ax.grid(True, axis="y")
        ax.grid(False, axis="x")
        C.panel_title(ax, twin_title(t), above_letter=True)
        # amplitude errors, bars from the bottom of the shared log axis
        ax = axs[1, j] = fig.add_subplot(gs[1, j])
        ax.set_yscale("log")
        xs = np.arange(len(ti), dtype=float)
        w = min(0.8 / len(every), 0.5)
        for k, s in enumerate(every):
            e, up = errs[s.id]
            e = np.maximum(e, e_lo)
            xk = xs - 0.5 * w * len(every) + w * (k + 0.5)
            _bars(ax, xk, e - e_lo, w, s.arm, bottom=e_lo, w_pt=_bar_pt(fig, nc, w, len(ti) + 0.2))
            if up.any():
                ax.plot(xk[up], e[up], ls="none", marker="^", ms=C.open_ms(), mfc="white", mec="k", mew=C.OPEN_MEW,
                        zorder=5, clip_on=False)
                above = True
        ax.set_ylim(e_lo, e_hi)
        C.sparse_log_ticks(ax, "y", max_labels=5)
        ax.tick_params(labelleft=(j == 0))
        ax.set_xlim(-0.6, len(ti) - 0.4)
        ax.xaxis.set_major_locator(FixedLocator(xs))
        ax.xaxis.set_major_formatter(mpl.ticker.FixedFormatter([str(int(modes[i])) for i in ti]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(C.LABELS["mode_no"])
        ax.grid(True, axis="y")
        ax.grid(False, axis="x")
        # interface
        ax = axs[2, j] = fig.add_subplot(gs[2, j])
        emax = float(np.max(np.abs(A.eta0(rep0, yy, "true"))))
        for s in mains:
            e = A.eta0(s.report, yy)
            _line(ax, yy, e, s.arm)
            emax = max(emax, float(np.max(np.abs(e))))
        ax.plot(yy, A.eta0(rep0, yy, "true"), color=C.ref_color(ax), ls=C.LS["truth"], lw=C.LW["ref"], zorder=6,
                gid="ref")
        ax.set_xlim(0.0, 2.0 * math.pi)
        ax.xaxis.set_major_locator(FixedLocator([0, 2, 4, 6]))
        ax.set_ylim(-1.18 * emax, 1.18 * emax)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
        ax.set_xlabel(C.LABELS["lateral"])
    axs[0, 0].set_ylabel(C.LABELS["amp"])
    axs[1, 0].set_ylabel(C.LABELS["err_amp"])
    axs[2, 0].set_ylabel(C.LABELS["eta0"])
    colors, symbols, lines = _spectra_legends([s.arm for s in shown], above=above)
    C.finish_grid(fig, axs, **colors, row_legends={1: symbols, 2: lines}, gaps="each")
    return fig


def fig_inverse_spectra(ctx):
    """Recovered initial perturbation of the three twins: spectrum, amplitude errors, and interface."""
    C.use_style()
    return build_spectra(A.load_reports(log=ctx.log))


# ---- convergence ----
def _fit_series(state):
    """Times [n], amplitude ratios to the twin [n, K], and the K true modes, or None without a truth fit."""
    rep = state.report
    tf = A.truth_fit(state)
    if not tf or not tf.get("rows"):
        return None
    modes = list(rep["modes"])
    ti = _true_idx(rep)
    tm = [modes[i] for i in ti]
    fm = list(tf.get("modes") or modes)
    at, ar = np.asarray(rep["a_true"], float), np.asarray(rep["a_rec"], float)
    t = [0.0]
    r = [ar[ti] / at[ti]]
    for row in tf["rows"]:
        amp, tw = np.asarray(row["amp"], float), np.asarray(row["amp_twin"], float)
        idx = [fm.index(m) for m in tm]
        t.append(float(row["t"]))
        r.append(amp[idx] / np.maximum(tw[idx], 1e-300))
    return np.asarray(t), np.asarray(r), tm


def _obs_times(arms):
    """Observation times in the reports of the arms."""
    return sorted({float(v) for s in arms for v in s.report["inverse"]["obs_times"]})


def _mark_idx(epoch, k=0, n=1, every=MARK_EPOCHS, first=MARK_FIRST):
    """History indices of the markers of mode k of n, shifted from mode to mode so that the markers do not stack."""
    ep = np.asarray(epoch)
    step = float(np.median(np.diff(ep))) if ep.size > 1 else 1.0
    off = int(round(k * every / max(n, 1) / step)) * step
    ok = (ep >= first + off) & (ep < EPOCH_TICKS[-1]) & (np.abs(np.mod(ep - first - off, every)) < 1e-9)
    return [int(i) for i in np.nonzero(ok)[0]]


def _row3_end(ax, x_last, markers):
    """End the time axis just after the last sample x_last. Needs the final layout, because the room is in points."""
    W = ax.bbox.width * 72.0 / ax.figure.dpi
    half = 0.5 * (ROW3_MS + MODE_MEW) if markers else 0.5 * mpl.rcParams["lines.linewidth"]
    frac = min((half + ROW3_END_PT) / max(W, 1.0), 0.2)
    ax.set_xlim(0.0, float(x_last) / (1.0 - frac))


def build_convergence(states, log=print):
    """Amplitude and thickness ratios against epoch, and the final solution over time, one column per twin."""
    C.use_style()
    tau0 = _tau0()
    main = A.main_arms(states)
    if not main:
        raise C.NeedsData("inverse reports (no arm has finished)")
    cols = [t for t in A.TWINS if any(s.arm.truth == t for s in main)]
    nc = len(cols)
    fig = plt.figure(figsize=(C.WIDTH_DOUBLE, 7.0))
    # the epoch rows and the time row are two grids with equal spacer columns, which keeps the panels aligned
    outer = fig.add_gridspec(2, 1, height_ratios=[2.1, 1.07])
    top = outer[0].subgridspec(2, 2 * nc - 1, hspace=0.14, wspace=0.0, width_ratios=_gap_ratios(nc))
    bot = outer[1].subgridspec(1, 2 * nc - 1, wspace=0.0, width_ratios=_gap_ratios(nc))
    axs = np.empty((3, nc), dtype=object)
    for j in range(nc):
        axs[0, j] = fig.add_subplot(top[0, 2 * j])
        axs[1, j] = fig.add_subplot(top[1, 2 * j], sharex=axs[0, j])
        axs[2, j] = fig.add_subplot(bot[0, 2 * j])
    d_all = [np.array([1.0])]
    t_last, marked = [], []
    for j, t in enumerate(cols):
        arms = [s for s in main if s.arm.truth == t]
        a1, a2, a3 = axs[:, j]
        has_marks = False
        for s in arms:
            rep, st = s.report, A.arm_style(s.arm)
            h = A.amp_history(rep)
            ti = _true_idx(rep)
            multi = len(ti) > 1
            # amplitude ratio against epoch
            if multi:
                for kk, i in enumerate(ti):
                    m = int(rep["modes"][i])
                    a1.plot(h["epoch"], h["ratio"][:, i], color=st["color"], ls=st["ls"], lw=C.LW["data"],
                            marker=C.MODE_MARKERS.get(m, "o"), ms=MODE_MS, mfc=st["color"], mec="white",
                            mew=MODE_MEW, markevery=_mark_idx(h["epoch"], kk, len(ti)))
            else:
                i = _nominal_idx(rep)
                a1.plot(h["epoch"], h["ratio"][:, i], color=st["color"], ls=st["ls"], lw=C.LW["data"])
            # thickness ratio against epoch
            if _learns_delta(rep):
                a2.plot(h["epoch"], h["delta_ratio"], color=st["color"], ls=st["ls"], lw=C.LW["data"])
                d_all.append(h["delta_ratio"])
            # final solution against the twin
            fs = _fit_series(s)
            if fs is None:
                log(f"[inverse_figs] {s.id}: no truth fit, left out of the bottom row")
                continue
            tt, rr, tm = fs
            for k, m in enumerate(tm):
                # not clipped, so that the markers at t = 0 stay whole
                kw = (dict(marker=C.MODE_MARKERS.get(m, "o"), ms=ROW3_MS, mfc=st["color"], mec="white",
                           mew=MODE_MEW) if multi else {})
                a3.plot(tt / tau0, rr[:, k], color=st["color"], ls=st["ls"], lw=C.LW["data"], zorder=4,
                        clip_on=False, **kw)
            has_marks = has_marks or multi
        # limits and truth levels
        for ax in (a1, a2):
            _epoch_axis(ax, labels=(ax is a2))
        a1.set_ylim(0.0, 1.2)
        a1.yaxis.set_major_locator(FixedLocator([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]))
        a2.set_xlabel(C.LABELS["epoch"])
        obs = _obs_times(arms)
        tl = max([obs[-1]] + [float(r["t"]) for s in arms for r in ((A.truth_fit(s) or {}).get("rows") or [])])
        t_last.append(tl)
        marked.append(has_marks)
        a3.set_xlim(0.0, 1.04 * tl / tau0)  # provisional, see _row3_end
        a3.set_xlabel(C.LABELS["time"])
        a3.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        if has_marks:
            # tick labels clear of the markers at t = 0
            a3.tick_params(axis="y", pad=mpl.rcParams["ytick.major.pad"] + 0.5 * ROW3_MS + 0.5 * MODE_MEW
                           + MARK_CLEAR_PT)
        lim = C.auto_lim(a3, pad=0.12)
        if lim is not None:
            lo, hi = min(lim[0], 1.0), max(lim[1], 1.0)
            span = max(hi - lo, 0.01)
            a3.set_ylim(lo - 0.04 * span, hi + 0.12 * span)
            a3.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        for ax in (a1, a2, a3):
            ax.axhline(1.0, color=C.ref_color(ax), ls=C.LS["truth"], lw=C.LW["ref"], zorder=6, gid="ref")
        C.panel_title(a1, twin_title(t), above_letter=True)
    dv = np.concatenate([np.ravel(d) for d in d_all])
    dv = dv[np.isfinite(dv) & (dv > 0)]
    lo = 0.9 * min(1.0, float(dv.min()))
    hi = max(2.0, float(dv.max()) * 10.0 ** 0.08)
    for j in range(nc):
        _pow2_log_axis(axs[1, j], lo, hi)
        if j:
            axs[0, j].tick_params(labelleft=False)
            axs[1, j].tick_params(labelleft=False)
    axs[0, 0].set_ylabel(C.LABELS["ratio_a"])
    axs[1, 0].set_ylabel(C.LABELS["ratio_delta"])
    axs[2, 0].set_ylabel(C.LABELS["ratio_at"])
    handles, ncol = _handles([s.arm for s in main])
    C.finish_grid(fig, axs, handles=handles, ncol=ncol, legend_kw=_line_kw([s.arm for s in main]))
    _fit_column_gaps(fig, axs, (top, bot))
    for j in range(nc):
        _row3_end(axs[2, j], t_last[j] / tau0, marked[j])
    # event lines, labels, and mode legend
    decay = [A.lr_decay_epoch(s.report) for s in main if s.arm.map == "hard"]
    decay = [e for e in decay if e is not None]
    labeled = False
    for j, t in enumerate(cols):
        arms = [s for s in main if s.arm.truth == t]
        if decay and any(s.arm.map == "hard" for s in arms):
            x_dec = float(np.median(decay))
            C.mark_event(axs[0, j], x_dec)
            if not labeled:  # label the first line only
                C.vline_label(axs[0, j], x_dec, LR_DECAY_LABEL, order=LR_DECAY_SPOTS)
                labeled = True
        for k, to in enumerate(_obs_times(arms)):
            C.mark_event(axs[2, j], to / tau0, "obs." if k == 0 else None)
    for i in range(3):
        _level_once(list(axs[i]), 1.0, "truth")
    multi = [j for j, t in enumerate(cols) if any(len(_true_idx(s.report)) > 1 for s in main if s.arm.truth == t)]
    if multi:
        j = multi[0]
        ms = sorted({int(s.report["modes"][i]) for s in main if s.arm.truth == cols[j] for i in _true_idx(s.report)})
        hs = [C.sample(rf"$n_m = {m}$", color="k", ls="none", marker=C.MODE_MARKERS.get(m, "o")) for m in ms]
        C.legend(axs[0, j], handles=hs, prefer=("lower right", "lower center", "center right", "center",
                                                 "lower left", "upper left"),
                 handletextpad=0.3, borderpad=0.3, labelspacing=0.25)
    # the labels may have changed the column gaps
    _fit_column_gaps(fig, axs, (top, bot))
    for j in range(nc):
        _row3_end(axs[2, j], t_last[j] / tau0, marked[j])
    C.settle_notes(fig)
    return fig


def _tau0():
    """Time scale tau_0 of the twins."""
    from ..physics import Physics
    return C.time_scale(Physics())


def fig_inverse_convergence(ctx):
    """Convergence of the inverse trainings, and the final solution against the twins over time."""
    C.use_style()
    return build_convergence(A.load_reports(log=ctx.log), log=ctx.log)


# ---- observed data ----

# ticks of the maps
DATA_TICKS = dict(xticks=(0, 4, 8), yticks=(0, 3, 6))


def _data_left(nrows, ncol, phys, times, tau0, row_titles):
    """Left margin [in] for a gap of DATA_LABEL_GAP_PT between the axis label and the row titles."""
    fig, axs, _ = C.map_grid(nrows, ncol, phys, **DATA_TICKS)
    try:
        out = C.column_headers(fig, axs, times, tau0, row_titles=row_titles)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        lab = next(t for t in fig.texts if t.get_text() == C.LABELS["lateral"])
        x1 = lab.get_window_extent(r).x1
        x0 = min(t.get_window_extent(r).x0 for t in out["rows"])
        left = axs[0, 0].get_position().x0 * fig.get_size_inches()[0]
        return left - ((x0 - x1) / fig.dpi - DATA_LABEL_GAP_PT / 72.0)
    finally:
        plt.close(fig)


def build_data(snaps):
    """Maps of Y_h with the Y_h = 1/2 contour at the observation times, one row per truth.

    snaps: {truth: {t_s, x, y, Y_s [nt, nx, ny]}}."""
    C.use_style()
    from ..physics import Physics
    phys = Physics()
    rows = [t for t in A.TRUTHS if t in snaps]
    obs = {t: sorted(float(v) for v in A.TRUTHS[t]["obs"]) for t in rows}
    ncol = max(len(v) for v in obs.values())
    tau0 = C.time_scale(phys)
    times = [obs[t] for t in rows]
    titles = [twin_two_lines(t) for t in rows]
    left = _data_left(len(rows), ncol, phys, times, tau0, titles)
    fig, axs, cax = C.map_grid(len(rows), ncol, phys, left=left, **DATA_TICKS)
    mesh = None
    for i, t in enumerate(rows):
        d = snaps[t]
        ts = np.asarray(d["t_s"], float)
        for j, to in enumerate(obs[t]):
            ax = axs[i, j]
            k = int(np.argmin(np.abs(ts - to)))
            if abs(ts[k] - to) > 1e-6:
                raise C.NeedsData(f"snapshot of {t} at t = {to:g}")
            x, y, Y = np.asarray(d["x"], float), np.asarray(d["y"], float), np.asarray(d["Y_s"][k], float)
            mesh = C.draw_map(ax, x, y, Y, cmap=C.Y_CMAP, vmin=C.Y_LIM[0], vmax=C.Y_LIM[1])
            yc = np.concatenate([y, [y[0] + (y[1] - y[0]) * y.size]])
            Yc = np.concatenate([Y, Y[:, :1]], axis=1)
            ax.contour(x, yc, Yc.T, levels=[0.5], colors=DATA_CONTOUR, linewidths=C.LW["thin"])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_ticks(list(C.Y_TICKS))
    cb.set_label(C.LABELS["Y"], fontsize=C.FS["label"])
    C.column_headers(fig, axs, times, tau0, row_titles=titles)
    return fig


def iles_truth_snapshots(truth, log=print):
    """Y_h snapshots {t_s, x, y, Y_s [nt, nx, ny]} of an iLES truth, or None without the simulation."""
    info = A.ILES_TRUTHS[truth]
    phys = C.load_config(C.RUNS[info["phys_run"]]).physics
    grids = (int(info["grid"]),)
    cs = C.iles_cases(phys, case=info["case"], grids=grids)
    if not cs:
        log(f"[inverse_figs] no iLES data for {truth} (N{grids[0]}): row left out")
        return None
    c = cs[0]
    x = y = None
    ts, Ys = [], []
    for to in (float(v) for v in info["obs"]):
        s = C.snapshot(c, "Y", to, grids=grids)
        if s is None:
            raise C.NeedsData(f"iLES dump of {c.name} at t = {to:g}")
        x, y, F = s
        ts.append(to)
        Ys.append(np.asarray(F, np.float32))
    return {"t_s": np.asarray(ts, float), "x": np.asarray(x, float), "y": np.asarray(y, float),
            "Y_s": np.asarray(Ys)}


def fig_inverse_data(ctx):
    """Mass fraction Y_h that the inverse solver observes, for the twins and the iLES truths."""
    C.use_style()
    from . import cache as K
    snaps = {}
    for t in A.TWINS:
        snaps[t] = K.pinn_snapshots_at(C.RESULTS / "growth" / t, A.TWINS[t]["obs"], 140, log=ctx.log)
    for t in A.ILES_TRUTHS:
        s = iles_truth_snapshots(t, log=ctx.log)
        if s is not None:
            snaps[t] = s
    return build_data(snaps)


# ---- scorecard ----
def _metrics(rep):
    """Errors of a report: amplitude, phase [rad], thickness (None if Delta is not learned), and false-mode energy."""
    multi = len(_true_idx(rep)) > 1
    amp = float(rep["E_a"] if multi else rep["amp_err"])
    thick = float(rep["delta_rel_err"]) if _learns_delta(rep) and rep.get("delta_rel_err") is not None else None
    return amp, float(rep["phase_err"]), thick, float(rep["false_mode_energy"])


def _wrap(label, max_in, role="tick"):
    """Break a row label after a comma into two lines if it is wider than max_in [in]."""
    if C.text_width(label, role) <= max_in or ", " not in label:
        return label
    parts = label.split(", ")
    for k in range(len(parts) - 1, 0, -1):
        first = ", ".join(parts[:k]) + ","
        if C.text_width(first, role) <= max_in:
            return first + "\n" + ", ".join(parts[k:])
    return parts[0] + ",\n" + ", ".join(parts[1:])


def _summary_rows(states):
    """Rows of the scorecard from top to bottom: ('head' or 'arm', y, text, state)."""
    out, y = [], 0.0
    groups = A.by_truth(states)
    for t in A.TRUTHS:
        ss = groups.get(t) or []
        if not ss:
            continue
        out.append(("head", y, twin_name(t), None))
        y -= 1.0
        for s in ss:
            lab = _wrap(arm_label(s.arm), SUMMARY_LABEL_IN)
            two = "\n" in lab
            y -= 0.25 if two else 0.0
            out.append(("arm", y, lab, s))
            y -= 1.25 if two else 1.0
    return out


def _guide_kw():
    """Row guides in the style of the grid."""
    rc = mpl.rcParams
    return dict(color=rc["grid.color"], alpha=rc["grid.alpha"], ls=rc["grid.linestyle"], lw=rc["grid.linewidth"])


def build_summary(states, out_root=None, log=print):
    """Dot chart of the errors of every arm, grouped by truth. With out_root, also writes the LaTeX table."""
    C.use_style()
    if not _done(states):
        raise C.NeedsData("inverse reports (no arm has finished)")
    rows = _summary_rows(states)
    arm_rows = [r for r in rows if r[0] == "arm"]
    y_lo, y_hi = min(r[1] for r in rows) - 0.7, 0.6
    n_units = y_hi - y_lo
    fig = plt.figure(figsize=(C.WIDTH_DOUBLE, 0.95 + n_units * 13.5 / 72.0))
    xlabels = (C.LABELS["err_amp"], C.LABELS["err_phase"], C.LABELS["err_thick"], C.LABELS["false_energy"])
    widths = [C.text_width(lab, "label") + 0.04 for lab in xlabels]  # as wide as the x label
    gs = fig.add_gridspec(1, 4, width_ratios=widths)
    axs = [fig.add_subplot(gs[0, 0])]
    axs += [fig.add_subplot(gs[0, k], sharey=axs[0]) for k in range(1, 4)]
    vals = {k: [] for k in range(4)}
    for kind, y, text, s in arm_rows:
        if s.done:
            m = _metrics(s.report)
            for k in range(4):
                vals[k].append((y, m[k]))
    fs_note = C.FS["note"]
    guide = _guide_kw()
    for k, ax in enumerate(axs):
        pts = [(y, v) for y, v in vals[k] if v is not None]
        arrs = [np.array([v for _, v in pts])] if pts else [np.array([1e-3, 1e-1])]
        # at least 2.5 decades, because labels at 1, 2, and 5 collide in narrow panels
        C.set_log_lim(ax, arrs, axis="x", floor=C.FLOOR, max_labels=4, min_decades=2.5, pad_dec=0.3)
        if pts:
            C.floor_markers(ax, [v for _, v in pts], [y for y, _ in pts])
        ax.set_xlabel(xlabels[k])
        ax.set_ylim(y_lo, y_hi)
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        for kind, y, text, s in rows:  # a guide only where the row has a marker
            if kind == "arm" and s.done and _metrics(s.report)[k] is not None:
                ax.axhline(y, zorder=0.5, gid="ref", **guide)
        for kind, y, text, s in rows:
            if kind == "head" and y < 0:
                ax.axhline(y, color="0.45", lw=C.LW["thin"], zorder=0.6, gid="ref")
    for kind, y, text, s in arm_rows:  # notes in the rows without markers
        if not s.done:
            for ax in axs:
                ax.annotate("training", xy=(0.5, y), xycoords=("axes fraction", "data"), ha="center", va="center",
                            fontsize=fs_note, color="k", bbox=dict(NOTE_BOX), zorder=3)
        elif _metrics(s.report)[2] is None:
            axs[2].annotate("fixed", xy=(0.5, y), xycoords=("axes fraction", "data"), ha="center", va="center",
                            fontsize=fs_note, color="k", bbox=dict(NOTE_BOX), zorder=3)
    ax0 = axs[0]
    ax0.yaxis.set_major_locator(FixedLocator([y for _, y, _, _ in arm_rows]))
    ax0.yaxis.set_major_formatter(mpl.ticker.FixedFormatter([text for _, _, text, _ in arm_rows]))
    ax0.yaxis.set_minor_locator(NullLocator())
    for lab in ax0.get_yticklabels():
        lab.set_multialignment("right")
    for ax in axs[1:]:
        ax.tick_params(labelleft=False)
    for ax in axs:
        ax.tick_params(axis="y", which="both", length=0)
    # group headers, aligned with the widest row label
    w_pt = max(C.text_width(line, "tick") for _, _, text, _ in arm_rows for line in text.split("\n")) * 72.0
    pad_pt = mpl.rcParams["ytick.major.pad"]
    for kind, y, text, s in rows:
        if kind == "head":
            ax0.annotate(text, xy=(0.0, y), xycoords=("axes fraction", "data"), xytext=(-(w_pt + pad_pt), 0),
                         textcoords="offset points", ha="left", va="center", fontsize=C.FS["title"],
                         fontweight=HEAD_WEIGHT, annotation_clip=False)
    C.finish_grid(fig, axs, handles=None, w_pad=0.6)
    if out_root is not None:
        p = write_table(states, Path(out_root) / "supp" / "inverse_table.tex")
        log(f"[inverse_figs] wrote {p}")
    return fig


def _tex_num(v, digits=2):
    if v is None:
        return "fixed"
    if v == 0:
        return "0"
    m, e = f"{v:.{digits - 1}e}".split("e")
    e = int(e)
    if -2 <= e <= 0:
        return f"{v:.{digits - 1 - e}f}" if e < 0 else f"{v:.{digits}g}"
    return rf"${m} \times 10^{{{e}}}$"


def prior_weight(state):
    """Weight w = reg/coef_scale^2 of the smoothness prior w sum_m n_m^2 a_m^2 in physical amplitudes."""
    inv = (state.report or {}).get("inverse") or {}
    reg = float(inv.get("reg", state.arm.prior))
    scale = float(inv.get("coef_scale") or 0.1)
    return reg / scale ** 2


def _tex_weight(w):
    """LaTeX text of a weight: '0', a power of ten, or two significant digits."""
    if w == 0:
        return "0"
    e = math.log10(w)
    return rf"$10^{{{int(round(e))}}}$" if abs(e - round(e)) < 1e-9 else f"{w:.2g}"


def write_table(states, path):
    """Write the LaTeX table of every arm: truth, data, IC map, start, prior weight, and errors (see _metrics)."""
    path = Path(path)
    lines = [r"% written by rtpinn/figs/inverse_figs.py (supp/inverse_summary); do not edit by hand",
             r"\begin{tabular}{lllll rrrr}", r"\hline",
             r"Truth & Data & IC map & Start & Prior & Amplitude error & Phase error [rad] & Thickness error & "
             r"False energy \\", r"\hline"]
    groups = A.by_truth(states)
    for t in A.TRUTHS:
        if not groups.get(t):
            continue
        for s in groups.get(t) or []:
            a = s.arm
            data = C.INV_DATA_LABELS[a.dkey].replace("[%]", r"[\%]")
            name, data = A.ILES_TABLE.get(a.id, (twin_name(t), data))
            head = (f"{name} & {data} & {'hard' if a.map == 'hard' else 'soft'} & {a.start} & "
                    f"{_tex_weight(prior_weight(s))}")
            if not s.done:
                lines.append(head + r" & \multicolumn{4}{c}{training} \\")
                continue
            m = _metrics(s.report)
            lines.append(head + " & " + " & ".join(_tex_num(v) for v in m) + r" \\")
        lines.append(r"\hline")
    lines.append(r"\multicolumn{9}{l}{Prior: coefficient of the smoothness prior $\sum_m\, n_m^2 a_m^2$ in the loss; "
                 r"0: no prior.} \\")
    notes = []
    if any(s.done and _metrics(s.report)[2] is None for s in states):
        notes.append(r"fixed: $\Delta$ held at its true value")
    if any(not s.done for s in states):
        notes.append("training: not finished")
    if notes:
        lines.append(r"\multicolumn{9}{l}{" + "; ".join(notes) + r".} \\")
    lines.append(r"\end{tabular}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def fig_inverse_summary(ctx):
    """Scorecard of every inverse training: amplitude, phase, and thickness errors, and false-mode energy."""
    C.use_style()
    return build_summary(A.load_reports(arms=A.ALL_ARMS, log=ctx.log), out_root=ctx.root, log=ctx.log)


# ---- registry ----
FIGURES = {
    "supp/inverse_spectra": fig_inverse_spectra,
    "supp/inverse_convergence": fig_inverse_convergence,
    "supp/inverse_data": fig_inverse_data,
    "supp/inverse_summary": fig_inverse_summary,
}
CACHES = {
    "supp/inverse_convergence": ["truth_fit_soft"],
    "supp/inverse_data": ["snapshots_lin05", "snapshots_nl05", "snapshots_mm"],
}
