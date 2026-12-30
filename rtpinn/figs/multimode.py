"""Growth and maps of the multi-mode layer, which starts with the modes n_m = 2, 3, 5, and 7.

The growth figure and the early maps end with the validated window of the marching solver, and the late maps show
iLES alone.
"""
from __future__ import annotations

import math

import numpy as np

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import offset_copy

from . import common as C

T_END = 15.0  # end of the validated window of the marching solver [solver units]
T_FIT = 7.5  # end of the growth-rate fits
GROW_MIN = 1.05  # smallest a/a0 at T_FIT of a growing mode (growth_test)
FIT_TOL = 0.10  # largest |gamma T_FIT - arccosh(a/a0)| / (gamma T_FIT) of a growing mode below GROW_MIN
RISE_DT = 1.0  # time before T_FIT over which such a mode must have risen
FWD = ("mm_soft", "mm_hard", "mm_chain")  # names in common.RUNS, in legend and row order
SINGLE = "lin05_hard"  # single mode with n_m = 4 and a_0 = 0.05
ILES_GRIDS = (280,)  # iLES grids of the growth figure and the early maps
FIELD_TIMES = (0.0, 5.0, 10.0, 15.0)
N_RANGE = (1.5, 7.5)  # mode numbers shown in the growth-rate panel
N_DISP = 31  # points of the dispersion curves
MS_RATE = 5.5  # marker size of the fitted rates [pt]
DODGE_PT = 3.0  # horizontal offset of the neural-solver (left) and iLES (right) markers [pt]
LABEL_GAP_PT = 2.0  # gap between a curve and its name [pt]
GAMMA_XS = (6.0, 6.4, 5.6, 4.2, 3.6, 7.0)  # mode numbers tried for the name of the gamma_m curve
SIGMA_XS = (4.5, 4.0, 5.0, 3.5, 5.5, 3.0, 6.0)  # mode numbers tried for the name of the sigma_m curve
# font sizes (keys of common.FS) of the mode titles and the curve names
MODE_TITLE_ROLE = "label"
NAME_ROLE = "label"
# opacity of the white ground behind the curve names
NAME_ALPHA = 0.7
# rotated row titles of the maps
ROW_TITLES = {"soft": "PINN,\nsoft IC", "hard": "PINN,\nhard IC", "chain": "PINN, hard IC,\nmarching"}
# times of the late maps
LATE_TIMES = (20.0, 30.0, 40.0, 50.0, 60.0, 70.0)
# iLES grids of the late maps, with a thicker interface at N_pts = 140
LATE_GRIDS = (140, 280, 560, 1120)


# ---- data ----
def forward_cases():
    """The multi-mode neural-solver cases: soft IC, hard IC, and time marching."""
    return [C.load_case(n) for n in FWD]


def single_case():
    """The single-mode case of the growth-rate panel, None if it is missing."""
    try:
        return C.load_case(SINGLE)
    except FileNotFoundError:
        return None


def iles_mm(phys, log=print):
    """The multi-mode iLES cases on ILES_GRIDS with the standard interface thickness and CFL number."""
    out = []
    for c in C.iles_cases(phys, case="mm", grids=ILES_GRIDS):
        if c.variant:
            log(f"[multimode] iLES {c.name}: another interface thickness or CFL number; left out")
            continue
        out.append(c)
    return out


def amp_ratio(c, m, a0, t_end=T_END):
    """(t, a_m/a0) of case c up to t_end. a_m is the Fourier amplitude of mode m of the heavy-fluid column height."""
    t = np.asarray(c.d["t"], float)
    keep = t <= float(t_end) + 1e-9
    a = np.asarray(c.d["mode_amp"], float)[:, int(m)]
    return t[keep], a[keep] / float(a0)


def growth_test(t, r, gamma, t_fit=T_FIT):
    """True if the mode grows: r = a/a0 reaches GROW_MIN at t_fit, or r still rises there and gamma t_fit is within
    FIT_TOL of arccosh(r). The fit alone would turn a small hump into a growth rate."""
    if gamma is None:
        return False
    t, r = np.asarray(t, float), np.asarray(r, float)
    fin = np.isfinite(r)
    r_fit = float(np.interp(t_fit, t[fin], r[fin]))
    if r_fit >= GROW_MIN:
        return True
    rising = r_fit > float(np.interp(t_fit - RISE_DT, t[fin], r[fin]))
    expo = float(gamma) * float(t_fit)
    return rising and expo > 0.0 and abs(expo - math.acosh(max(r_fit, 1.0))) <= FIT_TOL * expo


def growth_rates(cases, single=None, iles=(), t_fit=T_FIT):
    """[{name, color, group, n, gamma}] for each mode number n of each case. gamma is fitted over t <= t_fit and is
    None for a mode that fails growth_test. group is a key of common.GROUP_MARKERS."""
    out = []
    groups = [(c, "pinn_mm") for c in cases] + ([(single, "single")] if single is not None else [])
    groups += [(c, "iles") for c in iles]
    for c, grp in groups:
        for n, a0 in C.initial_modes(c.phys):
            t, r = amp_ratio(c, n, a0, t_end=max(t_fit, T_END))
            g = C.fit_growth_rate(t, r * a0, a0, t_fit)
            out.append({"name": c.name, "color": c.color, "group": grp, "n": int(n),
                        "gamma": g if growth_test(t, r, g, t_fit) else None})
    return out


# ---- layout helpers ----
def _legend_ncol(fig, handles):
    """Largest number of columns with which the figure legend fits the figure width."""
    r = fig.canvas.get_renderer()
    for nc in range(len(handles), 0, -1):
        leg = fig.legend(handles=handles, ncol=nc, loc="upper center")
        w = leg.get_window_extent(r).width
        leg.remove()
        if w <= 0.98 * fig.bbox.width:
            return nc
    return 1


def _label_curve(ax, line, text, xs, side):
    """Name the rising curve `line` at the first free position of xs, on its upper left (side 'above') or lower
    right (side 'below'). Returns the text, None if every position is taken."""
    fig = ax.figure
    xd, yd = np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)
    g = LABEL_GAP_PT
    off, ha, va = ((-g, g), "right", "bottom") if side == "above" else ((g, -g), "left", "top")
    spots = [((float(xa), float(np.interp(xa, xd, yd))), "data", off, ha, va) for xa in xs
             if xd.min() <= xa <= xd.max()]
    if not spots:
        return None
    t = ax.annotate(text, xy=spots[0][0], xycoords="data", xytext=(0, 0), textcoords="offset points", ha=ha, va=va,
                    fontsize=C.FS[NAME_ROLE], color="k")
    k = fig.dpi / 72.0
    for sp in spots:
        if (C._try_spots(ax, t, [sp], backing="white", skip=(line,))
                and not C._line_hits(line, C.label_extent(t), 0.5 * k)):
            t.get_bbox_patch().set_alpha(NAME_ALPHA)
            return t
    t.remove()
    return None


def _doubling_ticks(ax, lim):
    """Ticks at the powers of two inside the limits of a log axis, if there are at least three."""
    lo, hi = sorted(float(v) for v in lim)
    ticks = [2.0 ** k for k in range(-10, 11) if lo * (1 - 1e-9) <= 2.0 ** k <= hi * (1 + 1e-9)]
    if len(ticks) < 3:
        return
    ax.yaxis.set_major_locator(mpl.ticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())


def _ref_color(axes):
    """One reference color for all panels: gray if a panel has black data, else black."""
    return C.REF_ON_BLACK if any(C.ref_color(ax) != "k" for ax in axes) else "k"


def _mm_layout(fig, grid, passes: int = 2):
    """Re-space the 2 x 3 axes `grid` so that each gap is only as wide as the labels beside it. The outer edges
    stay, the columns share the width, and the growth-rate panel (top right) takes the height left in its column."""
    A = np.asarray(grid, dtype=object)
    k = fig.dpi / 72.0
    fs = float(mpl.rcParams["font.size"])
    wp, hp = (float(fig._rt_pads[key]) * fs * k for key in ("w_pad", "h_pad"))
    W, H = fig.bbox.width, fig.bbox.height
    for _ in range(int(passes)):  # again, since the tick labels may change with the panel size
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        ext = {}
        for a in A.ravel():
            tb, bb = a.get_tightbbox(r), a.bbox
            ext[a] = (max(0.0, bb.x0 - tb.x0), max(0.0, tb.x1 - bb.x1), max(0.0, bb.y0 - tb.y0),
                      max(0.0, tb.y1 - bb.y1))
        x0, x1 = min(a.bbox.x0 for a in A[:, 0]), max(a.bbox.x1 for a in A[:, 2])
        y0, y1 = min(a.bbox.y0 for a in A[1, :]), max(a.bbox.y1 for a in A[0, :])
        cg = [max(ext[a][1] for a in A[:, j]) + max(ext[a][0] for a in A[:, j + 1]) + wp for j in range(2)]
        w = (x1 - x0 - sum(cg)) / 3.0
        if w <= 0:
            return
        xs = [x0, x0 + w + cg[0], x0 + 2.0 * w + cg[0] + cg[1]]
        g_blk = max(ext[A[0, j]][2] for j in (0, 1)) + max(ext[A[1, j]][3] for j in (0, 1)) + hp
        g_c = ext[A[0, 2]][2] + ext[A[1, 2]][3] + hp
        h = (y1 - y0 - g_blk) / 2.0
        h_c = y1 - y0 - g_c - h
        if min(h, h_c) <= 0:
            return
        boxes = {(0, 0): (y1 - h, h), (1, 0): (y0, h), (0, 1): (y1 - h, h), (1, 1): (y0, h), (0, 2): (y1 - h_c, h_c),
                 (1, 2): (y0, h)}
        for (i, j), (yb, hh) in boxes.items():
            a = A[i, j]
            new = [xs[j] / W, yb / H, w / W, hh / H]
            if np.abs(np.asarray(a.get_position().bounds) - np.asarray(new)).max() > 1e-6:
                a.set_position(new)
                a.set_in_layout(True)  # set_position takes the axes out of the layout


# row gap of the maps [in]
MAP_HSPACE = 0.14
# white kept at the canvas edges of the maps [in]
MAP_EDGE = 0.04
# gap between the outer labels and what they face [in]
MAP_LABEL_GAP = 0.05
# canvas resolution of the maps [dpi]: at the default, text measures larger than it prints
MAP_DPI = 600
# margins of the trial grid in _map_grid [in]
MAP_DEFAULTS = dict(left=0.8, right=0.82, top=0.3, bottom=0.45)


def _map_grid(nrows, ncols, phys, tau0, heads, row_titles):
    """common.map_grid with margins fitted to the headers, row titles, and color bar, measured on a trial grid
    without maps."""
    m = dict(MAP_DEFAULTS)
    fig, axs, cax = C.map_grid(nrows, ncols, phys, hspace=MAP_HSPACE, **m)
    fig.set_dpi(MAP_DPI)
    try:
        sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(*C.Y_LIM), cmap=C.Y_CMAP)
        cb = fig.colorbar(sm, cax=cax)
        cb.set_ticks(list(C.Y_TICKS))
        cb.set_label(C.LABELS["Y"])
        cb.ax.tick_params(labelsize=C.FS["tick"])
        out = C.column_headers(fig, axs, heads, tau0, row_titles=row_titles)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        d, W, H = fig.dpi, fig.bbox.width, fig.bbox.height
        lat = next(t for t in fig.texts if t.get_text() == C.LABELS["lateral"])
        hgt = next(t for t in fig.texts if t.get_text() == C.LABELS["height"])
        x_rows = min([t.get_window_extent(r).x0 for t in out["rows"]] + [a.get_tightbbox(r).x0 for a in axs[:, 0]])
        y_top = max([t.get_window_extent(r).y1 for t in out["headers"]] + [a.bbox.y1 for a in axs[0, :]]
                    + [cax.get_tightbbox(r).y1])
        y_ticks = min(a.get_tightbbox(r).y0 for a in axs[-1, :])
        slack = {"left": (x_rows - lat.get_window_extent(r).x1) / d - MAP_LABEL_GAP,
                 "right": (W - cax.get_tightbbox(r).x1) / d - MAP_EDGE,
                 "top": (H - y_top) / d - MAP_EDGE,
                 "bottom": (y_ticks - hgt.get_window_extent(r).y1) / d - MAP_LABEL_GAP}
    finally:
        plt.close(fig)
    m = {k: round(float(max(0.05, v - slack[k])), 3) for k, v in m.items()}
    fig, axs, cax = C.map_grid(nrows, ncols, phys, hspace=MAP_HSPACE, **m)
    fig.set_dpi(MAP_DPI)
    return fig, axs, cax


def _row_title(c):
    if c.kind == "iles":
        n = "".join(ch for ch in str(c.name).rsplit("N", 1)[-1] if ch.isdigit())
        return "iLES,\n" + rf"$N_\mathrm{{pts}} = {n}$"
    return ROW_TITLES.get(c.key, c.label)


# ---- growth ----
def build_mm_growth(cases, single=None, iles=(), log=print):
    """Amplitudes of the four modes against time, fitted growth rates against the mode number, and the mixing width.
    single: the single-mode case of the growth-rate panel, or None."""
    C.use_style()
    phys = cases[-1].phys
    tau0 = C.time_scale(phys)
    modes = dict(C.initial_modes(phys))
    t_hi = 1.005 * T_END / tau0

    fig = plt.figure(figsize=C.FIGSIZE["grid2x3"])
    gs = fig.add_gridspec(2, 3)
    ad = fig.add_subplot(gs[1, 0])
    aa = fig.add_subplot(gs[0, 0], sharex=ad, sharey=ad)
    ab = fig.add_subplot(gs[0, 1], sharex=ad, sharey=ad)
    ae = fig.add_subplot(gs[1, 1], sharex=ad, sharey=ad)
    ac = fig.add_subplot(gs[0, 2])
    af = fig.add_subplot(gs[1, 2])
    amp_ax = {2: aa, 3: ab, 5: ad, 7: ae}
    curves = list(iles) + list(cases)  # iLES underneath, the marching solver on top

    # mode amplitudes
    amp_vals = []
    for m, ax in amp_ax.items():
        for c in curves:
            t, r = amp_ratio(c, m, modes[m])
            if c.kind == "iles":
                ax.plot(t / tau0, r, color=c.color)
            else:
                C.plot_trusted(ax, c, t, r)
            amp_vals.append(r[np.isfinite(r) & (r > 0)])

    # mixing width
    for c in curves:
        s = C.comp_series(c.d, c.phys, t_end=T_END)
        if c.kind == "iles":
            af.plot(s["T"], s["h_n"], color=c.color)
        else:
            C.plot_trusted(af, c, s["t"], s["h_n"])

    # fitted growth rates
    rates = growth_rates(cases, single, iles)
    omitted = [f"{r['name']} n = {r['n']}" for r in rates if r["gamma"] is None]
    if omitted:
        log("[mm_growth] modes without a growth rate: " + ", ".join(omitted))
    marker = C.GROUP_MARKERS
    dodge = {"pinn_mm": -DODGE_PT if iles else 0.0, "single": 0.0, "iles": DODGE_PT}
    for r in rates:
        if r["gamma"] is None:
            continue
        tr = offset_copy(ac.transData, fig=fig, x=dodge[r["group"]], y=0.0, units="points")
        ac.plot([r["n"]], [r["gamma"] * tau0], ls="none", marker=marker[r["group"]], ms=MS_RATE, color=r["color"],
                mfc=r["color"], mec=r["color"], transform=tr, zorder=4)

    # references in one color for the whole figure
    ref = _ref_color([aa, ab, ad, ae, ac, af])
    for m, ax in amp_ax.items():
        t_lin = min(T_END, C.linear_end(phys, m, modes[m]))
        tt = np.linspace(0.0, t_lin, 200)
        th = np.cosh(C.gamma_m(phys, m) * tt)
        ax.plot(tt / tau0, th, color=ref, ls=C.LS["theory"], lw=C.LW["ref"], gid="ref", zorder=6)
        amp_vals.append(th)
    nn = np.linspace(N_RANGE[0], N_RANGE[1], N_DISP)
    g_th = np.array([C.gamma_m(phys, n) for n in nn]) * tau0
    s_th = np.array([C.sigma_m(phys, n) for n in nn]) * tau0
    g_line = ac.plot(nn, g_th, color=ref, ls=C.LS["theory"], lw=C.LW["ref"], gid="ref", zorder=2.5)[0]
    s_line = ac.plot(nn, s_th, color=ref, ls=C.LS["sharp"], lw=C.LW["ref"], gid="ref", zorder=2.5)[0]

    # axis limits
    for ax in (ad, af):
        ax.set_xlim(0.0, t_hi)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    v = np.concatenate([np.ravel(a) for a in amp_vals if np.size(a)])
    ylim_amp = (float(v.min()) / 1.15, float(v.max()) * 1.1)
    ad.set_yscale("log")
    ad.set_ylim(*ylim_amp)
    C.P._log_ticks(ad, "y")
    _doubling_ticks(ad, ylim_amp)
    C.auto_lim(af)
    fitted = [r["gamma"] * tau0 for r in rates if r["gamma"] is not None]
    vals = [float(g_th.min()), float(s_th.min()), float(g_th.max()), float(s_th.max())] + fitted
    pad = 0.05 * (max(vals) - min(vals))
    ylim_rate = (max(0.0, min(vals) - pad), max(vals) + pad)
    ac.set_xlim(*N_RANGE)
    ac.set_ylim(*ylim_rate)
    ac.set_xticks(range(int(math.ceil(N_RANGE[0])), int(N_RANGE[1]) + 1))

    # window edges of the marching solver (the label is added on the final layout)
    chain = next((c for c in cases if c.windows), None)
    for ax in (aa, ab, ad, ae, af):
        if chain is not None:
            C.mark_windows(ax, chain.windows, tau0, T_END)

    # axis labels and mode titles
    for ax in (aa, ab):
        ax.tick_params(labelbottom=False)
    for ax in (ab, ae):
        ax.tick_params(labelleft=False)
    for ax in (ad, ae, af):
        ax.set_xlabel(C.LABELS["time"])
    for ax in (aa, ad):
        ax.set_ylabel(C.LABELS["am"])
    ac.set_xlabel(C.LABELS["mode_no"])
    ac.set_ylabel(C.LABELS["gamma"])
    af.set_ylabel(C.LABELS["h"])
    for m, ax in amp_ax.items():
        C.panel_title(ax, rf"$n_m = {m}$").set_fontsize(C.FS[MODE_TITLE_ROLE])

    # figure legend: the cases and the linear theory
    handles = [C.sample(c.label, c.color) for c in cases]
    handles += [C.sample(c.label, c.color) for c in iles]
    handles.append(C.sample(r"$\cosh(\gamma_m\, t)$", ref, ls=C.LS["theory"], lw=C.LW["ref"]))
    grid = [[aa, ab, ac], [ad, ae, af]]
    C.finish_grid(fig, grid, handles=handles, ncol=_legend_ncol(fig, handles))
    # the definition in the label of h needs a second pass; without _rt_rect, no later step restores the tight layout
    _mm_layout(fig, grid)
    C.def_label(af, "h")
    _mm_layout(fig, grid)
    fig._rt_rect = None

    # names of the window edges and the two theory curves, placed on the final layout
    if chain is not None:
        inner = [e for e in chain.windows if 0.0 < e < T_END - 1e-9]
        if inner:
            C.vline_label(af, inner[0] / tau0, "window")
    _label_curve(ac, g_line, r"$\gamma_m$", GAMMA_XS, "below")
    _label_curve(ac, s_line, r"$\sigma_m$", SIGMA_XS, "above")
    return fig


def fig_mm_growth(ctx):
    """Mode amplitudes, growth rates, and mixing width of the multi-mode layer at early times."""
    C.use_style()
    cases = forward_cases()
    iles = iles_mm(cases[-1].phys, log=ctx.log)
    if not iles:
        ctx.log("[mm_growth] no multi-mode iLES: drawn without it")
    return build_mm_growth(cases, single_case(), iles, log=ctx.log)


# ---- maps ----
def build_mm_fields(cases, times, grids=None, log=print):
    """Maps of Y_h, one row per case and one column per time. An iLES without a field at one of the times is left out.
    grids: iLES grids that may be loaded."""
    rows = []
    for c in cases:
        snaps = [C.snapshot(c, "Y", t, grids) for t in times]
        miss = [float(t) for t, s in zip(times, snaps) if s is None]
        if miss:
            if c.kind == "iles":
                log(f"[mm_fields] {c.name}: no Y_h dump at t = {', '.join(f'{t:g}' for t in miss)}; row left out")
                continue
            raise C.NeedsData(f"Y_h snapshots of {c.name} at t = {', '.join(f'{t:g}' for t in miss)}")
        rows.append((c, snaps))
    if not rows:
        raise C.NeedsData("Y_h dumps of the multi-mode iLES")
    phys = cases[0].phys
    tau0 = C.time_scale(phys)
    titles = [_row_title(c) for c, _ in rows]
    fig, axs, cax = _map_grid(len(rows), len(times), phys, tau0, times, titles)
    mesh = None
    for i, (c, snaps) in enumerate(rows):
        for j, (x, y, F) in enumerate(snaps):
            mesh = C.draw_map(axs[i, j], x, y, F, cmap=C.Y_CMAP, vmin=C.Y_LIM[0], vmax=C.Y_LIM[1])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_ticks(list(C.Y_TICKS))
    cb.set_label(C.LABELS["Y"])
    cb.ax.tick_params(labelsize=C.FS["tick"])
    C.column_headers(fig, axs, times, tau0, row_titles=titles)
    return fig


def fig_mm_fields(ctx):
    """Maps of the heavy-fluid mass fraction of the multi-mode layer at early times, iLES against neural solvers."""
    C.use_style()
    cases = forward_cases()
    iles = iles_mm(cases[-1].phys, log=ctx.log)
    if not iles:
        ctx.log("[mm_fields] no multi-mode iLES: drawn without it")
    cases = [C.on_iles_grid(c, FIELD_TIMES, log=ctx.log) for c in cases]
    return build_mm_fields(iles + cases, FIELD_TIMES, log=ctx.log)


def fig_mm_fields_late(ctx):
    """Maps of the heavy-fluid mass fraction of the multi-mode iLES at late times, one row per grid."""
    C.use_style()
    phys = C.load_config(C.RUNS["mm_chain"]).physics
    return build_mm_fields(C.require_iles(phys, "mm", LATE_GRIDS), LATE_TIMES, grids=LATE_GRIDS, log=ctx.log)


FIGURES = {"main/mm_growth": fig_mm_growth, "supp/mm_fields": fig_mm_fields, "supp/mm_fields_late": fig_mm_fields_late}
