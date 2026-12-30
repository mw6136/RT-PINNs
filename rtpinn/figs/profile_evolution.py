"""Profiles averaged over y at successive instants, one figure each for four neural solvers, the iLES, and a comparison.

The residual r = 1 + d_x p_bar / (rho_bar g) is zero in hydrostatic balance. At t > 0, it is the dynamic part of the
mean momentum balance. The figures of a single solver share the panel layout, so that they compare side by side.
"""
from __future__ import annotations

import functools
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.legend_handler import HandlerTuple

from . import common as C

# ---- settings ----
FIGSIZE = C.FIGSIZE["grid2x3"]  # [in]
SINGLE_TIMES = tuple(float(v) for v in np.arange(0.0, 100.0 + 1e-9, 10.0))
CHAIN_T_OK = float(C.TRUST[Path(C.RUNS["chain"]).name][0])
# marching solver, up to the end of the validated window
CHAIN_TIMES = tuple(float(v) for v in np.arange(0.0, CHAIN_T_OK + 1e-9, 2.5))
MM_TIMES = tuple(float(v) for v in np.arange(0.0, 15.0 + 1e-9, 2.5))  # multi-mode solver, validated up to t = 15
MEMBERS = {
    # figure: (key of common.RUNS, instants)
    "baseline": ("baseline", SINGLE_TIMES),
    "soft": ("soft", SINGLE_TIMES),
    "marching": ("chain", CHAIN_TIMES),
    "multimode": ("mm_chain", MM_TIMES),
}
# height window of a solver whose profiles change only in a narrow layer
MEMBER_XLIM = {"multimode": (3.0, 5.4)}
# tick step of the height axis, for the full height and for a window of MEMBER_XLIM
XTICK = {"full": 2.0, "window": 0.5}
ILES_N = 280
LW_CURVE = 1.0  # time curves [pt]
# segments of the legend sample of the iLES color ramp
RAMP_SAMPLE_N = 4
# quantities of the six panels
PANELS = ("bar", "Theta", "rho", "dp", "resid", "ke")
# the same for the comparison, with the residual last, where the right twin axis has room
CMP_PANELS = ("bar", "Theta", "rho", "dp", "u", "resid")
# white halo that sets the curves of the neural solvers apart from the iLES ramp [pt]
HALO_LW = 1.5
# y limits shared by all figures
SHARED_YLIM = {"bar": (-0.02, 1.02), "Theta": (-0.02, 1.02), "rho": (0.75, 3.05)}
YTICK = {"bar": 0.2, "Theta": 0.2, "rho": 0.5}
# (top, tick step) of the Theta axis for a solver whose Theta stays below half the shared limit
THETA_TIGHT = ((0.25, 0.05), (0.3, 0.1), (0.4, 0.1), (0.5, 0.1))
THETA_TIGHT_LO = -0.02
# depth of a log axis below the largest value [decades], which cuts the plunge to zero at a no-slip wall
F_DECADES = {"ke": 10.0, "u": 5.0}
DP_LABEL = r"Pressure $\overline{p} - \overline{p}_0$ [-]"
KE_LABEL = r"Kinetic energy $\overline{\rho|\mathbf{u}|^2}/2$ [-]"
EXACT_LABEL = r"exact, $t = 0$"
# locations for the legend of the exact state, in order of preference
EXACT_PREFER = ("upper right", "upper left", "lower right", "lower left", "upper center", "lower center",
                "center right", "center left", "center")
# tallest and deepest header, which set the height of the header strip
WORST_HEADERS = (C.SOLVER_LABELS["chain"] + r"; multi-mode, $n_m = 2, 3, 5, 7$, $a_m = 0.08, 0.06, 0.05, 0.04$",
                 C.iles_label(ILES_N))
# gap between the top of the canvas and the tallest header [pt]
HEADER_EDGE_PT = 0.5
# color bar width, gap to the grid, and right margin [in]
CBAR_W, CBAR_PAD, EDGE = 0.10, 0.10, 0.04
# tight_layout pad [font sizes]
LAYOUT_PAD = 0.5
LAYOUT_PADS = dict(pad=LAYOUT_PAD, w_pad=LAYOUT_PAD, h_pad=LAYOUT_PAD)
# widest y tick label of each column
WORST_TICKS = ("−0.0015", "−0.5", r"$10^{-10}$")
# widest tick label of the color bar
WORST_CBAR = "5.64"
# comparison of the iLES with the neural solvers
CMP_PINN = ("baseline", "soft", "hard")
CMP_T, CMP_T_LATE = 20.0, 100.0
CMP_LATE = ("baseline", "soft")  # also drawn at the last instant
LS_LATE = C.LS["iles"]  # dash-dot


# ---- data ----
_EXACT = {}


def _exact(phys, n_pts=560):
    """common.exact_record on the grid n_pts, computed once per interface and grid."""
    key = (tuple(tuple(float(v) for v in m) for m in phys.modes), float(phys.delta), phys.Lx, phys.Ly, phys.gx,
           phys.mw_h, phys.mw_l, phys.ic_pressure, int(n_pts))
    if key not in _EXACT:
        _EXACT[key] = C.exact_record(phys, n_pts=int(n_pts))
    return _EXACT[key]


def _exact_on(c):
    """Exact initial state on the grid of the case, so that both are differenced alike."""
    return _exact(c.phys, len(np.asarray(c.d["y"])))


def _exact_profiles(exact, phys):
    """Profiles {x, bar, Theta, rho, dp, resid} of the exact initial state, as in _profiles."""
    xe, _, pe, _, _ = exact
    xe = np.asarray(xe, float)
    bar, th = C.comp_profiles(pe)
    rho, p = np.asarray(pe["rho_bar"], float), np.asarray(pe["p_bar"], float)
    return {"x": xe, "bar": np.asarray(bar, float), "Theta": np.asarray(th, float), "rho": rho,
            "dp": np.zeros_like(xe), "resid": C.hydro_residual(xe, p, rho, phys.gx)}


def _trusted(c, times, log=print):
    """The instants up to the validated time t_ok of the case."""
    kept = [float(t) for t in times if float(t) <= c.t_ok + 1e-9]
    if len(kept) < len(times):
        log(f"[profile_evolution] {c.name}: instants beyond the validated range t <= {c.t_ok:g} left out")
    return kept


def _instants(c, times, log=print):
    """The instants that the case has reached and that are validated.
    An iLES may end early at wall contact. A neural solver that misses an instant raises NeedsData."""
    t_end = c.t_end if c.t_end is not None else -np.inf
    beyond = [float(t) for t in times if float(t) > t_end + 1e-9]
    if beyond and c.kind == "iles":
        times = [t for t in times if float(t) <= t_end + 1e-9]
        log(f"[profile_evolution] {c.name}: instants after the last sample at t = {t_end:g} left out")
    elif beyond:
        raise C.NeedsData(f"profiles of {c.name} at t = {', '.join(f'{t:g}' for t in beyond)} (the solution ends at "
                          f"t = {t_end:g})")
    return _trusted(c, times, log)


def _profiles(c, times, exact):
    """One dict {t, x, bar, Theta, rho, dp, resid, ke} of profiles per instant.
    bar = overline{Y_h}, Theta = 4 overline{Y_h Y_l}, and dp is the mean pressure minus the exact initial one."""
    d, phys = c.d, c.phys
    need = [k for k in ("t", "x", "Ybar", "YYbar", "rho_bar", "p_bar", "ke_bar") if k not in d]
    if need:
        raise C.NeedsData(f"{', '.join(need)} in the series of {c.name}")
    x = np.asarray(d["x"], float)
    xe, _, pe, _, _ = exact
    xe, pe0 = np.asarray(xe, float), np.asarray(pe["p_bar"], float)
    p0 = pe0 if xe.shape == x.shape and np.allclose(xe, x, rtol=0.0, atol=1e-12) else np.interp(x, xe, pe0)
    rows, miss = [], []
    for t in times:
        i = C.snapshot_index(d, t, key="t")
        if i is None:
            miss.append(float(t))
            continue
        bar, th = C.comp_profiles(d, i=i)
        rho, p = np.asarray(d["rho_bar"][i], float), np.asarray(d["p_bar"][i], float)
        rows.append({"t": float(t), "x": x, "bar": np.asarray(bar, float), "Theta": np.asarray(th, float),
                     "rho": rho, "dp": p - p0, "resid": C.hydro_residual(x, p, rho, phys.gx),
                     "ke": np.asarray(d["ke_bar"][i], float)})
    if miss:
        raise C.NeedsData(f"profiles of {c.name} at t = {', '.join(f'{t:g}' for t in miss)}")
    return rows


def _positive(v):
    """v with NaN in place of values up to common.LOG_CUT, for a log axis."""
    v = np.asarray(v, float)
    return np.where(v > C.LOG_CUT, v, np.nan)


def _in_window(x, v, xlim):
    """v with NaN outside the height window xlim (None keeps all values)."""
    v = np.asarray(v, float)
    if xlim is None:
        return v
    x = np.asarray(x, float)
    return np.where((x >= xlim[0] - 1e-12) & (x <= xlim[1] + 1e-12), v, np.nan)


# ---- colors ----
def _ramp_handle(colors, n=RAMP_SAMPLE_N, lw=LW_CURVE):
    """Legend handle of a color ramp, a tuple of n line samples from the first to the last color."""
    idx = sorted({int(round(v)) for v in np.linspace(0, len(colors) - 1, max(1, int(n)))})
    return tuple(C.sample("", color=colors[i], lw=lw) for i in idx)


def _legend_kw(labels):
    """legend_kw of finish_grid that draws a tuple of handles side by side as one sample."""
    return {"labels": list(labels), "handler_map": {tuple: HandlerTuple(ndivide=None, pad=0.0)}}


def _tfmt(v):
    """Tick label of the color bar, t/tau_0 with two decimals."""
    return "0" if abs(v) < 5e-3 else f"{v:.2f}"


# ---- layout ----
def _grid():
    """2 x 3 panels with a shared height axis."""
    return plt.subplots(2, 3, figsize=FIGSIZE, sharex=True)


def _labels(axs, f_label=KE_LABEL, order=PANELS):
    """Axis labels of the six panels with the quantities `order`."""
    A = np.asarray(axs, dtype=object)
    text = {"bar": C.LABELS["Xbar"], "Theta": C.LABELS_DEF.get("Theta", C.LABELS["Theta"]), "rho": C.LABELS["rho_bar"],
            "dp": DP_LABEL, "resid": C.LABELS_DEF.get("resid_n", C.LABELS["resid_n"]), "ke": f_label, "u": f_label}
    for ax, k in zip(A.ravel(), order):
        ax.set_ylabel(text[k])
    for ax in A[-1, :]:
        ax.set_xlabel(C.LABELS["height"])


def _axes_of(axs, order=PANELS):
    """{quantity: axes} of the six panels."""
    return dict(zip(order, np.asarray(axs, dtype=object).ravel()))


def _colorbar(fig, axs, colors, T, reserve=True):
    """Discrete color bar right of the grid with one band per instant, labeled with the plotted times T.
    reserve=True narrows the panels to make room for it."""
    n = len(colors)
    cax = fig.add_axes([0.9, 0.1, 0.02, 0.8])  # provisional, _sync positions it
    sm = ScalarMappable(norm=BoundaryNorm(np.arange(n + 1) - 0.5, n), cmap=ListedColormap(list(colors)))
    cb = fig.colorbar(sm, cax=cax, ticks=np.arange(n), spacing="uniform")
    cb.set_ticklabels([_tfmt(v) for v in T])
    cb.set_label(C.LABELS["time"], fontsize=C.FS["label"])
    cb.ax.tick_params(labelsize=C.FS["tick"])
    cb.ax.minorticks_off()
    fig._rt_cax = cax
    if reserve:
        _reserve_strip(fig, axs)
    else:
        _sync(fig, axs)
    return cb


def _reserve_strip(fig, axs):
    """Narrow the tight-layout rectangle until the color bar and its labels fit right of the grid."""
    cax = fig._rt_cax
    W = fig.get_size_inches()[0]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    decor = max(0.0, (cax.get_tightbbox(r).x1 - cax.bbox.x1) / fig.dpi)
    strip = CBAR_PAD + CBAR_W + decor + EDGE
    for _ in range(2):
        x0, y0, _x1, top = fig._rt_rect
        fig._rt_rect = (x0, y0, 1.0 - strip / W, top)
        C.relayout(fig)
        _sync(fig, axs)
        fig.canvas.draw()
        spare = W - cax.get_tightbbox(r).x1 / fig.dpi - EDGE  # white beyond the label of the bar [in]
        if abs(spare) < 0.01:
            break
        strip = max(strip - spare, CBAR_W)


def _sync(fig, axs):
    """Move the color bar, the legend above the grid, and the header to the current place of the panels."""
    A = np.asarray(axs, dtype=object)
    W = fig.get_size_inches()[0]
    x_left = min(a.get_position().x0 for a in A[:, 0])
    x_right = max(a.get_position().x1 for a in A[:, -1])
    cax = getattr(fig, "_rt_cax", None)
    if cax is not None:
        rows = A[: getattr(fig, "_rt_cbar_rows", A.shape[0])]  # both rows, or only the upper one
        y0 = min(a.get_position().y0 for a in rows[-1, :])
        y1 = max(a.get_position().y1 for a in A[0, :])
        cax.set_position([x_right + CBAR_PAD / W, y0, CBAR_W / W, y1 - y0])
    leg = getattr(fig, "_rt_top_legend", None)
    if leg is not None:
        # keep the frame line inside the canvas
        lw = float(leg.get_frame().get_linewidth()) if leg.get_frame_on() else 0.0
        y_top = 1.0 - (0.5 * lw + C.LEGEND_EDGE_PT) / 72.0 / fig.get_size_inches()[1]
        leg.set_bbox_to_anchor((0.5 * (x_left + x_right), y_top), transform=fig.transFigure)
    hdr = getattr(fig, "_rt_header", None)
    if hdr is not None:
        hdr.set_position((x_left, 1.0 - fig._rt_header_base / 72.0 / fig.get_size_inches()[1]))


def _top_strip(fig, axs, leg, header=None):
    """Center the figure legend above the grid, and write the header at the top left."""
    if leg is not None:
        leg.set_loc("upper center")
        fig._rt_top_legend = leg
    if header:
        fig._rt_header = fig.text(0.0, 1.0, header, ha="left", va="baseline", fontsize=C.FS["title"])
    _sync(fig, axs)


def _header_metrics(fig, texts):
    """Largest (ascent, descent) of the texts above and below the baseline at the header size [pt]."""
    r = fig.canvas.get_renderer()
    mid = 0.5 * fig.bbox.height
    asc, desc = 0.0, 0.0
    for s in texts:
        t = fig.text(0.0, 0.5, s, fontsize=C.FS["title"], va="baseline")
        try:
            bb = t.get_window_extent(r)
        finally:
            t.remove()
        asc, desc = max(asc, (bb.y1 - mid) * 72.0 / fig.dpi), max(desc, (mid - bb.y0) * 72.0 / fig.dpi)
    return asc, desc


def _reserve_header(fig, axs, depth_pt):
    """Lower the top of the tight-layout rectangle for a header strip of depth_pt."""
    gap = max(0.0, C.LEGEND_GAP_PT - LAYOUT_PAD * mpl.rcParams["font.size"])
    x0, b0, x1, _top = fig._rt_rect
    fig._rt_rect = (x0, b0, x1, 1.0 - (depth_pt + gap) / 72.0 / fig.get_size_inches()[1])
    C.relayout(fig)
    _sync(fig, axs)


@functools.lru_cache(maxsize=None)
def _family():
    """Layout shared by the figures of a single solver, {'rects': panels, 'base': depth of the header baseline [pt]}.
    It comes from a template with the widest labels of all these figures."""
    fig, axs = _grid()
    try:
        A = axs.ravel()
        _labels(axs)
        for i, ax in enumerate(A):
            ax.set_xlim(0.0, 8.8)
            ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(XTICK["full"]))
            ax.set_ylim(0.0, 1.0)
            ax.yaxis.set_major_locator(mpl.ticker.FixedLocator([0.2, 0.8]))
            ax.yaxis.set_major_formatter(mpl.ticker.FixedFormatter([WORST_TICKS[i % 3]] * 2))
        C.finish_grid(fig, axs, None, **LAYOUT_PADS)  # adds the panel letters
        asc, desc = _header_metrics(fig, WORST_HEADERS)
        fig._rt_header_base = HEADER_EDGE_PT + asc
        _reserve_header(fig, axs, fig._rt_header_base + desc)
        n = len(SINGLE_TIMES)
        cb = _colorbar(fig, axs, C.time_colors(n), np.zeros(n), reserve=False)
        cb.set_ticklabels([WORST_CBAR] * n)
        _reserve_strip(fig, axs)
        return {"rects": [tuple(float(v) for v in ax.get_position().bounds) for ax in A],
                "base": float(fig._rt_header_base)}
    finally:
        plt.close(fig)


def _family_rects():
    return _family()["rects"]


def _family_header_base():
    return _family()["base"]


def _apply_family(fig, axs):
    """Set the shared panel rectangles and header baseline. Without _rt_rect, no later relayout moves the panels."""
    for ax, r in zip(np.asarray(axs, dtype=object).ravel(), _family_rects()):
        ax.set_position(r)
    fig._rt_rect = None
    fig._rt_header_base = _family_header_base()


def _header(c):
    """Name of the solver, with the mode numbers and amplitudes of a multi-mode interface."""
    if len(C.initial_modes(c.phys)) > 1:
        return f"{c.label}; multi-mode, {', '.join(C.box_lines(c.phys, keys=('nm', 'a'), notes=())[0])}"
    return c.label


def _box_params(phys):
    """(params, notes) of the parameter box. The mode lists of a multi-mode interface are in the header instead."""
    if len(C.initial_modes(phys)) == 1:
        return C.box_lines(phys, keys=("nm", "a", "At"), notes=())
    return C.box_lines(phys, keys=("At",), notes=())


def _place_exact(axs):
    """Put the legend of the exact state at the first free location, panel by panel, else in the margin."""
    for ax in axs.ravel():
        if C.legend(ax, [C.exact_sample(EXACT_LABEL)], prefer=EXACT_PREFER, fallback=None)[0] is not None:
            return
    C.legend(axs[0, -1], [C.exact_sample(EXACT_LABEL)], prefer=())


def _style_axes(axs, phys, ke_arrays, f_label=KE_LABEL, f_decades=F_DECADES["ke"], xlim=None, order=PANELS):
    """Labels, limits, and ticks of the six panels.
    ke_arrays holds the curves of the log panel, shown down to f_decades below the largest value."""
    A = np.asarray(axs, dtype=object).ravel()
    P = _axes_of(axs, order)
    _labels(axs, f_label, order)
    A[0].set_xlim(*((0.0, phys.Lx) if xlim is None else xlim))
    A[0].xaxis.set_major_locator(mpl.ticker.MultipleLocator(XTICK["full" if xlim is None else "window"]))
    for k in PANELS[:3]:
        P[k].set_ylim(*SHARED_YLIM[k])
        P[k].yaxis.set_major_locator(mpl.ticker.MultipleLocator(YTICK[k]))
    C.auto_lim(P["dp"], pad=0.06)
    P["resid"].set_ylim(*C.RESID_LIM)
    P["resid"].yaxis.set_major_locator(mpl.ticker.FixedLocator(list(C.RESID_TICKS)))
    ke_arrays = [a for a in ke_arrays if np.isfinite(a).any()]
    if ke_arrays:
        floor = max(float(np.nanmax(a)) for a in ke_arrays) * 10.0 ** (-float(f_decades))
        arrays = [np.where(np.asarray(a, float) >= floor, a, np.nan) for a in ke_arrays]
        C.set_log_lim(P["u" if "u" in P else "ke"], arrays, axis="y", max_labels=5)


def _tighten_theta(ax, rows, exact_rows=(), xlim=None):
    """Shorten the Theta axis to a range of THETA_TIGHT if all values stay below half the shared limit."""
    v = np.concatenate([np.ravel(_in_window(r["x"], r["Theta"], xlim)) for r in list(rows) + list(exact_rows)])
    v = v[np.isfinite(v)]
    if not v.size or float(v.max()) >= 0.5 * SHARED_YLIM["Theta"][1]:
        return
    top, step = next(((t, s) for t, s in THETA_TIGHT if t >= 1.1 * float(v.max())), THETA_TIGHT[-1])
    ax.set_ylim(THETA_TIGHT_LO * top, top)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(step))


def _draw_exact(axs, ex, order=PANELS):
    """Draw the exact initial state on top in all panels except that of the velocity or energy."""
    P = _axes_of(axs, order)
    kw = C.exact_kw()
    for k in PANELS[:5]:
        P[k].plot(ex["x"], ex[k], **kw)


# ---- one solver ----
def build_profile_evolution(c, times, xlim=None, log=print):
    """Profiles of case c at the given instants, colored by time, with the exact initial state on top.
    xlim is a window of the height axis (None for the full height)."""
    phys = c.phys
    ts = C.time_scale(phys)
    kept = _instants(c, times, log)
    if len(kept) < 2:
        raise C.NeedsData(f"two validated instants of {c.name} (t_ok = {c.t_ok:g})")
    exact = _exact_on(c)
    rows = _profiles(c, kept, exact)
    T = np.array([r["t"] for r in rows]) / ts
    colors = C.time_colors(len(rows))
    ex = _exact_profiles(exact, phys)
    fig, axs = _grid()
    A = axs.ravel()
    ke_arrays = []
    for r, col in zip(rows, colors):
        for ax, k in zip(A[:5], PANELS[:5]):
            ax.plot(r["x"], r[k], color=col, lw=LW_CURVE, zorder=2)
        v = _positive(r["ke"])
        if np.isfinite(v).any():  # zero at t = 0 of the iLES and of a hard IC
            A[5].plot(r["x"], v, color=col, lw=LW_CURVE, zorder=2)
            ke_arrays.append(_in_window(r["x"], v, xlim))
    _draw_exact(axs, ex)
    _style_axes(axs, phys, ke_arrays, xlim=xlim)
    _tighten_theta(A[1], rows, [ex], xlim)
    if c.kind == "iles":  # the iLES residual exceeds common.RESID_LIM
        resid_lim, ticks = C.resid_twin_lim([_in_window(r["x"], r["resid"], xlim) for r in rows])
        A[4].set_ylim(*resid_lim)
        A[4].yaxis.set_major_locator(mpl.ticker.FixedLocator(list(ticks)))
    C.finish_grid(fig, axs, None, **LAYOUT_PADS)  # adds the panel letters
    _apply_family(fig, axs)
    _colorbar(fig, axs, colors, T, reserve=False)
    _top_strip(fig, axs, None, _header(c))
    C.def_label(A[1], "Theta")  # with the definition if it fits
    C.def_label(A[4], "resid_n")
    C.box_somewhere(axs.ravel(), *_box_params(phys))
    _place_exact(axs)
    return fig


def _member(ctx, name):
    """Figure of a neural solver of MEMBERS."""
    C.use_style()
    run, times = MEMBERS[name]
    return build_profile_evolution(C.load_case(run), times, xlim=MEMBER_XLIM.get(name), log=ctx.log)


def fig_profile_evolution_baseline(ctx):
    """Mean profiles of the baseline solver at successive instants."""
    return _member(ctx, "baseline")


def fig_profile_evolution_soft(ctx):
    """Mean profiles of the soft-IC solver at successive instants."""
    return _member(ctx, "soft")


def fig_profile_evolution_marching(ctx):
    """Mean profiles of the marching solver at successive instants."""
    return _member(ctx, "marching")


def fig_profile_evolution_multimode(ctx):
    """Mean profiles of the multi-mode layer at successive instants, from the marching solver."""
    return _member(ctx, "multimode")


def _single_phys():
    """Physics of the single mode, the same for the neural solvers and the iLES."""
    return C.load_config(C.RUNS["baseline"]).physics


def fig_profile_evolution_iles(ctx):
    """Mean profiles of the iLES at successive instants."""
    C.use_style()
    phys = _single_phys()
    c = C.require_iles(phys, "single", grids=(ILES_N,))[0]
    return build_profile_evolution(c, SINGLE_TIMES, log=ctx.log)


# ---- comparison ----
def _row_major(handles, ncol):
    """Reorder handles meant row by row, since matplotlib fills a legend column by column."""
    rows = [handles[i:i + ncol] for i in range(0, len(handles), ncol)]
    return [row[j] for j in range(ncol) for row in rows if j < len(row)]


def _cmp_entries(solvers, others):
    """(handles, labels, ncol) of a legend with the solvers on the first row and the other entries on the second."""
    ncol = max(len(solvers), len(others))
    entries = solvers + [(C.sample("", color="none", ls="none"), "") for _ in range(ncol - len(solvers))] + others
    entries = _row_major(entries, ncol)
    return [h for h, _ in entries], [s for _, s in entries], ncol


def _iles_velocity(c, t):
    """(x, |u|_rms/U_0) of an iLES at time t, None without a field dump."""
    su, sv = C.snapshot(c, "u", t), C.snapshot(c, "v", t)
    if su is None or sv is None:
        return None
    u, v = np.asarray(su[2], float), np.asarray(sv[2], float)
    return np.asarray(su[0], float), np.sqrt(np.mean(u * u + v * v, axis=1)) / C.scales(c.phys)[2]


def build_profile_comparison(iles, cases, log=print):
    """Profiles of the iLES as a color ramp in time, below the neural solvers at CMP_T and at the last instant."""
    phys = iles.phys
    ts = C.time_scale(phys)
    exact = _exact_on(iles)
    times = _instants(iles, SINGLE_TIMES, log)
    if len(times) < 2:
        raise C.NeedsData(f"two instants of {iles.name}")
    t_late = min(CMP_T_LATE, times[-1])  # the iLES may end before CMP_T_LATE
    rows = _profiles(iles, times, exact)
    T = np.array([r["t"] for r in rows]) / ts
    ramp = C.time_colors(len(rows))
    ex = _exact_profiles(exact, phys)
    fig, axs = _grid()
    P = _axes_of(axs, CMP_PANELS)
    # the iLES residual exceeds the axis of the neural solvers and has a right twin axis
    twin_lim, twin_ticks = C.resid_twin_lim([r["resid"] for r in rows])
    tw = C.resid_twin(P["resid"], lim=twin_lim, ticks=twin_ticks)
    hosts = {k: P[k] for k in PANELS[:4]}
    hosts["resid"] = tw
    u_arrays, u_missing = [], []
    for r, col in zip(rows, ramp):
        for k, ax in hosts.items():
            ax.plot(r["x"], r[k], color=col, lw=LW_CURVE, zorder=1.8)
        uv = _iles_velocity(iles, r["t"])
        if uv is None:
            u_missing.append(r["t"])
            continue
        v = _positive(uv[1])
        if np.isfinite(v).any():  # zero at t = 0
            P["u"].plot(uv[0], v, color=col, lw=LW_CURVE, zorder=1.8)
            u_arrays.append(v)
    if u_missing:
        log(f"[profile_evolution] {iles.name}: no velocity dump at t = {', '.join(f'{t:g}' for t in u_missing)}")
    halo = [patheffects.withStroke(linewidth=C.LW["data"] + HALO_LW, foreground="w")]
    drawn = []
    for c in cases:
        for t, ls in [(CMP_T, "-")] + ([(t_late, LS_LATE)] if c.key in CMP_LATE else []):
            if t > c.t_ok + 1e-9:
                log(f"[profile_evolution] {c.name}: t = {t:g} beyond the validated range t <= {c.t_ok:g} left out")
                continue
            r = _profiles(c, [t], _exact_on(c))[0]
            for k in PANELS[:5]:
                P[k].plot(r["x"], r[k], color=c.color, ls=ls, lw=C.LW["data"], zorder=3, path_effects=halo)
            try:
                xs, us = C.spurious_velocity(c.d, c.phys, t)
            except ValueError:
                log(f"[profile_evolution] {c.name}: no velocity snapshot at t = {t:g}")
            else:
                v = _positive(us)
                if np.isfinite(v).any():
                    P["u"].plot(xs, v, color=c.color, ls=ls, lw=C.LW["data"], zorder=3, path_effects=halo)
                    u_arrays.append(v)
            drawn.append((c.name, t))
    _draw_exact(axs, ex, CMP_PANELS)
    _style_axes(axs, phys, u_arrays, f_label=C.LABELS["uspur"], f_decades=F_DECADES["u"], order=CMP_PANELS)
    tau0 = ts
    key = C.REF_ON_BLACK  # gray, since the iLES ramp ends in black
    # a solver validated for less than CMP_T has neither a curve nor a legend entry
    names = {n for n, _ in drawn}
    solvers = [(C.sample(c.label, color=c.color), c.label) for c in cases if c.name in names]
    others = [(_ramp_handle(ramp), iles.label), (C.sample(C.t_text(CMP_T, tau0), color=key), C.t_text(CMP_T, tau0))]
    if any(n == c.name and t == t_late and c.key in CMP_LATE for c in cases for n, t in drawn):
        others.append((C.sample(C.t_text(t_late, tau0), color=key, ls=LS_LATE), C.t_text(t_late, tau0)))
    hs, labels, ncol = _cmp_entries(solvers, others)
    leg = C.finish_grid(fig, axs, hs, ncol=ncol, **LAYOUT_PADS, legend_kw=_legend_kw(labels),
                        gaps="each")
    fig._rt_cbar_rows = 1  # upper row only, since the labels of the twin axis stand beside the lower one
    _colorbar(fig, axs, ramp, T)
    _top_strip(fig, axs, leg)
    C.def_labels([(P["Theta"], "Theta"), (P["resid"], "resid_n")])
    _sync(fig, axs)
    C.box_somewhere(axs.ravel(), *_box_params(phys))
    _place_exact(axs)
    return fig


def fig_profile_evolution(ctx):
    """Mean profiles of the iLES at successive instants against those of the neural solvers at two instants."""
    C.use_style()
    phys = _single_phys()
    iles = C.require_iles(phys, "single", grids=(ILES_N,))[0]
    cases = [C.load_case(n) for n in CMP_PINN]
    return build_profile_comparison(iles, cases, log=ctx.log)


FIGURES = {
    "supp/profile_evolution_baseline": fig_profile_evolution_baseline,
    "supp/profile_evolution_soft": fig_profile_evolution_soft,
    "supp/profile_evolution_marching": fig_profile_evolution_marching,
    "supp/profile_evolution_multimode": fig_profile_evolution_multimode,
    "supp/profile_evolution_iles": fig_profile_evolution_iles,
    "supp/profile_evolution": fig_profile_evolution,
}
