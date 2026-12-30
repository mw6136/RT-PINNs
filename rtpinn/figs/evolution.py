"""Evolution of the single-mode layer: maps of the heavy-fluid mass fraction, growth parameters, and mean profiles.

The fig_* functions load the cases and the build_* functions draw them. Beyond the validated window of a neural solver
(t > t_ok), lines are faded over a gray shading and map panels have a gray frame.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from . import common as C

# ---- settings ----
FORWARD = ("baseline", "soft", "hard", "chain")  # names in common.RUNS, "chain" is the marching solver
FIELD_CASES = ("baseline", "soft", "chain")  # "hard" ends at t = 20
FIELD_TIMES = (0.0, 10.0, 20.0, 30.0)
PROFILE_TIMES = (10.0, 15.0, 20.0)
LATE_TIMES = (50.0, 60.0, 70.0, 75.0)
# iLES grid of the late maps
LATE_GRID = 1120
# end of the long time axis [solver units]
T_FULL = 100.0
# end of the validated window of the marching solver, which every iLES drawn must reach
T_VALID = float(C.TRUST[Path(C.RUNS["chain"]).name][0])
FR_LEVEL = 1.0 / math.sqrt(3.0 * math.pi)  # bubble Froude number of 2-D potential flow (Goncharov 2002)
# rotated row titles of the maps
ROW_TITLES = {"baseline": "PINN,\nbaseline", "soft": "PINN,\nsoft IC", "chain": "PINN, hard IC,\nmarching"}
# margins of the map grids [in], with left cut to the labels by _fit_left
LATE_ROW_LAYOUT = dict(width=C.WIDTH_DOUBLE, left=0.8, right=0.66, top=0.26, wspace=0.06)
FIELDS_LAYOUT = dict(left=0.8, right=0.65, top=0.25, hspace=0.14)
# gap between the lateral label and the titles beside it [in]
MAP_LABEL_GAP = 0.03
# white kept at the left edge of the canvas [in]
MAP_EDGE = 0.04
GRID_PADS = C.GRID_PADS
# gid of the curves that do not set the axis limits and may run off the scale
CLIP_GID = "clip"
# cases left out of the global mixing fraction: the baseline stays near 1 and would set the scale
THETA_SKIP = ("baseline",)
# the growth-parameter axis starts at minus this fraction of its top, so that values near zero clear the spine
ALPHA_FLOOR = 0.03
# the same axis reaches at least this multiple of the reference growth parameter
ALPHA_TOP = 1.3
# figure sizes [in], tall enough for y labels with their definitions
GROWTH_SIZE = (7.0, 5.7)
PROFILES_SIZE = (7.0, 5.3)
# Theta = 0 outside the layer stays off the spine
THETA_YLIM = (-0.02, 1.02)
# line-style key of the tip amplitudes: label, key of common.TIP_LS
TIP_KEY = ((r"$a_b$", "bubble"), (r"$a_s$", "spike"))
# positions tried for the label of the Froude number level [axes fraction]
LEVEL_XS = (0.98, 0.75, 0.5, 0.25, 0.02)
# spots tried for the label of the transition line (common.vline_label)
TRANSITION_ORDER = ("tr", "tl", "br", "bl")
# positions tried for the label of the reference growth parameter [fraction of the time after the transition]
LEVEL_STRETCH = (1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0.0)


def _row_title(c):
    """Rotated row title of case c."""
    if c.kind == "iles":
        return "iLES,\n" + rf"$N_\mathrm{{pts}} = {C._iles_grid(c)}$"
    return ROW_TITLES[c.key]


def _legend_rows(first, rest=()):
    """(handles, ncol) of a figure legend with `first` in the top row and `rest` below it. matplotlib fills a legend
    column by column, so the entries are sorted into that order."""
    first, rest = list(first), list(rest)
    ncol = max(1, min(4, len(first)))
    rows = [first[i:i + ncol] for i in range(0, len(first), ncol)]
    rows += [rest[i:i + ncol] for i in range(0, len(rest), ncol)]
    return [row[j] for j in range(ncol) for row in rows if j < len(row)], ncol


def _case_handles(cases):
    return [C.sample(c.label, color=c.color) for c in cases]


def _transition_label(axs, tr):
    """Label the transition line in the first panel with a free spot, else above the first panel. Returns the text."""
    for ax in axs.flat:
        t = C.vline_label(ax, tr.T, C.TRANSITION_TEXT, order=TRANSITION_ORDER)
        if t._rt_inside:
            _unpatch_across_shading(ax, t)
            return t
        t.remove()
    return C.vline_label(axs[0, 0], tr.T, C.TRANSITION_TEXT, order=TRANSITION_ORDER)


def _unpatch_across_shading(ax, t):
    """Drop the backing patch of a label across the edge of the shading, which the patch would seem to extend."""
    if t is None or t.figure is None or t.get_bbox_patch() is None:
        return
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bb = t.get_window_extent(r)  # the text without its patch
    for p in ax.patches:
        if p.get_gid() == "span" and p.get_visible():
            sb = p.get_window_extent(r)
            if bb.x0 < sb.x0 < bb.x1 or bb.x0 < sb.x1 < bb.x1:
                t.set_bbox(None)
                return


# ---- iLES selection ----
def _covering(iles, t_need, log=print, tag="growth"):
    """The iLES cases that reach time t_need."""
    out = []
    for c in iles:
        if c.t_end < float(t_need) - 1e-9:
            log(f"[{tag}] iLES {c.name}: ends at t = {c.t_end:g}, before t = {float(t_need):g}; left out")
            continue
        out.append(c)
    return out


# ---- key of the tip amplitudes ----
def _tip_key(ax):
    """Frameless key of the two line styles above the right end of the panel."""
    handles = [C.sample(lab, ls=C.TIP_LS[k]) for lab, k in TIP_KEY]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.02), bbox_transform=ax.transAxes,
              ncol=len(handles), frameon=False, borderaxespad=0.0, borderpad=0.0, columnspacing=1.0,
              handletextpad=0.5, labelspacing=0.2, fontsize=C.FS["legend"])


# ---- maps ----
def _map_rows(cases, times, log=print, tag="fields", grids=None):
    """[(case, [(x, y, Y_h), ...])] of the cases with a field at every time. grids: iLES grids that may be loaded."""
    rows = []
    for c in cases:
        snaps = [C.snapshot(c, "Y", t, grids) for t in times]
        miss = [t for t, s in zip(times, snaps) if s is None]
        if miss:
            log(f"[{tag}] {c.name}: no Y_h field at t = {', '.join(f'{t:g}' for t in miss)}; row dropped")
            continue
        rows.append((c, snaps))
    return rows


def _draw_Y(ax, x, y, F):
    return C.draw_map(ax, x, y, F, cmap=C.Y_CMAP, vmin=C.Y_LIM[0], vmax=C.Y_LIM[1])


def _colorbar(fig, mesh, cax):
    cb = fig.colorbar(mesh, cax=cax, ticks=C.Y_TICKS)
    cb.set_label(C.LABELS["Y"], fontsize=C.FS["label"])
    cb.ax.tick_params(labelsize=C.FS["tick"])
    return cb


def _lateral_label(fig):
    return next(t for t in fig.texts if t.get_text() == C.LABELS["lateral"])


def _lateral_gap(fig, axs, titles):
    """(gap, edge) [in]: from the lateral label to the nearest title or tick label beside it, and from the left edge
    of the canvas to the leftmost title or tick label."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    d = fig.dpi
    lat = _lateral_label(fig).get_window_extent(r)
    boxes = [t.get_window_extent(r) for t in titles if t is not None and t.get_visible()]
    boxes += [a.get_tightbbox(r, bbox_extra_artists=[]) for a in np.asarray(axs, dtype=object)[:, 0]
              if a is not None and a.get_visible()]
    faced = [b for b in boxes if b.y0 < lat.y1 and b.y1 > lat.y0]
    gap = (min(b.x0 for b in faced) - lat.x1) / d if faced else math.inf
    return gap, min(b.x0 for b in boxes) / d


def _fit_left(nrows, ncols, phys, layout, decorate):
    """The margins `layout` with `left` cut so that the lateral label stands MAP_LABEL_GAP from the titles beside
    it. The white to cut is measured on a trial grid without maps, with the titles drawn by decorate(fig, axs)."""
    fig, axs, _ = C.map_grid(nrows, ncols, phys, **layout)
    try:
        gap, edge = _lateral_gap(fig, axs, decorate(fig, axs))
    finally:
        plt.close(fig)
    cut = round(max(0.0, min(gap - MAP_LABEL_GAP, edge - MAP_EDGE)), 3)
    return dict(layout, left=round(float(layout["left"]) - cut, 3))


def build_fields_Y(cases, times=FIELD_TIMES, log=print):
    """Maps of Y_h with one row per case and one column per time, framed in gray beyond the validated window."""
    rows = _map_rows(cases, times, log=log, tag="fields_Y")
    if not rows:
        raise C.NeedsData("Y_h snapshots")
    phys = rows[0][0].phys
    tau0 = C.time_scale(phys)
    titles = [_row_title(c) for c, _ in rows]

    def decorate(fig, axs):
        return C.column_headers(fig, axs, list(times), tau0, row_titles=titles)["rows"]

    layout = _fit_left(len(rows), len(times), phys, FIELDS_LAYOUT, decorate)
    fig, axs, cax = C.map_grid(len(rows), len(times), phys, **layout)
    mesh = None
    for i, (c, snaps) in enumerate(rows):
        for j, (x, y, F) in enumerate(snaps):
            mesh = _draw_Y(axs[i, j], x, y, F)
    _colorbar(fig, mesh, cax)
    flags = {(i, j) for i, (c, _) in enumerate(rows) for j, t in enumerate(times) if t > c.t_ok + 1e-9}
    C.column_headers(fig, axs, list(times), tau0, row_titles=titles, flags=flags)
    return fig


def _grid_title(fig, axs, text):
    """Rotated title centered on the grid, left of the tick labels of the first column."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    col = [a for a in np.asarray(axs, dtype=object)[:, 0]]
    x_left = min(a.get_tightbbox(r, bbox_extra_artists=[]).x0 for a in col)
    y_mid = 0.5 * (col[0].bbox.y1 + col[-1].bbox.y0)
    return fig.text((x_left - 3.0 * fig.dpi / 72.0) / fig.bbox.width, y_mid / fig.bbox.height, text, rotation=90,
                    ha="right", va="center", fontsize=C.FS["title"], multialignment="center")


def build_late_fields(c, times=LATE_TIMES, log=print, grids=None):
    """Maps of Y_h of an iLES case at late times in one row. grids: iLES grids that may be loaded."""
    rows = _map_rows([c], times, log=log, tag="late_fields", grids=grids)
    if not rows:
        raise C.NeedsData(f"{c.name} Y_h fields at t = {', '.join(f'{t:g}' for t in times)}")
    snaps = rows[0][1]
    phys = c.phys
    tau0 = C.time_scale(phys)
    name = C.iles_label(C._iles_grid(c))

    def decorate(fig, axs):
        C.column_headers(fig, axs, times, tau0)
        return [_grid_title(fig, axs, name)]

    layout = _fit_left(1, len(times), phys, LATE_ROW_LAYOUT, decorate)
    fig, axs, cax = C.map_grid(1, len(times), phys, **layout)
    mesh = None
    for k, (x, y, F) in enumerate(snaps):
        mesh = _draw_Y(axs.flat[k], x, y, F)
    _colorbar(fig, mesh, cax)
    C.column_headers(fig, axs, times, tau0)
    _grid_title(fig, axs, name)
    return fig


# ---- growth ----
def _keep_panel_height(fig, ax, h_in, tol=0.003, passes=3):
    """Make the figure taller until the panels, which labels or legends have shrunk, are h_in [in] tall again."""
    nrows = ax.get_subplotspec().get_gridspec().get_geometry()[0]
    for _ in range(passes):
        fig.canvas.draw()
        d = h_in - ax.bbox.height / fig.dpi
        if d <= tol:
            break
        W, H = fig.get_size_inches()
        fig.set_size_inches(W, H + nrows * d)
        C.relayout(fig)


def _legend_height(fig, handles, ncol):
    """Height [in] of a figure legend with these handles."""
    leg = fig.legend(handles=handles, ncol=max(1, min(ncol, len(handles))), loc="upper center")
    h = leg.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi
    leg.remove()
    return h


def _size_for_legend(fig, first, rest, base=GROWTH_SIZE):
    """(handles, ncol) of the figure legend. The figure grows by the height of the legend beyond two rows, so that
    the panels keep theirs."""
    handles, ncol = _legend_rows(first, rest)
    ref, ref_ncol = _legend_rows(first, list(rest)[:ncol])
    extra = max(0.0, _legend_height(fig, handles, ncol) - _legend_height(fig, ref, ref_ncol))
    fig.set_size_inches(base[0], base[1] + extra)
    return handles, ncol


# handle length in the legend of the quadratic reference [font sizes]
QUAD_LEG_HANDLE = 1.6


def _quad_handle(color="k"):
    """Legend handle of the quadratic reference, with the text on two lines."""
    h = C.quad_sample(color=color)
    h.set_label(h.get_label().replace(", $", ",\n$", 1))
    return h


def _curve_points(ax, r):
    """Points [px] on the lines of ax inside the panel, every 0.5 px along the segments. r: the renderer."""
    bb = ax.get_window_extent(r)
    pts = [np.empty((0, 2))]
    for ln in ax.get_lines():
        if not ln.get_visible():
            continue
        xy = ax.transData.transform(np.asarray(ln.get_xydata(), float))
        bad = ~np.all(np.isfinite(xy), axis=1)
        if ln.get_linestyle() in ("None", "none", "", " "):
            pts.append(xy[~bad])
            continue
        for seg in np.split(xy, np.flatnonzero(bad)):
            seg = seg[np.all(np.isfinite(seg), axis=1)]
            if len(seg) < 2:
                pts.append(seg.reshape(-1, 2))
                continue
            n = np.maximum(2, np.ceil(np.hypot(*np.diff(seg, axis=0).T) / 0.5).astype(int))
            pts.append(np.vstack([np.linspace(a, b, k) for a, b, k in zip(seg[:-1], seg[1:], n)]))
    P = np.vstack(pts)
    return P[(P[:, 0] >= bb.x0) & (P[:, 0] <= bb.x1) & (P[:, 1] >= bb.y0) & (P[:, 1] <= bb.y1)]


# highest position of the legend of the quadratic reference [axes fraction]
QUAD_LEG_YMAX = 0.35


def _bottom_spot(fig, ax, leg, pad_pt=1.0, xs=np.linspace(0.0, 1.0, 101),
                 ys=np.linspace(0.0, QUAD_LEG_YMAX, 36)):
    """Move the legend to the spot low in the panel where it covers the fewest curve points, measured at 600 dpi."""
    dpi = fig.dpi
    fig.canvas.draw()
    leg.set_bbox_to_anchor((0.0, 0.0), transform=ax.transAxes)
    e0 = leg.get_window_extent(fig.canvas.get_renderer())
    w_in, h_in = e0.width / dpi, e0.height / dpi  # [in] at the canvas resolution, where text is larger
    fig.set_dpi(600)
    try:
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        pad = pad_pt * fig.dpi / 72.0
        P = _curve_points(ax, r)
        abb = ax.get_window_extent(r).frozen()
        b0 = leg.get_window_extent(r)  # the box moves with its anchor
        wpx, hpx = max(b0.width, w_in * fig.dpi), max(b0.height, h_in * fig.dpi)
        best = None
        for y in ys:
            for x in xs:
                dx, dy = float(x) * abb.width, float(y) * abb.height
                x0, y0 = b0.x0 + dx, b0.y0 + dy
                x1, y1 = x0 + wpx, y0 + hpx
                if x0 < abb.x0 - 0.5 or x1 > abb.x1 + 0.5 or y1 > abb.y1 + 0.5:
                    continue
                n = int(np.count_nonzero((P[:, 0] > x0 - pad) & (P[:, 0] < x1 + pad) & (P[:, 1] > y0 - pad)
                                         & (P[:, 1] < y1 + pad)))
                key = (n, round(float(y), 6), abs(0.5 * (x0 + x1) - 0.5 * (abb.x0 + abb.x1)))
                if best is None or key < best[0]:
                    best = (key, float(x), float(y))
        if best is None:  # wider than the panel: lower left corner
            best = ((-1, 0.0, 0.0), 0.0, 0.0)
        leg.set_bbox_to_anchor((best[1], best[2]), transform=ax.transAxes)
    finally:
        fig.set_dpi(dpi)
        fig.canvas.draw()


def build_growth(cases, iles, t_end, log=print):
    """Width, growth velocity, bubble Froude number, growth parameter, tip amplitudes, and global mixing fraction
    against time up to t_end, with the self-similar references from the turbulent transition on."""
    cases = list(cases)
    iles = _covering(list(iles), T_VALID, log)
    phys = cases[0].phys
    tau0 = C.time_scale(phys)
    fig, axs = plt.subplots(2, 3, figsize=GROWTH_SIZE, sharex=True)
    ah, av, af, aa, at, aq = axs.ravel()
    series, t_axis = {}, 0.0
    chain = None
    for c in iles + cases:  # iLES underneath, the marching solver on top
        te = min(float(t_end), float(c.t_end))
        s = C.cut_series(C.comp_series(c.d, c.phys), te)  # derivatives over the whole record, then the cut
        series[c.name] = s
        t_axis = max(t_axis, float(s["t"][-1]))
        base = c.key == "baseline"
        if c.kind == "pinn" and not s["tips_n_pts"]:
            log(f"[growth] {c.name}: no cached tips ({C.TIPS_FILE}), drawn with those of eval.npz")
        C.plot_trusted(ah, c, s["t"], s["h_n"])
        C.plot_trusted(av, c, s["t"], s["hdot_n"], gid=CLIP_GID if base else None)
        C.plot_trusted(aa, c, s["t"], s["alpha"], gid=CLIP_GID if base else None)
        if c.key not in THETA_SKIP:
            C.plot_trusted(aq, c, s["t"], s["theta"])
        if not base:
            if s["Fr_b"] is not None:
                C.plot_trusted(af, c, s["t"], s["Fr_b"])
            C.plot_trusted(at, c, s["t"], s["a_b_n"], ls=C.TIP_LS["bubble"])
            C.plot_trusted(at, c, s["t"], s["a_s_n"], ls=C.TIP_LS["spike"])
        if c.t_ok < c.t_end - 1e-9 and c.kind == "pinn":
            chain = c
    x_hi = 1.005 * t_axis / tau0  # just after the last data point
    for ax in axs.flat:
        ax.set_xlim(0.0, x_hi)
        # at most six intervals, so that the tick labels do not collide
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    for ax in axs[1]:
        ax.set_xlabel(C.LABELS["time"])
    for ax, key in zip(axs.flat, ("h", "hdot", "Frb", "alpha", "tips", "theta")):
        ax.set_ylabel(C.LABELS[key])
    skip = ("ref", "span", "sample", CLIP_GID)
    C.auto_lim(ah, lo=0.0)
    C.auto_lim(av, skip_gids=skip)
    fr = [v for ln in af.get_lines() if ln.get_gid() not in skip for v in np.ravel(ln.get_ydata())]
    fr = np.asarray(fr, float)
    fr = fr[np.isfinite(fr)]
    if fr.size:
        lo = min(0.0, 1.1 * float(fr.min()))
        hi = max(float(fr.max()), FR_LEVEL)
        af.set_ylim(lo, hi + 0.08 * (hi - lo))
    tr = C.transition_time(iles)
    if tr is None or not tr.T < x_hi:
        log("[growth] no turbulent transition on the time axis: no self-similar reference")
    a_ref = C.ALPHA_REF if (tr is not None and tr.T < x_hi) else 0.0
    C.auto_lim(aa, lo=0.0, skip_gids=skip)
    a_hi = max(aa.get_ylim()[1], ALPHA_TOP * a_ref)
    aa.set_ylim(-ALPHA_FLOOR * a_hi, a_hi)
    C.auto_lim(at, lo=0.0)
    C.auto_lim(aq, lo=0.0)
    # references after the data and the limits: ref_color looks at the data, and the curves must not move the limits
    af.axhline(FR_LEVEL, color=C.ref_color(af), ls=C.LS["level"], lw=C.LW["ref"], gid="ref", zorder=6)
    qref = {"h": C.draw_quadratic_from(ah, tr, phys), "alpha": C.alpha_level_from(aa, tr)}
    tr_lines = [ln for ln in (C.mark_transition(ax, tr) for ax in axs.flat) if ln is not None]
    handles, ncol = _size_for_legend(fig, _case_handles(cases), _case_handles(iles))
    C.finish_grid(fig, axs, handles=handles, ncol=ncol, gaps="each", **GRID_PADS)  # each gap as wide as its labels
    # y labels with their definition where the panel holds it; the growth velocity keeps the short label
    ylab_items = [(ah, "h"), (af, "Frb"), (aa, "alpha"), (aq, "theta")]
    C.def_labels(ylab_items, two_line=True)
    label_h = ah.bbox.height / fig.dpi  # the height that the labels were chosen for
    _tip_key(at)
    # the labels take the color of the shading, and the Froude label and the box may change the layout for the others
    if chain is not None:
        # the shading ends with the solver, or at the axis end if the solver reaches it
        c_end = float(series[chain.name]["t"][-1])
        span_end = x_hi * tau0 if c_end >= t_axis - 1e-9 else c_end
        for ax in axs.flat:
            C.mark_spans(ax, chain, tau0, span_end)
    C.label_level(af, FR_LEVEL, r"$(3\pi)^{-1/2}$", xs=LEVEL_XS)
    params, notes = C.box_lines(phys)
    # no corner is free, so the box goes into the right margin, which it shares with the label of the Froude level
    C.param_box(axs[1, 2], params=params, notes=notes, prefer=(), fallback="margin")
    tr_text = _transition_label(axs, tr) if tr_lines else None
    if qref["alpha"]:
        x0, x1 = tr.T, max(aa.get_xlim())
        lo, hi = sorted(aa.get_xlim())
        xs = tuple((x0 + f * (x1 - x0) - lo) / (hi - lo) for f in LEVEL_STRETCH)
        C.label_level(aa, a_ref, C.quad_text("alpha"), xs=xs, fallback=None, within=(x0, x1))
    quad_leg = None
    if qref["h"]:  # a label beside the curve has no room, so a legend names it
        quad_leg = ah.legend(handles=[_quad_handle(qref["h"][0].get_color())], loc="lower left",
                             bbox_to_anchor=(0.0, 0.0), bbox_transform=ah.transAxes, handlelength=QUAD_LEG_HANDLE)
    # labels and legends may have taken height from the panels: restore it and choose the y labels again
    _keep_panel_height(fig, ah, label_h)
    if quad_leg is not None:
        _bottom_spot(fig, ah, quad_leg)
    C.def_labels(ylab_items, two_line=True)
    if tr_text is not None and tr_text._rt_inside:
        _unpatch_across_shading(tr_text.axes, tr_text)  # the last layout may have placed it anew
    return fig


# ---- profiles ----
def _profile_iles(iles):
    """The iLES cases with N_pts = 280 and with the finest grid."""
    iles = sorted(iles, key=lambda c: C._iles_grid(c) or 0)
    if not iles:
        return []
    out = [c for c in iles if C._iles_grid(c) == 280]
    if iles[-1] not in out:
        out.append(iles[-1])
    return out


def _full_columns(iles, times, log=print):
    """The iLES cases with a profile at every time."""
    out = []
    for c in iles:
        miss = [float(t) for t in times if C.snapshot_index(c, t, key="t") is None]
        if miss:
            log(f"[profiles] iLES {c.name}: no profile at t = {', '.join(f'{t:g}' for t in miss)}; left out")
            continue
        out.append(c)
    return out


# line styles of the iLES, coarser grid first, drawn over the solid lines of the neural solvers
PROFILE_ILES_LS = ((0, (6, 3)), (0, (1.2, 2.0)))


def build_profiles(cases, iles=(), times=PROFILE_TIMES, log=print):
    """Mean heavy-fluid fraction (top) and mixing profile Theta = 4 overline{Y_h Y_l} (bottom) at the given times."""
    cases, iles = list(cases), _profile_iles(_full_columns(list(iles), times, log))
    phys = cases[0].phys
    tau0 = C.time_scale(phys)
    fig, axs = plt.subplots(2, len(times), figsize=PROFILES_SIZE, sharex=True, sharey="row", squeeze=False)
    ls_iles = {c.name: PROFILE_ILES_LS[min(k, len(PROFILE_ILES_LS) - 1)] for k, c in enumerate(iles)}
    lo, hi = phys.Lx, 0.0
    shown = set()
    for j, t in enumerate(times):
        for c in iles + cases:
            i = C.snapshot_index(c, t, key="t")
            if i is None:
                log(f"[profiles] {c.name}: no profile at t = {t:g}; left out of that column")
                continue
            b, th = C.comp_profiles(c.d, i=i)
            x = np.asarray(c.d["x"], float)
            kw = C.faded_at(c, t, color=c.color, ls=ls_iles.get(c.name, "-"),
                            zorder=3.0 if c.name in ls_iles else 2.0)
            axs[0, j].plot(x, b, **kw)
            axs[1, j].plot(x, th, **kw)
            act = x[(b > 0.002) & (b < 0.998)]
            if act.size:
                lo, hi = min(lo, float(act.min())), max(hi, float(act.max()))
            shown.add(c.name)
        C.time_label(axs[0, j], t, tau0)
    if hi <= lo:
        lo, hi = 0.0, phys.Lx
    for ax in axs.flat:
        ax.set_xlim(max(0.0, lo - 0.3), min(phys.Lx, hi + 0.3))
    axs[0, 0].set_ylim(-0.02, 1.02)
    axs[1, 0].set_ylim(*THETA_YLIM)
    axs[0, 0].set_ylabel(C.LABELS["Xbar"])
    axs[1, 0].set_ylabel(C.LABELS["Theta"])
    for ax in axs[1]:
        ax.set_xlabel(C.LABELS["height"])
    handles, ncol = _legend_rows(_case_handles([c for c in cases if c.name in shown]),
                                 [C.sample(c.label, color=c.color, ls=ls_iles[c.name]) for c in iles
                                  if c.name in shown])
    C.finish_grid(fig, axs, handles=handles, ncol=ncol, **GRID_PADS)
    C.def_labels([(axs[1, 0], "Theta")], two_line=True)
    return fig


# ---- figure functions ----
def _forward(names=FORWARD):
    """The forward neural-solver cases in legend order."""
    return [C.load_case(n) for n in names]


def _single_phys():
    """Physics of the single-mode case."""
    return C.load_config(C.RUNS["chain"]).physics


def fig_fields_Y(ctx):
    """Maps of the heavy-fluid mass fraction of the single-mode layer, iLES against neural solvers."""
    iles = C.iles_cases(_single_phys(), grids=(280,))
    cases = _forward(FIELD_CASES)
    cases = [C.on_iles_grid(c, FIELD_TIMES, log=ctx.log) for c in cases]
    return build_fields_Y(iles[:1] + cases, log=ctx.log)


def fig_growth(ctx):
    """Growth of the single-mode layer against time up to the end of the marching solver."""
    iles = C.iles_cases(_single_phys())
    cases = _forward()
    chain = next(c for c in cases if c.key == "chain")
    return build_growth(cases, iles, t_end=chain.t_marg, log=ctx.log)


def fig_profiles(ctx):
    """Mean heavy-fluid fraction and mixing profiles of the single-mode layer at three times."""
    iles = C.iles_cases(_single_phys())
    return build_profiles(_forward(), iles, log=ctx.log)


def fig_growth_full(ctx):
    """Growth of the single-mode layer against time over the full length of the iLES."""
    iles = _covering(C.require_iles(_single_phys()), T_VALID, ctx.log, "growth_full")
    if not iles:
        raise C.NeedsData(f"iLES to t = {T_VALID:g}")
    return build_growth(_forward(), iles, t_end=T_FULL, log=ctx.log)


def fig_fields_Y_late(ctx):
    """Maps of the heavy-fluid mass fraction of the single-mode iLES at late times."""
    iles = C.require_iles(_single_phys(), grids=(LATE_GRID,))
    return build_late_fields(iles[0], LATE_TIMES, log=ctx.log, grids=(LATE_GRID,))


FIGURES = {
    "main/fields_Y": fig_fields_Y,
    "main/growth": fig_growth,
    "main/profiles": fig_profiles,
    "supp/growth_full": fig_growth_full,
    "supp/fields_Y_late": fig_fields_Y_late,
}
# cache jobs the figures need: tips of the neural solvers on a grid that resolves the thin interface there
CACHES = {"main/growth": ["tips_growth"], "supp/growth_full": ["tips_growth"]}
