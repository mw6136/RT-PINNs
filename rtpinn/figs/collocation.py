"""Collocation points of the forward solvers: projections of three trainings and a 3-D view of two of them.

The points are the draws of epoch 0, made with the sampling calls and the settings of the trainer. Only the point sets
that enter the loss are shown. No network is built.
"""
from __future__ import annotations

import numpy as np

from . import common as C

# columns of the projections (names in common.RUNS)
RUN_ORDER = ("baseline", "soft", "hard")
# panels of the 3-D view
RUNS_3D = ("baseline", "hard")
SETS = ("pde", "ic", "wall", "periodic")
SET_LABELS = {"pde": "PDE", "ic": "IC", "wall": "wall", "periodic": "periodic"}
# color-blind safe
SET_COLORS = {"pde": "0.55", "ic": "#CC3311", "wall": "#332288", "periodic": "#33BBEE"}
SET_MARKERS = {"pde": "o", "ic": "o", "wall": "^", "periodic": "s"}
# above the spines (2.5), since many points lie on the borders
SET_ZORDER = {"pde": 2.55, "ic": 2.6, "wall": 2.7, "periodic": 2.8}
# marker areas [pt^2]
SIZES_2D = {"pde": 0.8, "ic": 2.2, "wall": 3.2, "periodic": 2.2}
SIZES_3D = {"pde": 0.8, "ic": 2.2, "wall": 3.2, "periodic": 2.2}
LEGEND_MS = 4.5  # marker size in the legend [pt]
LATERAL_3D_IN = 0.70  # room for the label of the lateral axis in 3-D [in]


def lateral_label(length_in):
    """The lateral axis label, on two lines if one line is longer than length_in [in]."""
    lab = C.LABELS["lateral"]
    if " " not in lab or C.text_width(lab, "label") <= length_in:
        return lab
    head, tail = lab.split(" ", 1)
    return head + "\n" + tail


# note above the column of the hard-IC solver, which has PDE points only
NOTE_HARD = r"exact IC and $u = 0$ at walls"
# time along the front edge, with the t = 0 face on the left
VIEW = {"elev": 20.0, "azim": -60.0}
BOX_3D = 1.6  # length of the time edge, against 1.4 for the height edge
ZOOM_3D = 1.1  # size of the box within the axes, small enough that no point is clipped
PT = 1.0 / 72.0  # one point [in]
# dpi for measuring the margins as printed, since hinting makes texts wider at the lower figure.dpi
LAYOUT_DPI = 600


# ---- point sets ----
def _weights_used(tc):
    """(PDE, IC, BC): True if the loss term has a positive weight at some epoch. 'gradnorm' updates the weights from
    epoch 0 on, so that all of them are positive if gradnorm_alpha < 1 and the lower clip is positive."""
    s1 = [float(w) > 0 for w in tc.w_stage1]
    if tc.weighting == "fixed":
        return tuple(s1)
    if tc.weighting == "two_stage":
        late = int(tc.switch_epoch) < int(tc.epochs)
        return tuple(a or (late and float(b) > 0) for a, b in zip(s1, tc.w_stage2))
    if tc.weighting == "gradnorm":
        lo = float(tc.gradnorm_clip[0])
        moves = float(tc.gradnorm_alpha) < 1.0 and lo > 0
        return tuple(a or moves for a in s1)
    raise ValueError(f"unknown train.weighting {tc.weighting!r}")


def ic_exact(mcfg):
    """True if the hard map holds the whole initial state, pressure included, so that the IC term vanishes."""
    return mcfg.ansatz == "hard_ic" and bool(mcfg.hard_p0)


def loss_sets(cfg):
    """Point sets of epoch 0 for a RunCfg: 'pde', 'ic', 'wall', and 'periodic' are lists of [n, 3] arrays (t, x, y), or
    None if the set does not enter the loss. The dict also holds 'phys', 't_hi' (latest time of the PDE points), and
    'ic_exact'. Raises ValueError if the sampling would need a network."""
    import torch

    from .. import sampling as S
    from ..train import horizon_t_hi

    ph, tc, m = cfg.physics, cfg.train, cfg.model
    if float(ph.t_min) > 0:
        raise ValueError("loss_sets: a chain window (physics.t_min > 0) draws its bands around the previous window's "
                         "interface, which needs that network")
    if tc.pde_band == "net" and int(tc.pde_band_warm) <= 0 and float(tc.pde_band_frac) > 0:
        raise ValueError("loss_sets: a 'net' band from epoch 0 follows the network's layer, which needs the network")
    dt = {"float32": torch.float32, "float64": torch.float64}[tc.dtype]
    t_hi = horizon_t_hi(tc, ph.t_max, 0)
    X = S.interior(ph, tc.n_pde, tc.seed, 0, dt, "cpu", t_hi=t_hi, band_frac=tc.pde_band_frac,
                   band_width=tc.pde_band_width, t_power=tc.pde_t_power)
    I = S.initial(ph, tc.n_ic, tc.seed, dt, "cpu", band_frac=tc.ic_band_frac, band_width=tc.ic_band_width)
    B = S.boundary(ph, tc.n_bc, tc.seed, dt, "cpu")

    def arr(a):
        return a.detach().cpu().double().numpy()

    w_pde, w_ic, w_bc = _weights_used(tc)
    exact = ic_exact(m)
    # the PDE residual at t = 0 takes the last IC points, among them those of the interface band
    n0 = min(int(tc.pde_t0_points), int(tc.n_ic)) if float(tc.pde_t0_weight) > 0 else 0
    pde = [arr(X)] + ([arr(I[I.shape[0] - n0:])] if n0 else [])
    periodic = w_bc and not bool(m.periodic_y)  # features periodic in y need no periodic term
    return {
        "pde": pde if w_pde else None,
        "ic": [arr(I)] if (w_ic and not exact) else None,
        "wall": [arr(B["wall0"]), arr(B["wall1"])] if w_bc else None,
        "periodic": [arr(B["per0"]), arr(B["per1"])] if periodic else None,
        "phys": ph, "t_hi": float(t_hi), "ic_exact": exact,
    }


def run_sets(name):
    """loss_sets of a training in common.RUNS."""
    path = C.run_path(C.RUNS[name])
    if not (path / "config.json").exists():
        raise C.NeedsData(f"config {C.RUNS[name]}/config.json")
    return loss_sets(C.load_config(path))


def _stack(pieces):
    pieces = [p for p in (pieces or []) if len(p)]
    return np.concatenate(pieces, 0) if pieces else np.empty((0, 3))


def _t_ticks(hi):
    """Ticks from 0 to hi with the smallest step that gives at most six of them."""
    for s in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0):
        if hi / s < 6.0:
            break
    return list(np.arange(0.0, hi + 1e-9, s))


def _handles():
    return [C.sample(SET_LABELS[k], color=SET_COLORS[k], ls="none", marker=SET_MARKERS[k], ms=LEGEND_MS, mew=0.0)
            for k in SETS]


def _fig_legend(fig):
    """Legend of the point sets at the top of the canvas."""
    leg = fig.legend(handles=_handles(), loc="upper center", ncol=len(SETS), borderaxespad=0.0)
    _anchor_legend(fig, leg)
    return leg


def _anchor_legend(fig, leg):
    H = fig.get_size_inches()[1]
    leg.set_bbox_to_anchor((0.5, 1.0 - 2.0 * PT / H), transform=fig.transFigure)


def _inches(fig, bb):
    return np.array([bb.x0, bb.y0, bb.x1, bb.y1]) / fig.dpi


# ---- projections ----
def _scatter2d(ax, sets, proj, tau0):
    """Point sets on (x, y) for proj 'xy' or on (x, t/tau_0) for 'xt', not clipped, since many lie on the borders."""
    for k in SETS:
        P = _stack(sets.get(k))
        if not len(P):
            continue
        v = P[:, 2] if proj == "xy" else P[:, 0] / tau0
        ax.scatter(P[:, 1], v, s=SIZES_2D[k], color=SET_COLORS[k], marker=SET_MARKERS[k], linewidths=0.0,
                   rasterized=True, clip_on=False, zorder=SET_ZORDER[k])


def _gaps(m, ncol):
    """Column gaps [in] of the margins m, where m['gap'] is one value for all gaps or a list."""
    g = m["gap"]
    return [float(v) for v in g] if isinstance(g, (list, tuple)) else [float(g)] * (ncol - 1)


def _place_2d(fig, axs, leg, width, aspect, m):
    """Set the figure height and the panel positions from the margins m [in] of _measure_2d. The panels have equal
    widths, and the height is width x aspect."""
    ncol = axs.shape[1]
    gaps = _gaps(m, ncol)
    pw = (width - m["left"] - m["right"] - sum(gaps)) / ncol
    h = pw * aspect
    H = m["top"] + h + m["row_gap"] + h + m["bottom"]
    fig.set_size_inches(width, H)
    for j in range(ncol):
        x0 = m["left"] + j * pw + sum(gaps[:j])
        for i, y0 in enumerate((m["bottom"] + h + m["row_gap"], m["bottom"])):
            axs[i, j].set_position([x0 / width, y0 / H, pw / width, h / H])
    _anchor_legend(fig, leg)


def _measure_2d(fig, axs, leg, clear=0.04):
    """Margins [in] that the texts and markers around the panels need, plus `clear`, with one value per column gap."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    box = {(i, j): (_inches(fig, a.bbox), _inches(fig, a.get_tightbbox(r))) for (i, j), a in np.ndenumerate(axs)}
    ncol = axs.shape[1]

    def over(i, j, side):
        b, t = box[(i, j)]
        return {"l": b[0] - t[0], "b": b[1] - t[1], "r": t[2] - b[2], "t": t[3] - b[3]}[side]

    leg_h = leg.get_window_extent(r).height / fig.dpi
    inner = [max(over(i, j, "l") for i in range(2)) for j in range(1, ncol)]
    right_of = [max(over(i, j, "r") for i in range(2)) for j in range(ncol - 1)]
    return {"left": max(over(i, 0, "l") for i in range(2)) + clear,
            "right": max(over(i, ncol - 1, "r") for i in range(2)) + clear,
            "gap": [a + b + 2.5 * clear for a, b in zip(right_of, inner)],
            "top": 2.0 * PT + leg_h + 4.0 * PT + max(over(0, j, "t") for j in range(ncol)) + 0.5 * clear,
            "row_gap": max(over(0, j, "b") for j in range(ncol)) + max(over(1, j, "t") for j in range(ncol)) + clear,
            "bottom": max(over(1, j, "b") for j in range(ncol)) + clear}


def _collocation_figure(columns, width=C.WIDTH_DOUBLE):
    """One column per training {'title', 'sets', 'note'}, with the (x, y) projection above the (x, t/tau_0) projection.
    The layout is in inches, with margins measured from the drawn texts."""
    import matplotlib.pyplot as plt

    phys = columns[0]["sets"]["phys"]
    Lx, Ly = float(phys.Lx), float(phys.Ly)
    tau0 = C.time_scale(phys)
    ncol = len(columns)
    m = {"left": 0.5, "right": 0.06, "gap": 0.35, "top": 0.7, "row_gap": 0.45, "bottom": 0.45}
    side = (width - m["left"] - m["right"] - (ncol - 1) * m["gap"]) / ncol * Ly / Lx  # panel height [in], first guess
    fig = plt.figure(figsize=(width, 4.3), dpi=LAYOUT_DPI)
    leg = _fig_legend(fig)
    axs = np.empty((2, ncol), dtype=object)
    for j, col in enumerate(columns):
        for i in range(2):
            ax = fig.add_axes([0.1 + 0.3 * j, 0.55 - 0.45 * i, 0.25, 0.35])
            ax.grid(False)
            ax.set_xlim(0.0, Lx)
            ax.set_xticks([0.0, 4.0, 8.0])
            if i == 0:
                ax.set_ylim(0.0, Ly)
                ax.set_yticks([0.0, 3.0, 6.0])
                ax.set_aspect("equal", adjustable="box")
            else:
                ax.set_ylim(0.0, col["sets"]["t_hi"] / tau0)
                ax.set_yticks(_t_ticks(col["sets"]["t_hi"] / tau0))
                ax.set_xlabel(C.LABELS["height"])
            t_prev = columns[j - 1]["sets"]["t_hi"] if j else None
            same_t = j > 0 and abs(col["sets"]["t_hi"] - t_prev) <= 1e-9 * max(1.0, abs(t_prev))
            ax.tick_params(labelleft=(j == 0 or (i == 1 and not same_t)))
            _scatter2d(ax, col["sets"], "xy" if i == 0 else "xt", tau0)
            axs[i, j] = ax
        C.panel_title(axs[0, j], col["title"], above_letter=True)
    axs[0, 0].set_ylabel(lateral_label(side))
    axs[1, 0].set_ylabel(C.LABELS["time"])
    for a, s in zip(axs.ravel(), "abcdefghijkl"):
        C.panel_label(a, f"({s})")
    for j, col in enumerate(columns):
        if col.get("note"):
            axs[0, j].annotate(col["note"], xy=(1.0, 1.0), xycoords="axes fraction", xytext=(0.0, 2.0),
                               textcoords="offset points", ha="right", va="bottom", fontsize=C.FS["note"],
                               annotation_clip=False)
    for _ in range(2):
        _place_2d(fig, axs, leg, width, Ly / Lx, m)
        m = _measure_2d(fig, axs, leg)
    _place_2d(fig, axs, leg, width, Ly / Lx, m)
    return fig


def fig_collocation(ctx):
    """Collocation points of the baseline, soft-IC, and hard-IC solvers in (x, y) and (x, t)."""
    C.use_style()
    cols = []
    for name in RUN_ORDER:
        sets = run_sets(name)
        exact_ic = sets["ic_exact"] and sets["wall"] is None
        cols.append({"title": C.SOLVER_LABELS[C.RUN_KEYS[name]], "sets": sets, "note": NOTE_HARD if exact_ic else None})
    return _collocation_figure(cols)


# ---- 3-D view ----
def _scatter3d(ax, sets, tau0):
    """Point sets with time, y, and x on the three axes. Each wall and each edge is a collection of its own, so that the
    depth sort puts far faces behind the PDE points and near faces in front."""
    for k in SETS:
        pieces = [p for p in (sets.get(k) or []) if len(p)]
        for P in pieces:
            ax.scatter(P[:, 0] / tau0, P[:, 2], P[:, 1], s=SIZES_3D[k], color=SET_COLORS[k], marker=SET_MARKERS[k],
                       linewidths=0.0, depthshade=False, rasterized=True)


def _content3d(ax, r):
    """Display bbox of a 3-D panel: the box with the tick and axis labels, at least as wide as the axes."""
    from matplotlib.transforms import Bbox
    panes = Bbox.union([a.pane.get_window_extent(r) for a in (ax.xaxis, ax.yaxis, ax.zaxis)])
    bbs = [Bbox.from_extents(ax.bbox.x0, panes.y0, ax.bbox.x1, panes.y1)]
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        bbs.append(a.pane.get_window_extent(r))
        tb = a.get_tightbbox(r)
        if tb is not None:
            bbs.append(tb)
    return Bbox.union(bbs)


def _set_square(fig, ax, cx, cy, side):
    W, H = fig.get_size_inches()
    ax.set_position([(cx - side / 2) / W, (cy - side / 2) / H, side / W, side / H])


def _fit_3d(fig, ax, slot, side=None, iters=16, tol=2e-3):
    """Scale and move a 3-D panel until the content (_content3d) fills the slot (x0, y0, x1, y1) [in], centered. With
    side given, only center it. Returns (side of the axes [in], bounds of the content [in])."""
    x0, y0, x1, y1 = slot
    pos = ax.get_position(original=True)
    W, H = fig.get_size_inches()
    s_now = side if side is not None else min(pos.width * W, pos.height * H)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    U = None
    for _ in range(iters):
        _set_square(fig, ax, cx, cy, s_now)
        fig.canvas.draw()
        U = _inches(fig, _content3d(ax, fig.canvas.get_renderer()))
        k = 1.0 if side is not None else min((x1 - x0) / (U[2] - U[0]), (y1 - y0) / (U[3] - U[1]))
        ux, uy = (U[0] + U[2]) / 2.0, (U[1] + U[3]) / 2.0
        dx, dy = (x0 + x1) / 2.0 - ux, (y0 + y1) / 2.0 - uy
        if abs(k - 1.0) < tol and abs(dx) < tol and abs(dy) < tol:
            break
        cx, cy = ux + (cx - ux) * k + dx, uy + (cy - uy) * k + dy
        s_now *= k
    return s_now, U


def _collocation_3d_figure(panels, width=C.WIDTH_DOUBLE, height=4.4, pad=0.03):
    """One 3-D panel per training {'title', 'sets'}, with boxes of equal size. The height shrinks to the content."""
    import matplotlib.pyplot as plt

    n = len(panels)
    fig = plt.figure(figsize=(width, height))
    leg = _fig_legend(fig)
    axs = []
    for j, pan in enumerate(panels):
        sets = pan["sets"]
        ph = sets["phys"]
        tau0 = C.time_scale(ph)
        t_hi = sets["t_hi"] / tau0
        ax = fig.add_axes([j / n + 0.02, 0.05, 1.0 / n - 0.04, 0.8], projection="3d")
        _scatter3d(ax, sets, tau0)
        ax.set_xlim(0.0, t_hi)
        ax.set_ylim(0.0, float(ph.Ly))
        ax.set_zlim(0.0, float(ph.Lx))
        ax.set_xticks(_t_ticks(t_hi))
        ax.set_yticks([0.0, 3.0, 6.0])
        ax.set_zticks([0.0, 4.0, 8.0])
        ax.set_xlabel(C.LABELS["time"])
        ax.set_ylabel(lateral_label(LATERAL_3D_IN))
        ax.set_zlabel(C.LABELS["height"])
        ax.set_box_aspect((BOX_3D, 1.4 * float(ph.Ly) / float(ph.Lx), 1.4), zoom=ZOOM_3D)
        ax.view_init(**VIEW)
        axs.append(ax)
    colls = [c for ax in axs for c in ax.collections]
    for c in colls:  # the fit needs the box and the texts only
        c.set_visible(False)
    fig.canvas.draw()
    leg_h = leg.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi
    top = 2.0 * PT + leg_h + 4.0 * PT + 1.25 * C.FS["panel"] * PT + 2.0 * PT
    slot_w = width / n
    for _ in range(2):
        H = fig.get_size_inches()[1]
        slots = [(j * slot_w + pad, pad, (j + 1) * slot_w - pad, H - top) for j in range(n)]
        sides = [_fit_3d(fig, ax, sl)[0] for ax, sl in zip(axs, slots)]
        fits = [_fit_3d(fig, ax, sl, side=min(sides)) for ax, sl in zip(axs, slots)]
        need = top + max(U[3] - U[1] for _, U in fits) + 2.0 * pad
        if abs(need - H) < 0.01:
            break
        fig.set_size_inches(width, need)
        _anchor_legend(fig, leg)
    for c in colls:
        c.set_visible(True)
    W, H = fig.get_size_inches()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    y_line = (H - top + 2.0 * PT) / H
    for j, (ax, pan) in enumerate(zip(axs, panels)):
        cube = _inches(fig, _content3d_box(ax, r))
        fig.text((cube[0] + cube[2]) / 2.0 / W, y_line, pan["title"], ha="center", va="bottom",
                 fontsize=C.FS["title"])
        fig.text((j * slot_w + pad) / W, y_line, f"({'abcdefgh'[j]})", ha="left", va="bottom",
                 fontsize=C.FS["panel"])
    return fig


def _content3d_box(ax, r):
    """Display bbox of the projected box of a 3-D panel."""
    from matplotlib.transforms import Bbox
    return Bbox.union([a.pane.get_window_extent(r) for a in (ax.xaxis, ax.yaxis, ax.zaxis)])


def fig_collocation_3d(ctx):
    """Collocation points of the baseline and hard-IC solvers in (t, x, y)."""
    C.use_style()
    panels = []
    for name in RUNS_3D:
        panels.append({"title": C.SOLVER_LABELS[C.RUN_KEYS[name]], "sets": run_sets(name)})
    return _collocation_3d_figure(panels)


FIGURES = {"supp/collocation": fig_collocation, "supp/collocation_3d": fig_collocation_3d}
