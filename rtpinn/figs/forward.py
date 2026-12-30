"""Figures of the forward problem: setup, loss history, initial state, and linear growth.

With a soft IC, as in the baseline, the initial condition is a penalty term of the loss. With a hard IC, an output
ansatz imposes it together with u = 0 at the walls.
"""
from __future__ import annotations

import math

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from . import common as C

LOSS_RUNS = ("baseline", "soft", "hard")  # keys of common.RUNS
# one column per initial amplitude a_0 (0.01 and 0.05)
LINEAR_COLS = (("lin01_baseline", "lin01_soft", "lin01_hard"), ("lin05_soft", "lin05_hard"))

COMP_NAMES = {"total": "total", "pde": "PDE", "ic": "IC", "bc": "BC"}
COMP_WEIGHTS = {"pde": "w_pde", "ic": "w_ic", "bc": "w_bc"}
LW_COMP = 1.5 * C.LW["thin"]  # loss terms [pt]
LW_TOTAL = 4.5  # weighted total, a wide and pale band under the terms [pt]
ALPHA_TOTAL = 0.35
# tight_layout pads [font sizes]
GRID_PADS = C.GRID_PADS


# ---- helpers ----
def _pt_above(ax, pt):
    """Axes-fraction y of a point pt points above the top of ax."""
    return 1.0 + pt / (ax.bbox.height * 72.0 / ax.figure.dpi)


_TICK_SUBS = ((1.0, 2.0, 5.0), (1.0, 2.0, 3.0, 5.0), (1.0, 1.5, 2.0, 3.0, 5.0, 7.0))
_NICE = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)


def _log_ticks_fine(ax):
    """Plain tick labels for a log y axis of up to two decades, at the first of _TICK_SUBS with three ticks."""
    lo, hi = sorted(ax.get_ylim())
    if lo <= 0:
        return
    a = ax.yaxis
    decs = range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1)
    ticks = []
    for subs in _TICK_SUBS:
        ticks = [m * 10.0 ** e for e in decs for m in subs if lo * (1 - 1e-9) <= m * 10.0 ** e <= hi * (1 + 1e-9)]
        if len(ticks) >= 3:
            break
    a.set_major_locator(mpl.ticker.FixedLocator(ticks))
    a.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_locator(mpl.ticker.LogLocator(base=10.0, subs=tuple(float(i) for i in range(2, 10))))
    a.set_minor_formatter(mpl.ticker.NullFormatter())


def _log_lim_tight(arrays, pad_frac=0.025, snap_dec=0.03):
    """Limits of a log axis around the positive values of arrays, not rounded to decades.
    An end within snap_dec decades of a round value (_NICE) moves out to it and can then carry a tick label."""
    v = np.concatenate([np.ravel(np.asarray(a, float)) for a in arrays])
    v = v[np.isfinite(v) & (v > C.LOG_CUT)]
    lo, hi = math.log10(float(v.min())), math.log10(float(v.max()))
    pad = max(0.02, pad_frac * max(hi - lo, 1.0))
    lo, hi = lo - pad, hi + pad
    nice = sorted(math.log10(m) + e for e in range(math.floor(lo) - 1, math.ceil(hi) + 2) for m in _NICE)
    up = [n for n in nice if hi <= n <= hi + snap_dec]
    dn = [n for n in nice if lo - snap_dec <= n <= lo]
    return 10.0 ** (dn[-1] if dn else lo), 10.0 ** (up[0] if up else hi)


# ---- setup ----
# map_grid margins and the strip for the parameter box (box_width) [in]
SETUP = dict(left=0.36, right=0.66, top=0.40, bottom=0.45, box_width=0.84, wspace=0.10)
LINE1_PT = 4.0  # baseline of the first text line above a panel [pt]
LINE2_PT = 16.5  # baseline of the second line [pt]
ARROW_IN = 0.32  # length of the gravity arrow [in]
# at the lower (Y_h = 0) and upper (Y_h = 1) end of the color bar
BAR_NOTES = ("light", "heavy")
BAR_NOTE_GAP_PT = 1.5  # gap between the notes and the end tick labels [pt]


def _bar_end_notes(fig, cax):
    """Write BAR_NOTES below and above the color bar cax, clear of the end tick labels."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bar = cax.bbox
    lo, hi = sorted(cax.yaxis.get_view_interval())
    tol = 1e-9 * max(1.0, hi - lo)
    up = down = 0.0  # overhang of the tick labels beyond the bar [px]
    for tk in cax.yaxis.get_major_ticks():
        if not lo - tol <= tk.get_loc() <= hi + tol:  # ticks outside the bar are not drawn
            continue
        for t in (tk.label1, tk.label2):
            if t.get_visible() and t.get_text():
                bb = t.get_window_extent(r)
                up, down = max(up, bb.y1 - bar.y1), max(down, bar.y0 - bb.y0)
    px = fig.dpi / 72.0
    kw = dict(xycoords="axes fraction", textcoords="offset points", ha="center", fontsize=C.FS["note"],
              color="k", annotation_clip=False)
    cax.annotate(BAR_NOTES[0], xy=(0.5, 0.0), xytext=(0.0, -(down / px + BAR_NOTE_GAP_PT)), va="top", **kw)
    cax.annotate(BAR_NOTES[1], xy=(0.5, 1.0), xytext=(0.0, up / px + BAR_NOTE_GAP_PT), va="bottom", **kw)


def _setup_figure(cases):
    """Initial Y_h maps with one color bar and the parameter box.
    cases = [(phys, fields), (phys, fields)] of the single mode and the multi-mode interface."""
    (one, f1), (mm, f2) = cases
    fig, axs, cax = C.map_grid(1, 2, one, **SETUP)
    a1, a2 = axs[0]
    vmin, vmax = C.Y_LIM
    for ax, f in ((a1, f1), (a2, f2)):
        mesh = C.draw_map(ax, f["x"], f["y"], f["Y"], cmap=C.Y_CMAP, vmin=vmin, vmax=vmax)
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_ticks(list(C.Y_TICKS))
    cb.set_label(C.LABELS["Y"])
    cb.ax.tick_params(labelsize=C.FS["tick"])
    _bar_end_notes(fig, cb.ax)
    fs_note, fs_title, fs_panel = C.FS["note"], C.FS["title"], C.FS["panel"]
    kw = dict(xycoords="axes fraction", textcoords="offset points", va="baseline", annotation_clip=False)
    # second line: panel letter and title
    p1 = C.box_lines(one, keys=("nm", "a"), notes=())[0]
    p2 = C.box_lines(mm, keys=("nm", "a"), notes=())[0]
    for ax, letter, title in ((a1, "(a)", ", ".join(p1)), (a2, "(b)", p2[0])):
        ax.annotate(letter, xy=(0.0, 1.0), xytext=(0.0, LINE2_PT), ha="left", fontsize=fs_panel, **kw)
        ax.annotate(title, xy=(0.5, 1.0), xytext=(0.0, LINE2_PT), ha="center", fontsize=fs_title, **kw)
    # first line of the right panel: mode amplitudes
    a2.annotate(p2[1], xy=(0.5, 1.0), xytext=(0.0, LINE1_PT), ha="center", fontsize=fs_title, **kw)
    # first line of the left panel: wall condition at both ends, gravity arrow between them
    wall = r"wall: $u = 0$"
    for xx, ha in ((0.0, "left"), (1.0, "right")):
        a1.annotate(wall, xy=(xx, 1.0), xytext=(0.0, LINE1_PT), ha=ha, fontsize=fs_note, **kw)
    fig.canvas.draw()
    pw = a1.bbox.width / fig.dpi
    w_g = C.text_width("gravity", "note")
    gap = 2.0 / 72.0
    group = ARROW_IN + gap + w_g
    x0 = 0.5 * (pw - group)  # centered between the wall notes
    a1.annotate("gravity", xy=((x0 + ARROW_IN + gap) / pw, 1.0), xytext=(0.0, LINE1_PT), ha="left",
                fontsize=fs_note, **kw)
    y_arr = _pt_above(a1, LINE1_PT + 2.4)  # middle of the x-height of the note
    a1.annotate("", xy=(x0 / pw, y_arr), xytext=((x0 + ARROW_IN) / pw, y_arr), xycoords="axes fraction",
                textcoords="axes fraction", annotation_clip=False, zorder=5,
                arrowprops=dict(arrowstyle="-|>", fc="white", ec="k", lw=1.0, mutation_scale=9, shrinkA=0,
                                shrinkB=0))
    params, notes = C.box_lines(one, keys=("At", "g", "Delta", "Re"), notes=("miscible",))
    C.param_box(a2, params=params, notes=notes, prefer=(), fallback="margin")  # in the strip
    return fig


def fig_setup(ctx):
    """Initial mass fraction of the single-mode and multi-mode interfaces, with gravity, walls, and parameters."""
    C.use_style()
    from .. import rtdiag as R
    from ..physics import Physics
    one = Physics(modes=[list(m) for m in R.IC_CASES["single"]])
    mm = Physics(modes=[list(m) for m in R.IC_CASES["mm"]])
    return _setup_figure([(one, C.exact_fields(one, 280)), (mm, C.exact_fields(mm, 280))])


# ---- loss history ----
def _loss_run(name):
    """Label, color, log, and weighting of a training (key of common.RUNS)."""
    rd = C.run_path(name)
    cfg = C.load_config(rd)
    key = C.RUN_KEYS[name]
    return {"label": C.SOLVER_LABELS[key], "color": C.FWD_COLORS[key], "log": C.read_log(rd / "log.csv"),
            "weighting": cfg.train.weighting, "switch_epoch": float(cfg.train.switch_epoch)}


def loss_shares(log):
    """Weighted shares omega_i L_i / sum_j omega_j L_j of the PDE, IC, and BC terms."""
    parts = {k: np.asarray(log[w], float) * np.asarray(log[k], float) for k, w in COMP_WEIGHTS.items()}
    tot = sum(parts.values())
    return {k: v / np.where(tot > 0, tot, np.nan) for k, v in parts.items()}


def _loss_figure(runs):
    """Loss terms and weighted shares against epoch for the trainings of _loss_run.
    Terms that never exceed common.LOG_CUT are left out, such as the IC and BC terms of a hard IC."""
    fig, (al, ash) = plt.subplots(1, 2, figsize=C.FIGSIZE["wide"])
    arrays, e_max = [], 0.0
    for r in runs:
        lg = r["log"]
        ep = np.asarray(lg["epoch"], float)
        e_max = max(e_max, float(ep.max()))
        gone = set()
        for k in ("total", "pde", "ic", "bc"):
            v = np.asarray(lg[k], float)
            if not np.any(v > C.LOG_CUT):
                gone.add(k)
                continue
            vv = np.where(v > C.LOG_CUT, v, np.nan)
            if k == "total":
                al.plot(ep, vv, color=r["color"], ls="-", lw=LW_TOTAL, alpha=ALPHA_TOTAL, zorder=1.8,
                        solid_capstyle="butt")
            else:
                al.plot(ep, vv, color=r["color"], ls=C.COMP_LS[k], lw=LW_COMP, zorder=2.0)
            arrays.append(vv)
        sh = loss_shares(lg)
        for k in ("pde", "ic", "bc"):
            if k not in gone:
                ash.plot(ep, sh[k], color=r["color"], ls=C.COMP_LS[k], lw=LW_COMP)
    x_hi = math.ceil((e_max + 1.0) / 100.0) * 100.0  # just after the last epoch, 3999 -> 4000
    for ax in (al, ash):
        ax.set_xlim(0.0, x_hi)
        ax.set_xlabel(C.LABELS["epoch"])
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(1000.0))
    C.set_log_lim(al, arrays, axis="y", max_labels=6, pad_dec=0.1)
    ash.set_ylim(-0.03, 1.05)
    al.set_ylabel(C.LABELS["loss"])
    ash.set_ylabel(C.LABELS["share"])
    handles = [C.sample(r["label"], color=r["color"]) for r in runs]
    handles += [C.sample(COMP_NAMES["total"], lw=LW_TOTAL, alpha=ALPHA_TOTAL, solid_capstyle="butt")]
    handles += [C.sample(COMP_NAMES[k], ls=C.COMP_LS[k], lw=LW_COMP) for k in ("pde", "ic", "bc")]
    C.finish_grid(fig, (al, ash), handles, ncol=len(handles), **GRID_PADS)
    switches = sorted({r["switch_epoch"] for r in runs if r["weighting"] == "two_stage"
                       and r["switch_epoch"] < float(np.max(r["log"]["epoch"]))})
    for k, E in enumerate(switches):
        C.mark_event(al, E, "weights" if k == 0 else None)
        C.mark_event(ash, E)
    return fig


def fig_loss_history(ctx):
    """Loss terms and weighted loss shares against epoch for the baseline, soft-IC, and hard-IC solvers."""
    C.use_style()
    return _loss_figure([_loss_run(n) for n in LOSS_RUNS])


# ---- initial state ----
X_WIN = 2.0  # half width of the window around x = L_x/2
INITIAL_SIZE = (7.0, 5.4)  # [in]
ILES_MS = 3.5  # iLES circles [pt], since a line would vanish under the exact curve
ILES_EVERY = 0.06  # spacing of the circles as a fraction of the axes diagonal
ILES_ZORDER = 7  # above the exact curve
ILES_EDGE = 0.015  # no circles within this fraction of the x range from the side spines
# N_pts of the iLES
ILES_GRIDS = (280,)


def _t0_index(c):
    i = C.snapshot_index(c, 0.0, key="t")
    if i is None:
        raise C.NeedsData(f"t = 0 in the series of {c.name}")
    return i


def interface_height(x, Y, Lx):
    """Column height eta(y) = L_x - int Y_h dx [ny] of the heavy-fluid mass fraction Y [nx, ny] (trapezoid rule).
    Y_h keeps the first and last values out to the walls when the nodes stop short of them."""
    x, Y = np.asarray(x, float), np.asarray(Y, float)
    return Lx - (C.R.trapz(Y, x, axis=0) + x[0] * Y[0] + (Lx - x[-1]) * Y[-1])


def _initial_figure(cases, phys, exact, iles, y0):
    """State at t = 0 of the neural solvers (cases) and the iLES against the exact one (common.exact_record).
    y0 maps a case name, or 'exact', to the field (x, y, Y_h [nx, ny])."""
    xe, _, pe, _, _ = exact
    Lx, gx = phys.Lx, phys.gx
    fig, axs = plt.subplots(2, 3, figsize=INITIAL_SIZE)
    # density, Y_h, and Theta above velocity, interface, and residual
    (ar, aY, aT), (au, ae, ap) = axs
    zero_u = []
    u_arrays = []

    def eta_of(name):
        x0, yy, Y = y0[name]
        yy = np.asarray(yy, float)
        e = interface_height(x0, Y, Lx) - 0.5 * Lx
        return yy, e  # open at y = L_y, since the baseline interface is not periodic

    x_lims = {ar: (0.0, Lx), ap: (0.0, Lx), aY: (0.5 * Lx - X_WIN, 0.5 * Lx + X_WIN),
              aT: (0.5 * Lx - X_WIN, 0.5 * Lx + X_WIN), ae: (0.0, phys.Ly)}

    def draw(ax, x, v, c, kw):
        """Draw a curve, or iLES circles clear of the side spines."""
        x, v = np.asarray(x, float), np.asarray(v, float)
        if c.kind == "iles":
            lo, hi = x_lims[ax]
            sel = (x >= lo + ILES_EDGE * (hi - lo)) & (x <= hi - ILES_EDGE * (hi - lo))
            x, v = x[sel], v[sel]
        return ax.plot(x, v, **kw)

    iles_rows = []  # (x, residual, case, style) for the right twin axis
    for c in list(cases) + list(iles):
        i = _t0_index(c)
        d = c.d
        x = np.asarray(d["x"], float)
        Xb, Th = C.comp_profiles(d, i=i)
        if c.kind == "iles":
            kw = dict(color=c.color, ls="none", marker="o", ms=ILES_MS, mec=c.color, mfc=c.color, mew=0.0,
                      markevery=ILES_EVERY, zorder=ILES_ZORDER)
        else:
            kw = dict(color=c.color, lw=C.LW["data"], zorder=2.0)
        draw(ar, x, d["rho_bar"][i], c, kw)
        draw(aY, x, Xb, c, kw)
        draw(aT, x, Th, c, kw)
        r = C.hydro_residual(x, d["p_bar"][i], d["rho_bar"][i], gx)
        if c.kind == "iles":  # much smaller residual, drawn on a right twin axis
            iles_rows.append((x, r, c, kw))
        else:
            draw(ap, x, r, c, kw)
        if c.name in y0:
            draw(ae, *eta_of(c.name), c, kw)
        if c.kind == "iles":
            zero_u.append("iLES")
            continue
        xs, us = C.spurious_velocity(d, c.phys, 0.0)
        if not np.any(us > 0):
            zero_u.append({"hard": "hard IC"}.get(c.key, c.label))
            continue
        au.plot(xs, np.where(us > 0, us, np.nan), **kw)
        u_arrays.append(us)
    Xe, The = C.comp_profiles(pe)
    kw = C.exact_kw()
    ar.plot(xe, pe["rho_bar"], **kw)
    aY.plot(xe, Xe, **kw)
    aT.plot(xe, The, **kw)
    ap.plot(xe, C.hydro_residual(xe, pe["p_bar"], pe["rho_bar"], gx), **kw)
    ae.plot(*eta_of("exact"), **kw)
    if iles_rows:
        lo, hi = x_lims[ap]
        shown = [np.where((x >= lo + ILES_EDGE * (hi - lo)) & (x <= hi - ILES_EDGE * (hi - lo)), r, np.nan)
                 for x, r, _, _ in iles_rows]
        twin_lim, twin_ticks = C.resid_twin_lim(shown)
        twin = C.resid_twin(ap, lim=twin_lim, ticks=twin_ticks)
        x_lims[twin] = x_lims[ap]
        for x, r, c, ikw in iles_rows:
            draw(twin, x, r, c, ikw)
    # axes
    for ax in (ar, ap, au):
        ax.set_xlim(0.0, Lx)
        ax.set_xlabel(C.LABELS["height"])
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(2.0))
    for ax in (aY, aT):
        ax.set_xlim(0.5 * Lx - X_WIN, 0.5 * Lx + X_WIN)
        ax.set_xlabel(C.LABELS["height"])
        ax.set_ylim(-0.02, 1.02)  # keeps curves at 0 and 1 off the spines
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(1.0))
    ae.set_xlim(0.0, phys.Ly)
    ae.set_xlabel(C.LABELS["lateral"])
    ae.xaxis.set_major_locator(mpl.ticker.MultipleLocator(2.0))
    for ax in (ar, ae):
        C.auto_lim(ax, pad=0.06)
    ap.set_ylim(*C.RESID_LIM)  # larger residuals are clipped
    ap.set_yticks(list(C.RESID_TICKS))
    ar.set_ylabel(C.LABELS["rho_bar"])
    aY.set_ylabel(C.LABELS["Xbar"])
    aT.set_ylabel(C.LABELS["Theta"])
    ap.set_ylabel(C.LABELS_DEF.get("resid_n", C.LABELS["resid_n"]))
    ae.set_ylabel(C.LABELS["eta"])
    au.set_ylabel(C.LABELS["uspur"])
    lim = C.log_limits(u_arrays, pad_dec=0.1) if u_arrays else None
    if lim is not None:
        C.set_log_lim(au, [np.array(lim)], axis="y", max_labels=5, pad_dec=0.0, quarter=False)
    handles = [C.sample(c.label, color=c.color) for c in cases]
    handles += [C.sample(c.label, color=c.color, ls="none", marker="o", ms=ILES_MS, mfc=c.color, mew=0.0) for c in iles]
    handles.append(C.exact_sample("exact"))
    C.finish_grid(fig, axs, handles, ncol=len(handles), gaps="each", **GRID_PADS)
    C.def_labels([(aT, "Theta"), (ap, "resid_n")])
    if zero_u:
        _zero_note(au, ", ".join(zero_u) + r": $\mathbf{u} = 0$", lim)
    return fig


NOTE_PREFER = ("lower right", "lower left", "upper right", "upper left", "center right", "center left")


def _zero_note(ax, note, lim, steps=4, step_dec=0.25):
    """Note on the log velocity panel for the cases with zero velocity, which the axis cannot show. It takes a free
    corner, else the lower limit drops by up to steps * step_dec decades to make room for one, else the margin."""
    lo, hi = lim if lim is not None else ax.get_ylim()
    for k in range(steps + 1):
        if k:
            C.set_log_lim(ax, [np.array([lo / 10.0 ** (step_dec * k), hi])], axis="y", max_labels=5, pad_dec=0.0,
                          quarter=False)
            C.relayout(ax.figure)
        if C.param_box(ax, params=(), notes=(note,), prefer=NOTE_PREFER, fallback=None)[0] is not None:
            return
    C.param_box(ax, params=(), notes=(note,), prefer=(), fallback="margin")


def _iles_t0(phys, log=print):
    """iLES cases and their initial fields {name: (x, y, Y_h)}."""
    iles = C.iles_cases(phys, "single", grids=ILES_GRIDS)
    y0 = {}
    for c in iles:
        f = C.iles_fields(c, 0.0, grids=ILES_GRIDS)
        if f is None:
            log(f"[initial_state] iLES {c.name}: no field dump at t = 0")
        else:
            y0[c.name] = (f["x"], f["y"], np.asarray(f["Yh"], float))
    return iles, y0


def fig_initial_state(ctx):
    """Mean profiles, spurious velocity, and interface at t = 0 of the neural solvers and the iLES."""
    C.use_style()
    cases = [C.load_case(n) for n in LOSS_RUNS]
    phys = cases[0].phys
    iles, y0 = _iles_t0(phys, log=ctx.log)
    for c in cases:
        s = C.snapshot(c, "Y", 0.0)
        if s is None:
            raise C.NeedsData(f"Y_h snapshot at t = 0 of {c.name}")
        y0[c.name] = s
    f = C.exact_fields(phys, 560)
    y0["exact"] = (f["x"], f["y"], f["Y"])
    return _initial_figure(cases, phys, C.exact_record(phys), iles, y0)


# ---- linear growth ----
def _linear_figure(cols):
    """Amplitude a_m/a_0 and the ratio to cosh(gamma t) against time, one column per list of cases.
    a_m is the mode-m amplitude of the heavy-fluid column height, and a_0 the nominal initial value. Linear theory gives
    cosh(gamma t) for the diffuse interface (dashed) and cosh(sigma t) for a sharp one (dotted)."""
    fig, axs = plt.subplots(2, 2, figsize=C.FIGSIZE["grid2x2"], sharex="col")
    for j, cases in enumerate(cols):
        at, ab = axs[0, j], axs[1, j]
        phys = cases[0].phys
        m, a0 = C.dominant_mode(phys)
        for c in cases:
            mc, ac = C.dominant_mode(c.phys)
            if (mc, ac) != (m, a0):
                raise ValueError(f"main/linear_growth: {c.name} has (n_m, a_0) = {(mc, ac)}, column has {(m, a0)}")
        gam, sig = C.gamma_m(phys, m), C.sigma_m(phys, m)
        tau = C.time_scale(phys)
        t_max = max(float(c.d["t"][-1]) for c in cases)
        top, bot = [], []
        for c in cases:
            t = np.asarray(c.d["t"], float)
            r = np.asarray(c.d["mode_amp"][:, m], float) / a0
            q = r / np.cosh(gam * t)
            at.plot(t / tau, r, color=c.color, lw=C.LW["data"])
            ab.plot(t / tau, q, color=c.color, lw=C.LW["data"])
            top.append(r)
            bot.append(q)
        tt = np.linspace(0.0, t_max, 400)
        rc = C.ref_color(at)
        kw = dict(color=rc, lw=C.LW["ref"], gid="ref", zorder=6)
        at.plot(tt / tau, np.cosh(gam * tt), ls=C.LS["theory"], **kw)
        at.plot(tt / tau, np.cosh(sig * tt), ls=C.LS["sharp"], **kw)
        rcb = C.ref_color(ab)
        kwb = dict(kw, color=rcb)
        ab.axhline(1.0, ls=C.LS["theory"], **kwb)
        ab.plot(tt / tau, np.cosh(sig * tt) / np.cosh(gam * tt), ls=C.LS["sharp"], **kwb)
        top += [np.cosh(gam * tt), np.cosh(sig * tt)]
        bot += [np.ones(1), np.cosh(sig * tt) / np.cosh(gam * tt)]
        at.set_xlim(0.0, 1.005 * t_max / tau)
        at.set_yscale("log")
        at.set_ylim(*_log_lim_tight(top))
        _log_ticks_fine(at)
        v = np.concatenate([np.ravel(b) for b in bot])
        v = v[np.isfinite(v)]
        lo, hi = float(v.min()), float(v.max())
        pad = 0.04 * (hi - lo)
        ab.set_ylim(max(lo - pad, 0.0) if lo >= 0 else lo - pad, hi + pad)
        ab.set_xlabel(C.LABELS["time"])
        C.panel_title(at, rf"$a_0 = {a0:g}$")
    axs[0, 0].set_ylabel(C.LABELS["a4"])
    axs[1, 0].set_ylabel(C.LABELS["a4_ratio"])
    rc = C.ref_color(axs[0, 0])
    handles = [C.sample(lab, color=col) for lab, col in _unique_cases(cols)]
    handles += [C.sample(r"$\cosh(\gamma\, t)$", color=rc, ls=C.LS["theory"], lw=C.LW["ref"]),
                C.sample(r"$\cosh(\sigma\, t)$", color=rc, ls=C.LS["sharp"], lw=C.LW["ref"])]
    C.finish_grid(fig, axs, handles, ncol=len(handles), **GRID_PADS)
    phys = cols[0][0].phys
    params, notes = C.box_lines(phys, keys=("nm", "At", "Re"), notes=("miscible",))
    C.box_somewhere(axs.ravel(), params, notes)
    return fig


def _unique_cases(cols):
    """(label, color) of the cases, one per color."""
    seen, out = set(), []
    for cases in cols:
        for c in cases:
            if c.color not in seen:
                seen.add(c.color)
                out.append((c.label, c.color))
    return out


def fig_linear_growth(ctx):
    """Linear growth of mode 4 for two initial amplitudes against linear theory."""
    C.use_style()
    return _linear_figure([[C.load_case(n) for n in col] for col in LINEAR_COLS])


FIGURES = {
    "main/setup": fig_setup,
    "main/loss_history": fig_loss_history,
    "main/initial_state": fig_initial_state,
    "main/linear_growth": fig_linear_growth,
}
