"""Study figures: ablation of the enhancements, search over the network size, and optimizers with two activations.

The build_* functions draw from plain data, which the fig_* functions read from the caches and the run folders.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.transforms import ScaledTranslation, blended_transform_factory, offset_copy

from . import cache as K
from . import common as C

# ---- ablation of the enhancements ----

# row pitch [pt]
ROW_PT = 28.0
# distance between the last soft-IC row and the first hard-IC row [row pitches]
SEP_GAP = 1.5
# vertical marker offsets for one or three quantities per row [pt]
QTY_OFFSET_PT = {1: (0.0,), 3: (9.0, 0.0, -9.0)}
# (legend label, key, marker) of the quantities of a panel
ABL_IC = ((r"$\rho$", "rho", "o"), (r"$p$", "p", "s"), (r"$Y_h$", "Y", "^"))
ABL_BC = ((r"wall $u$", "u_wall", "o"), (r"wall $Y_h$", "Y_wall", "s"), ("periodic", "periodic", "^"))
ABL_ILES = ((r"$h$", "h", "o"), (r"$a_b$", "a_b", "s"), (r"$\bar{\Theta}$", "theta", "^"))
ILES_ERR_LABEL = r"Error $\varepsilon_\mathrm{iLES}$ [-]"
# grid N_pts of the reference simulation
ILES_GRID = 1120
# relative panel widths with the iLES panel
ABL_RATIOS_ILES = (0.95, 1.25, 0.85, 0.8, 1.2)
# color of the reference lines
ABL_REF_COLOR = "k"
# spacing of the iLES legend [font sizes]
ILES_LEG_KW = dict(handlelength=0.6, handletextpad=0.6, columnspacing=0.8)
# gap between the iLES legend and the marker on its left [pt]
ILES_LEG_GAP_PT = 3.0
# the iLES legend moves up only if it then starts this much further left [pt]
ILES_LEG_PREFER_PT = 2.0
# dpi for measuring the iLES legend (hinting widens text at low dpi)
OUT_DPI = 600


def ablation_rows(t_end: float = 20.0):
    """One dict per row of the chart from the cached metrics: label, run, path, soft (True for a soft IC), ic and bc
    (errors by quantity, None where a condition is not imposed), llf (L_PDE/L_f), and growth (a_4(t_end)/a_0)."""
    rows = []
    for label, rd in C.ABLATION:
        name = Path(rd).name
        m = C.cache_json(name, f"metrics_t{t_end:g}.json")
        ic, bc, imp = m.get("ic") or {}, m.get("bc") or {}, m.get("imposed") or {}
        rows.append({
            "label": label, "run": m.get("run", name), "path": rd, "soft": m.get("ansatz", "soft") == "soft",
            "ic": {"rho": ic.get("rho_rel"), "p": ic.get("p_rel"), "Y": ic.get("Y_rel")},
            "bc": {"u_wall": bc.get("u_wall"), "Y_wall": bc.get("Y_wall") if imp.get("Y_wall", True) else None,
                   "periodic": bc.get("periodic")},
            "llf": float(m["llf"]["ratio"]), "growth": float(m["growth"]["ratio"])})
    return rows


def _covers(t, t_end):
    """True if the times t cover [0, t_end]."""
    t = np.asarray(t, float)
    return bool(t.size) and t[0] <= 1e-9 and t[-1] >= t_end - 1e-9


def _value_at(t, y, t0):
    """y at time t0 by linear interpolation. Raises ValueError outside the record."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    if not (t.size and t[0] - 1e-9 <= t0 <= t[-1] + 1e-9):
        raise ValueError(f"t = {t0:g} lies outside the record [{t[0] if t.size else math.nan:g}, "
                         f"{t[-1] if t.size else math.nan:g}]")
    return float(np.interp(t0, t, y))


def _iles_reference(phys, t_end, grid=ILES_GRID, log=print):
    """The single-mode iLES on the given grid with the standard setup and finite data on [0, t_end], or None."""
    for c in C.iles_cases(phys, "single", grids=(grid,)):
        if c.variant:
            log(f"[study] iLES {c.name}: other interface thickness or CFL, no iLES panel")
            continue
        if not _covers(c.d["t"], t_end):
            log(f"[study] iLES {c.name}: does not cover [0, {t_end:g}], no iLES panel")
            continue
        s = C.comp_series(c.d, c.phys, t_end=t_end)
        bad = [k for k in ("h", "theta") if not np.all(np.isfinite(np.asarray(s[k], float)))]
        bad += [] if np.isfinite(np.asarray(s["a_b"], float)).any() else ["a_b"]
        if bad:
            log(f"[study] iLES {c.name}: {', '.join(bad)} not finite on [0, {t_end:g}], no iLES panel")
            continue
        return c
    return None


def ablation_iles(rows, t_end: float = 20.0, grid: int = ILES_GRID, log=print):
    """Relative rms errors of h, a_b, and Theta-bar against iLES on [0, t_end].

    Returns one error dict per row, the iLES a_4(t_end)/a_0, and N_pts, or three None without a usable simulation."""
    phys = C.load_config(C.run_path(rows[0]["path"])).physics
    ref = _iles_reference(phys, t_end, grid, log)
    if ref is None:
        return None, None, None
    rs = C.comp_series(ref.d, ref.phys, t_end=t_end)
    rt = np.asarray(rs["t"], float)
    out, coarse = [], []
    for row in rows:
        d, _ = C.load_eval(row["path"])
        s = C.comp_series(d, C.load_config(C.run_path(row["path"])).physics, t_end=t_end)
        if s["tips_n_pts"] is None:
            coarse.append(row["label"])
        tt = np.asarray(s["t"], float)
        if not _covers(tt, t_end):
            raise ValueError(f"supp/ablation: {row['label']} ({row['run']}) does not cover [0, {t_end:g}]")
        e = {}
        for k in ("h", "a_b", "theta"):
            f = np.interp(tt, rt, np.asarray(rs[k], float))
            g = np.asarray(s[k], float)
            ok = np.isfinite(f) & np.isfinite(g)
            e[k] = (float(np.sqrt(np.mean((g[ok] - f[ok]) ** 2)) / max(float(np.sqrt(np.mean(f[ok] ** 2))), 1e-30))
                    if ok.any() else float("nan"))
        out.append(e)
    if coarse:
        log(f"[study] cache tips_ablation missing for {', '.join(coarse)}: a_b from the coarser grid of eval.npz")
    a_ref = None
    if "mode_amp" in ref.d:
        m, a0 = C.dominant_mode(ref.phys)
        a_ref = _value_at(ref.d["t"], np.asarray(ref.d["mode_amp"], float)[:, m], t_end) / a0
    return out, a_ref, C._grid_of_name(ref.name)


def _row_positions(rows):
    """y of every row (one unit apart, the last row at 0) and of the separators above the hard-IC rows."""
    y, out, seps = 0.0, [], []
    for i, r in enumerate(rows):
        if i > 0:
            if rows[i - 1]["soft"] and not r["soft"]:
                seps.append(y - 0.5 * SEP_GAP)
                y -= SEP_GAP
            else:
                y -= 1.0
        out.append(y)
    lo = out[-1]
    return [v - lo for v in out], [s - lo for s in seps]


def _vals(rows, get):
    out = []
    for r in rows:
        v = get(r)
        out.append(np.nan if v is None else float(v))
    return np.asarray(out, float)


def _text_free(ax, text, cands):
    """Small text at the first free candidate (xy, xycoords, offset [pt], ha, va[, {'rotation': deg}]), else None."""
    fs = C.FS["note"]
    t = ax.annotate(text, xy=cands[0][0], xycoords=cands[0][1], xytext=(0.0, 0.0), textcoords="offset points",
                    fontsize=fs, color="k", annotation_clip=False)
    groups = []  # consecutive candidates of one rotation
    for cand in cands:
        rot = float((cand[5] if len(cand) > 5 else {}).get("rotation", 0.0))
        if groups and groups[-1][0] == rot:
            groups[-1][1].append(tuple(cand[:5]))
        else:
            groups.append((rot, [tuple(cand[:5])]))
    for rot, spots in groups:
        t.set_rotation(rot)  # ha and va refer to the turned box
        if C._try_spots(ax, t, spots):
            return t
    t.remove()
    return None


# label spots by preferred side: top or bottom (t, b), right or left of the line (r, l)
_VORDER = {None: ("tr", "tl", "br", "bl"), "right": ("tr", "br", "tl", "bl"), "left": ("tl", "bl", "tr", "br")}


def _vlabel(ax, x, text, side=None, gap_pt: float = 2.0):
    """Label the vertical line at x at the first free spot, upright or turned along the line, else above the axes."""
    c = C.TEXT_CLEAR_PT
    coords = ("data", "axes fraction")
    spot = {"tr": ((x, 1.0), (gap_pt, -c), "left", "top"), "tl": ((x, 1.0), (-gap_pt, -c), "right", "top"),
            "br": ((x, 0.0), (gap_pt, c), "left", "bottom"), "bl": ((x, 0.0), (-gap_pt, c), "right", "bottom")}
    order = _VORDER[side]
    groups = [order] if side is None else [order[:2], order[2:]]  # preferred side first
    cands = []
    for g in groups:
        cands += [(spot[k][0], coords) + spot[k][1:] for k in g]
        cands += [(spot[k][0], coords) + spot[k][1:] + ({"rotation": 90.0},) for k in g]
    t = _text_free(ax, text, cands)
    return t if t is not None else C.vline_label(ax, x, text, order=order, gap_pt=gap_pt)


def _decades_fit(ax, exps, gap_pt=2.5):
    """True if the labels 10^e, e in exps, fit along the x axis with gaps of at least gap_pt [pt]."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    fs = mpl.rcParams["xtick.labelsize"]
    spans = []
    for e in exps:
        t = mpl.text.Text(0, 0, rf"$\mathdefault{{10^{{{e}}}}}$", fontsize=fs)
        t.set_figure(fig)
        w = t.get_window_extent(r).width
        xc = ax.transData.transform((10.0 ** e, 1.0))[0]
        spans.append((xc - 0.5 * w, xc + 0.5 * w))
    g = gap_pt * fig.dpi / 72.0
    return all(b[0] - a[1] >= g for a, b in zip(spans[:-1], spans[1:]))


def _decade_ticks(ax, steps=(1, 2, 3, 4, 5, 6), anchor=None, subs=True):
    """Label every n-th decade of a log x axis, counted from anchor (default: the top decade).

    n is the first of `steps` whose labels fit. Minor ticks mark the other decades or, with subs and n = 1, 2 to 9."""
    lo, hi = sorted(ax.get_xlim())
    d0, d1 = math.ceil(math.log10(lo) - 1e-9), math.floor(math.log10(hi) + 1e-9)
    anchor = d1 if anchor is None else int(anchor)
    for step in steps:
        major = [e for e in range(d0, d1 + 1) if (e - anchor) % step == 0]
        if len(major) <= 2 or _decades_fit(ax, major):
            break
    ax.xaxis.set_major_locator(mpl.ticker.FixedLocator([10.0 ** e for e in major]))
    ax.xaxis.set_major_formatter(mpl.ticker.LogFormatterSciNotation())
    if subs and step == 1:
        ax.xaxis.set_minor_locator(mpl.ticker.LogLocator(base=10.0, subs=tuple(float(i) for i in range(2, 10))))
    else:
        ax.xaxis.set_minor_locator(mpl.ticker.FixedLocator([10.0 ** e for e in range(d0 - 1, d1 + 2)
                                                            if e not in major]))
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())


def _ablation_xlim(ax, arrays, floor):
    """Set and return the log x limits of a panel. A limit on a whole decade moves out by a quarter decade."""
    lo, hi = (math.log10(v) for v in C.log_limits(arrays, floor=C.FLOOR if floor else None))
    if floor:
        lo = math.log10(C.FLOOR) - 1.5
    if abs(lo - round(lo)) < 0.05:
        lo -= 0.25
    if abs(hi - round(hi)) < 0.05:
        hi += 0.25
    ax.set_xscale("log")
    ax.set_xlim(10.0 ** lo, 10.0 ** hi)
    return 10.0 ** lo, 10.0 ** hi


def _turned_width(fig, text):
    """Room [pt] beside a line for text turned along it."""
    t = mpl.text.Text(0, 0, text, fontsize=C.FS["note"], rotation=90.0)
    t.set_figure(fig)
    return 2.0 + t.get_window_extent(fig.canvas.get_renderer()).width * 72.0 / fig.dpi + C.TEXT_CLEAR_PT + 1.0


def _ensure_room(ax, x, need_pt):
    """Widen the log x axis to the right until need_pt [pt] lie between x and the spine. Returns True if it changed."""
    fig = ax.figure
    fig.canvas.draw()
    W = ax.bbox.width * 72.0 / fig.dpi
    lo, hi = (math.log10(v) for v in ax.get_xlim())
    lx = math.log10(float(x))
    if (hi - lx) / (hi - lo) * W >= need_pt:
        return False
    f = min(need_pt / W, 0.5)
    hi = (lx - f * lo) / (1.0 - f)
    if abs(hi - round(hi)) < 0.05:
        hi += 0.25
    ax.set_xlim(10.0 ** lo, 10.0 ** hi)
    return True


def _ensure_pitch(fig, ax, min_pt=ROW_PT, max_iter=6, tol_pt=0.1):
    """Set the figure height so that one y unit of ax measures min_pt [pt] after the layout."""
    for _ in range(max_iter):
        fig.canvas.draw()
        lo, hi = ax.get_ylim()
        pitch = ax.bbox.height * 72.0 / fig.dpi / (hi - lo)
        if min_pt - 1e-3 <= pitch <= min_pt + tol_pt:
            break
        W, H = fig.get_size_inches()
        fig.set_size_inches(W, H + (min_pt - pitch) * (hi - lo) / 72.0 + 0.005)
        C.relayout(fig)


def _iles_legend(ax, handles, title, ys, vals, y_sep):
    """Legend of the iLES panel below the separator at y_sep, beside the markers of the hard-IC rows and as far left as
    they allow. It may hang over the right spine."""
    fig = ax.figure
    kw = dict(handles=handles, loc="lower left", ncol=len(handles), borderaxespad=0.0, title=title,
              title_fontsize=C.FS["legend"], **ILES_LEG_KW)
    trial = plt.figure(figsize=(3.0, 2.0), dpi=OUT_DPI)
    leg = trial.add_axes([0.0, 0.0, 1.0, 1.0]).legend(**kw)
    trial.canvas.draw()
    h = leg.get_window_extent(trial.canvas.get_renderer()).height * 72.0 / OUT_DPI
    plt.close(trial)
    fig.canvas.draw()
    rad = 0.5 * (mpl.rcParams["lines.markersize"] + mpl.rcParams["lines.markeredgewidth"])
    y0 = ax.get_ylim()[0]
    pts = [(float(x), (y - y0) * ROW_PT + dy) for v, dy in zip(vals, QTY_OFFSET_PT[len(vals)])
           for x, y in zip(v, ys) if x > 0]
    spots = []  # (left end [pt], bottom [pt], x of the marker on the left)
    for b in np.arange(C.TEXT_CLEAR_PT, (y_sep - y0) * ROW_PT - C.TEXT_CLEAR_PT - h + 1e-6, 0.5):
        x = max(x for x, y in pts if y + rad > b - 1.0 and y - rad < b + h + 1.0)
        spots.append((ax.transData.transform((x, 1.0))[0] * 72.0 / fig.dpi, b, x))
    left = min(s[0] for s in spots)
    _, b, x = next(s for s in spots if s[0] <= left + ILES_LEG_PREFER_PT)
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    tr += ScaledTranslation((rad + ILES_LEG_GAP_PT) / 72.0, b / 72.0, fig.dpi_scale_trans)
    ax.legend(**kw).set_bbox_to_anchor((x, 0.0), transform=tr)


def _two_line(label):
    """The label in two lines, broken before the symbol or the unit."""
    for sep in (" $", " ["):
        i = label.find(sep)
        if i > 0:
            return label[:i] + "\n" + label[i + 1:]
    return label


def _fit_xlabels(fig, specs):
    """Set the x labels [(ax, label)], each in two lines if one line is wider than the axes."""
    for ax, label in specs:
        ax.set_xlabel(label)
    C.relayout(fig)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    changed = False
    for ax, label in specs:
        if ax.xaxis.label.get_window_extent(r).width > ax.bbox.width:
            ax.set_xlabel(_two_line(label))
            changed = True
    if changed:
        C.relayout(fig)


def build_ablation(rows, iles_err=None, iles_a=None, iles_grid=None):
    """Dot chart of the ablation rows. The iles_* arguments come from ablation_iles (None: no iLES panel)."""
    C.use_style()
    has_iles = iles_err is not None
    ys, seps = _row_positions(rows)
    ys = np.asarray(ys, float)
    panels = [
        ("ic", C.LABELS["ic_err"], [(lab, (lambda r, k=k: r["ic"][k]), mk) for lab, k, mk in ABL_IC], True),
        ("bc", C.LABELS["bc_err"], [(lab, (lambda r, k=k: r["bc"][k]), mk) for lab, k, mk in ABL_BC], True),
        ("llf", C.LABELS["llf"], [(None, lambda r: r["llf"], "o")], False),
        ("growth", C.LABELS["growth20"], [(None, lambda r: r["growth"], "o")], False),
    ]
    if has_iles:
        err = {id(r): e for r, e in zip(rows, iles_err)}
        panels.append(("iles", ILES_ERR_LABEL,
                       [(lab, (lambda r, k=k: err[id(r)].get(k)), mk) for lab, k, mk in ABL_ILES], False))
    ncol = len(panels)
    # room beyond the end rows: marker offset, half an open marker, tick, and 1.5 pt
    tick = mpl.rcParams["xtick.major.size"]
    margin = (max(QTY_OFFSET_PT[3]) + 0.5 * (C.open_ms() + C.OPEN_MEW) + tick + 1.5) / ROW_PT
    ylim = (float(ys.min()) - margin, float(ys.max()) + margin)
    H0 = (ylim[1] - ylim[0]) * ROW_PT / 72.0 + 0.85
    ratios = list(ABL_RATIOS_ILES) if has_iles else [1.0] * ncol
    fig, axs = plt.subplots(1, ncol, sharey=True, figsize=(C.WIDTH_DOUBLE, H0), gridspec_kw={"width_ratios": ratios})
    axs = list(np.atleast_1d(axs))
    handles = {}
    allv = {}
    for ax, (key, xl, qty, floor) in zip(axs, panels):
        offs = QTY_OFFSET_PT[len(qty)]
        vals = []
        for (lab, get, mk), dy in zip(qty, offs):
            v = _vals(rows, get)
            tr = offset_copy(ax.transData, fig=fig, x=0.0, y=dy, units="points")
            if floor:
                C.floor_markers(ax, v, ys, marker=mk, label=False, transform=tr)
            else:
                ok = np.isfinite(v)
                ax.plot(v[ok], ys[ok], ls="none", marker=mk, color="k", mec="k", mfc="k", transform=tr)
            vals.append(v)
            if lab is not None:
                handles.setdefault(key, []).append(C.sample(lab, color="k", ls="none", marker=mk))
        if key == "growth" and iles_a is not None:
            vals.append(np.array([float(iles_a)]))
        allv[key] = vals
        ax.set_xlabel(xl)
    err_vals = allv["ic"] + allv["bc"]  # one error range for both panels

    def limits_and_ticks():
        for ax, (key, *_rest) in zip(axs, panels):
            floor = _rest[-1]
            lim = _ablation_xlim(ax, err_vals if floor else allv[key], floor)
            if floor:  # every fourth decade if the labels fit
                _decade_ticks(ax, steps=(4, 6, 12), anchor=round(math.log10(C.FLOOR)), subs=False)
            else:
                _decade_ticks(ax, subs=math.log10(lim[1] / lim[0]) < 5)

    limits_and_ticks()
    axs[0].set_ylim(*ylim)
    axs[0].set_yticks(list(ys))
    axs[0].set_yticklabels([r["label"] for r in rows])
    for ax in axs:
        ax.tick_params(axis="y", which="minor", left=False, right=False)
    iles_handles = handles.pop("iles", None)
    C.finish_grid(fig, axs, w_pad=0.5)
    _ensure_pitch(fig, axs[0])
    if iles_handles:
        _iles_legend(axs[-1], iles_handles, C.iles_label(iles_grid), ys, allv["iles"], min(seps))
        C.relayout(fig)  # room for the overhang
    limits_and_ticks()
    _fit_xlabels(fig, [(ax, p[1]) for ax, p in zip(axs, panels)])
    _ensure_pitch(fig, axs[0])
    for ax in axs:
        if getattr(ax, "_rt_floor", None) is not None:  # floor line of floor_markers
            ax._rt_floor.set_color(ABL_REF_COLOR)
        for s in seps:
            ax.axhline(s, color=ABL_REF_COLOR, ls="-", lw=C.LW["thin"], gid="ref", zorder=1.5)
    by = dict(zip([p[0] for p in panels], axs))
    a_llf = by["llf"]
    C.mark_event(a_llf, 0.5, None, ls=C.LS["pass"], lw=C.LW["ref"], color=ABL_REF_COLOR)
    C.mark_event(a_llf, 1.0, None, ls=C.LS["frozen"], lw=C.LW["ref"], color=ABL_REF_COLOR)
    a_gr = by["growth"]
    C.mark_event(a_gr, 1.0, None, ls=C.LS["no_growth"], lw=C.LW["ref"], color=ABL_REF_COLOR)
    if iles_a is not None:
        C.mark_event(a_gr, float(iles_a), None, ls=C.LS["iles"], lw=C.LW["ref"], color=ABL_REF_COLOR)
    _vlabel(a_llf, 0.5, "pass")
    _vlabel(a_llf, 1.0, "frozen")
    # the two labels go to the outer sides of their lines
    side_iles = None if iles_a is None else ("right" if float(iles_a) >= 1.0 else "left")
    side_ng = {"right": "left", "left": "right"}.get(side_iles)
    if iles_a is not None:
        text, xr = ("iLES", float(iles_a)) if side_iles == "right" else ("no growth", 1.0)
        if _ensure_room(a_gr, xr, _turned_width(fig, text)):
            lo, hi = a_gr.get_xlim()
            _decade_ticks(a_gr, subs=math.log10(hi / lo) < 5)
    _vlabel(a_gr, 1.0, "no growth", side=side_ng)
    if iles_a is not None:
        _vlabel(a_gr, float(iles_a), "iLES", side=side_iles)
    # floor label beside the floor line, then the legend right of the line
    for ax, (key, *_r) in zip(axs, panels):
        if key not in handles:
            continue
        t = C.vline_label(ax, C.FLOOR, C.FLOOR_TEXT, order=("tr", "br"))
        lo, hi = (math.log10(v) for v in ax.get_xlim())
        x0 = max(0.0, (math.log10(C.FLOOR) - lo) / (hi - lo))
        fig.canvas.draw()
        bb = t.get_window_extent(fig.canvas.get_renderer())
        top_txt = ax.transAxes.inverted().transform((bb.x0, bb.y0))[1]
        y1 = top_txt if 0.5 < top_txt < 1.0 else 1.0  # label at the top: legend below it
        C.legend(ax, handles[key], prefer=("upper left", "center left", "lower left", "upper center", "center",
                                           "lower center", "upper right", "lower right"), fallback=None,
                 bbox_to_anchor=(x0, 0.0, 1.0 - x0, y1), bbox_transform=ax.transAxes, handlelength=1.0,
                 handletextpad=0.4)
    return fig


def fig_ablation(ctx):
    """IC and BC errors, PDE residual, growth, and error against iLES for each enhancement and for the hard IC."""
    rows = ablation_rows(20.0)
    iles_err, iles_a, grid = ablation_iles(rows, 20.0, log=ctx.log)
    return build_ablation(rows, iles_err, iles_a, iles_grid=grid)


# ---- search over the network size ----
BO_WIDTHS = (32, 96, 128, 192, 256)
DEFAULT_ARCH = (128, 8)  # width and depth of the default network
# row spacing of the marker legend [font sizes]
BO_LEG_SPACING = 0.8
# distance of the legends from the spines [font sizes]
BO_LEG_PAD = 1.0


def bayesopt_data():
    """Trial history of the search over width and depth, and its validation at the full training budget."""
    hp, vp = K.BO_DIR / "history.json", K.BO_DIR / "validation.json"
    if not hp.exists():
        raise C.NeedsData(f"BO history {K._rel(hp)}")
    if not vp.exists():
        raise C.NeedsData("cache bo_validation (python -m rtpinn.figs.cache --only bo_validation)")
    return json.loads(hp.read_text())["history"], json.loads(vp.read_text())


def _arch(w, d):
    """Tick label of a network, for example 128×8."""
    return f"{int(w)}×{int(d)}"


_NICE = (0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 2.0, 3.0, 5.0)


def _nice_range(lo, hi):
    """The values of _NICE that enclose [lo, hi]."""
    a = max([v for v in _NICE if v <= lo * (1 + 1e-9)], default=lo)
    b = min([v for v in _NICE if v >= hi * (1 - 1e-9)], default=hi)
    return a, b


def build_bayesopt(hist, validation, default=DEFAULT_ARCH):
    """Trials of the search colored by the growth score J, J against the trial number, and J at both budgets."""
    C.use_style()
    hist = [h for h in hist if not h.get("failed")]
    W = np.array([h["width"] for h in hist], float)
    Dp = np.array([h["depth"] for h in hist], float)
    V = np.array([h["value"] for h in hist], float)
    init = np.array([str(h.get("stage", "")).startswith("init") for h in hist])
    fig = plt.figure(figsize=(C.WIDTH_DOUBLE, 2.8))
    # nested grid for the two panels that share J
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0])
    gbc = gs[0, 1].subgridspec(1, 2, width_ratios=[1.1, 1.0], wspace=0.09)
    aa = fig.add_subplot(gs[0, 0])
    ab = fig.add_subplot(gbc[0, 0])
    ac = fig.add_subplot(gbc[0, 1], sharey=ab)
    # search space
    vmin, vmax = _nice_range(float(V.min()), float(V.max()))
    norm = LogNorm(vmin=vmin, vmax=vmax)
    sc = None
    for sel, mk in ((init, "o"), (~init, "s")):
        if sel.any():
            sc = aa.scatter(np.log2(W[sel]), Dp[sel], c=V[sel], cmap="viridis", norm=norm, marker=mk, s=48,
                            edgecolors="k", linewidths=0.6, zorder=3)
    best = int(np.argmin(V))
    ms_box = 12.0
    aa.plot(np.log2(W[best]), Dp[best], "s", mfc="none", mec="k", mew=C.OPEN_MEW, ms=ms_box, zorder=4)
    aa.plot(np.log2(default[0]), default[1], "^", mfc="white", mec="k", mew=C.OPEN_MEW, ms=C.open_ms(), zorder=4)
    ws = sorted(set(BO_WIDTHS) | set(int(w) for w in W))
    aa.set_xticks(np.log2(ws))
    aa.set_xticklabels([str(w) for w in ws])
    aa.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    aa.set_xlim(np.log2(ws[0]) - 0.4, np.log2(ws[-1]) + 0.4)
    dmax = max(float(Dp.max()), float(default[1]))
    aa.set_ylim(min(float(Dp.min()), float(default[1])) - 0.6, dmax + 0.6)
    aa.yaxis.set_major_locator(mpl.ticker.MultipleLocator(2))
    aa.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    aa.set_xlabel(C.LABELS["nw"])
    aa.set_ylabel(C.LABELS["nd"])
    aa.grid(False)
    cb = fig.colorbar(sc, ax=aa, pad=0.025, fraction=0.05, aspect=20)
    cb.set_label(C.LABELS["J"])
    ticks = [v for v in _NICE if vmin - 1e-12 <= v <= vmax + 1e-12]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{v:g}" for v in ticks])
    cb.ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    cb.ax.tick_params(labelsize=C.FS["tick"])
    # score per trial
    it = np.arange(1, len(V) + 1)
    for sel, mk in ((init, "o"), (~init, "s")):
        if sel.any():
            ab.plot(it[sel], V[sel], ls="none", marker=mk, color="k", mec="k", mfc="k", zorder=3)
    run_min = np.minimum.accumulate(V)
    x_end = it[-1] + 0.5
    ab.plot(np.r_[it, x_end], np.r_[run_min, run_min[-1]], color="k", lw=C.LW["data"], drawstyle="steps-post",
            zorder=2)
    ab.set_xlim(0.5, len(V) + 0.5)
    ab.xaxis.set_major_locator(mpl.ticker.MultipleLocator(2))
    ab.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(1))
    ab.set_xlabel(C.LABELS["trial"])
    ab.set_ylabel(C.LABELS["J"])
    # score at the search budget (open) and at the full budget (filled)
    runs = list(validation["runs"])
    x = np.arange(len(runs), dtype=float)
    Jf = np.array([r["J"] for r in runs], float)
    J20 = np.array([np.nan if r.get("J_20min") is None else r["J_20min"] for r in runs], float)
    ok = np.isfinite(J20)
    ac.plot(x[ok], J20[ok], ls="none", marker="o", color="k", mec="k", mfc="white", mew=C.OPEN_MEW, ms=C.open_ms(),
            zorder=3)
    ac.plot(x, Jf, ls="none", marker="o", color="k", mec="k", mfc="k", zorder=3)
    ac.set_xticks(x)
    ac.set_xticklabels([_arch(r["width"], r["depth"]) for r in runs])
    ac.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ac.set_xlim(-0.4, len(runs) - 0.6)
    plt.setp(ac.get_yticklabels(), visible=False)
    ac.set_xlabel(r"Size $n_\mathrm{w}\times n_\mathrm{d}$ [-]")
    C.set_log_lim(ab, [V, Jf, J20[ok]], axis="y", min_decades=0.5, pad_dec=0.08, quarter=False)
    C.finish_grid(fig, [aa, ab, ac])
    C.legend(aa, [C.sample("initial", ls="none", marker="o"), C.sample("BO", ls="none", marker="s"),
                  C.sample("best trial", ls="none", marker="s", mfc="none", mew=C.OPEN_MEW, ms=ms_box),
                  C.sample("default", ls="none", marker="^", mfc="white")],
             prefer=("center left", "upper left", "lower left", "center", "upper center", "lower center"),
             handlelength=1.8, handletextpad=0.4, labelspacing=BO_LEG_SPACING, borderaxespad=BO_LEG_PAD)
    _label_steps(ab, x_end, run_min, "running minimum")
    C.legend(ac, [C.sample("20 [min]", ls="none", marker="o", mfc="white"), C.sample("full", ls="none", marker="o")],
             prefer=("upper right", "upper left", "upper center", "lower right", "lower left"),
             handlelength=1.0, handletextpad=0.4, borderaxespad=BO_LEG_PAD, title="budget",
             title_fontsize=C.FS["legend"])
    return fig


def _label_steps(ax, x_end, run_min, text):
    """Label the running minimum beside its last or first step, else in a legend."""
    off = 0.5 * mpl.rcParams["lines.markersize"] + 2.5  # clear of the markers
    c = C.TEXT_CLEAR_PT
    cands = [((x_end, run_min[-1]), "data", (-c, -off), "right", "top"),
             ((x_end, run_min[-1]), "data", (-c, off), "right", "bottom"),
             ((1.0, run_min[0]), "data", (2.0, off), "left", "bottom")]
    t = _text_free(ax, text, cands)
    if t is None:
        C.legend(ax, [C.sample(text, lw=C.LW["data"])], prefer=("upper right", "lower left", "lower right"))
    return t


def fig_bayesopt(ctx):
    """Bayesian search over the network width and depth at a 20-minute budget, and validation at the full budget."""
    return build_bayesopt(*bayesopt_data())


# ---- optimizer and activation ----
OPT_RUNS = (("adam_tanh", "adam", "tanh"), ("adam_siren", "adam", "siren"), ("soap_tanh", "soap", "tanh"),
            ("soap_siren", "soap", "siren"))
# \mathrm{tanh}, because mathtext adds a space after \tanh
OPT_NAMES = {"adam": "Adam", "soap": "SOAP", "tanh": r"$\mathrm{tanh}$", "siren": "SIREN"}
# right end of an axis relative to the last point
END_PAD = 1.005


def optimizer_runs():
    """Loss history, wall time [h], and mode amplitude a_4/a_0 of the trainings in OPT_RUNS, one dict each."""
    out = []
    for name, opt, act in OPT_RUNS:
        rd = C.run_path(name)
        if not (rd / "log.csv").exists() or not (rd / "eval.npz").exists():
            raise C.NeedsData(f"training {rd.name} (log.csv, eval.npz)")
        lg = C.read_log(rd / "log.csv")
        d, _ = C.load_eval(rd)
        phys = C.load_config(rd).physics
        m, a0 = C.dominant_mode(phys)
        out.append({"opt": opt, "act": act, "epoch": np.asarray(lg["epoch"], float),
                    "wall_h": np.asarray(lg["wall_s"], float) / 3600.0, "pde": np.asarray(lg["pde"], float),
                    "t": np.asarray(d["t"], float), "a": np.asarray(d["mode_amp"], float)[:, m] / a0, "phys": phys})
    return out


def build_optimizers(runs):
    """Losses and mode amplitude of optimizer_runs(). The color is the optimizer, the line style the activation."""
    C.use_style()
    fig = plt.figure(figsize=(C.WIDTH_DOUBLE, 2.9))
    # nested grid for the two loss panels
    gs = fig.add_gridspec(1, 2, width_ratios=[2.1, 1.0])
    gab = gs[0, 0].subgridspec(1, 2, wspace=0.08)
    ae = fig.add_subplot(gab[0, 0])
    aw = fig.add_subplot(gab[0, 1], sharey=ae)
    at = fig.add_subplot(gs[0, 1])
    for r in runs:
        kw = dict(color=C.OPT_COLORS[r["opt"]], ls=C.OPT_LS[r["act"]], lw=C.LW["data"])
        ae.plot(r["epoch"], r["pde"], **kw)
        aw.plot(r["wall_h"], r["pde"], **kw)
        ts = C.time_scale(r["phys"])
        at.plot(r["t"] / ts, r["a"], **kw)
    C.set_log_lim(ae, [r["pde"] for r in runs], axis="y", max_labels=6)
    # the axes end just after the last point
    e_end = max(float(np.nanmax(r["epoch"])) for r in runs)
    ae.set_xlim(0.0, END_PAD * e_end)
    ae.xaxis.set_major_locator(mpl.ticker.FixedLocator(np.arange(0.0, e_end + 1e-9, 1000.0)))
    aw.set_xlim(0.0, END_PAD * max(float(np.nanmax(r["wall_h"])) for r in runs))
    aw.xaxis.set_major_locator(mpl.ticker.MultipleLocator(1.0))
    aw.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(0.5))
    plt.setp(aw.get_yticklabels(), visible=False)
    T_end = max(float(r["t"][-1]) / C.time_scale(r["phys"]) for r in runs)
    at.set_xlim(0.0, END_PAD * T_end)
    at.xaxis.set_major_locator(mpl.ticker.MultipleLocator(1))
    ae.set_xlabel(C.LABELS["epoch"])
    aw.set_xlabel(C.LABELS["wall"])
    at.set_xlabel(C.LABELS["time"])
    ae.set_ylabel(C.LABELS["loss_pde"])
    at.set_ylabel(C.LABELS["a4"])
    a_max = max(float(np.nanmax(r["a"])) for r in runs)
    at.set_ylim(0.0, max(1.0, a_max) * 1.14)
    at.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.25))
    handles = [C.sample(OPT_NAMES["adam"], color=C.OPT_COLORS["adam"]),
               C.sample(OPT_NAMES["soap"], color=C.OPT_COLORS["soap"]),
               C.sample(OPT_NAMES["tanh"], color="k", ls=C.OPT_LS["tanh"]),
               C.sample(OPT_NAMES["siren"], color="k", ls=C.OPT_LS["siren"])]
    C.finish_grid(fig, [ae, aw, at], handles=handles, ncol=4)
    col = C.ref_color(at)
    at.axhline(1.0, color=col, ls=C.LS["no_growth"], lw=C.LW["ref"], gid="ref", zorder=1.5)
    C.label_level(at, 1.0, "no growth")
    return fig


def fig_optimizers(ctx):
    """Adam and SOAP with tanh and SIREN activations: PDE loss against epoch and wall time, and mode amplitude."""
    return build_optimizers(optimizer_runs())


# ---- registry ----
FIGURES = {
    "supp/ablation": fig_ablation,
    "supp/bayesopt": fig_bayesopt,
    "supp/optimizers": fig_optimizers,
}
CACHES = {"supp/ablation": ["metrics_t20", "tips_ablation"], "supp/bayesopt": ["bo_validation"]}
