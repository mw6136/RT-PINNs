"""Mixing figures of the single-mode layer: mixing measures against time, PDF and spectrum of the mass fraction,
profiles of the second moments, maps of vorticity and pressure, and difference maps against iLES.

The measures come from rtpinn.mixing and are cached in results/figures/cache/mixing_figs. If an iLES is present, the
neural solvers are evaluated on the iLES grid with N_pts = 280, because interface lengths and PDFs depend on the grid.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm, TwoSlopeNorm
from matplotlib.patches import Rectangle

from .. import mixing as MX
from .. import plotting as P
from . import common as C

# ---- settings ----
SINGLE = ("baseline", "soft", "hard", "chain")  # names in common.RUNS, "chain" is the marching solver
MAP_ROWS = ("baseline", "soft", "chain")  # rows of the maps
T_PICK = 20.0  # time of the PDF, the spectrum, and the profiles [solver units]
DIFF_TIMES = (10.0, 15.0, 20.0)  # columns of the difference maps
DIFF_CMAP = "bwr"
DIFF_TICKS = (-1.0, -0.5, 0.0, 0.5, 1.0)
DY_LABEL = r"Difference $Y_h - Y_{h,\mathrm{iLES}}$ [-]"
PV_TIMES = (0.0, 20.0)  # vorticity at both times, pressure at the second
OMEGA_LINTHRESH = 0.3  # half-width of the linear part of the symmetric-log scale of omega_z tau_0
P_SCALE = 1e3  # the maps show 10^3 (p - pbar)
DP_LABEL = r"Pressure $10^3\,(p - \overline{p})$ [-]"
PV_GAP3 = 0.14  # label of the vorticity bar to the pressure column [in]
CB_CLEAR_PT = 3.0  # tick labels of a color bar to the frame of the map beside them [pt]
LAB_GAP_PT = 4.0  # lateral label to the row titles [pt]
EDGE_IN = 0.04  # canvas edge to the outermost label [in]
QUIVER_STRIDE = 12  # spacing of the velocity vectors [nodes of a grid with 140 points in y]
QUIVER_LONGEST = 1.5  # longest arrow of a row [arrow spacings]
KEY_CORNERS = ("lower right", "upper right", "lower left", "upper left")  # in order of preference
KEY_TOL = 0.05  # a corner may hide this much more of max|p - pbar| than the best one [fraction]
PROFILE_FRAC = 0.01  # the x range holds every profile above this fraction of the panel maximum
X_PAD = 0.1  # added to both ends of this range [solver units]
X_PAD_PT = 4.0  # the time axes end this far after the last point [pt]
RYY_LS = (0, (6, 3))  # dashed, while R_xx is solid
MAP_HSPACE = 0.12  # row gap of the map grids [in]
CACHE_DIR = C.CACHE / "mixing_figs"
MIX_VERSION = 3  # version of the cache files
_MIX_SCALARS = ("interface_length", "mixed_fraction")
_MIX_ARRAYS = ("pdf_layer", "spec_layer", "b", "a_x", "R_xx", "R_yy")


# ---- cases and snapshots ----
def _single_cases(names=SINGLE):
    return [C.load_case(n) for n in names]


def _standard_iles(cs, log=print):
    """The iLES cases with the standard interface thickness and CFL number."""
    out = []
    for c in cs:
        if c.variant:
            log(f"[mixing_figs] iLES {c.name} left out: non-standard interface or CFL")
            continue
        out.append(c)
    return out


def _iles_mixing_cases(phys, log=print):
    """iLES with N_pts = 280 and the finest grid above it, standard interface thickness and CFL number only."""
    cs = _standard_iles(C.iles_cases(phys, "single"), log)
    ns = [C._grid_of_name(c.name) for c in cs]
    known = [n for n in ns if n is not None]
    keep = {280} | ({max(known)} if known and max(known) > 280 else set())
    return [c for c, n in zip(cs, ns) if n in keep]


def _dump_files(c):
    return sorted(Path(c.path).glob("fields_t*.npz"))


def _iles_dump(c, t):
    """Fields {x, y, rho, u, v, p, Y} of the iLES dump at time t, or None. They are not kept in memory, since the dumps
    of fine grids are large."""
    for f in _dump_files(c):
        if abs(C._dump_time(f) - float(t)) <= 1e-6:
            with np.load(f) as z:
                return {"x": np.asarray(z["x"], float), "y": np.asarray(z["y"], float),
                        **{k: np.asarray(z[{"Y": "Yh"}.get(k, k)], float) for k in ("rho", "u", "v", "p", "Y")}}
    return None


def _fields_at(d, t):
    """The same fields of the neural-solver snapshots d (eval.npz or cache.pinn_snapshots_at) at time t, or None."""
    i = C.snapshot_index(d, t)
    if i is None:
        return None
    out = {"x": np.asarray(d["x"], float), "y": np.asarray(d["y"], float)}
    for k in ("rho", "u", "v", "p", "Y"):
        out[k] = np.asarray(d[k + "_s"][i], float)
    return out


def _snapshot_times(c, t_max):
    """Snapshot times of a case up to t_max."""
    if c.kind == "iles":
        ts = [C._dump_time(f) for f in _dump_files(c)]
    else:
        ts = [float(t) for t in np.asarray(c.d.get("t_s", []), float)]
    return sorted(t for t in ts if t <= float(t_max) + 1e-9)


def _grid_snapshots(c, times, grid, log=print):
    """Neural-solver snapshots on the iLES grid with N_pts = grid, with the path of their file under '_src'."""
    from . import cache as K
    d = dict(K.pinn_snapshots_at(c.path, list(times), int(grid), log=log))
    d["_src"] = str(C.CACHE / Path(c.path).name / f"snapshots_n{int(grid)}.npz")
    return d


# ---- mixing measures ----
def _comp_phys(phys):
    """Stand-in for the physics with equal molar masses, so that the volume fraction in rtpinn.mixing equals the mass
    fraction Y_h."""
    return SimpleNamespace(Lx=phys.Lx, Ly=phys.Ly, mw_h=1.0, mw_l=1.0)


def _measure(f, phys):
    """Mixing measures of one snapshot (rtpinn.mixing.snapshot_mixing) and its grid x."""
    m = MX.snapshot_mixing(f["x"], f["y"], f["rho"], f["u"], f["v"], f["Y"], _comp_phys(phys))
    m["x"] = np.asarray(f["x"], float)
    return m


def _read_mix(path, sources):
    """{t: measures} of a cache file, {} if a source is newer or the version differs."""
    if not path.exists():
        return {}
    newest = max((Path(s).stat().st_mtime for s in sources if Path(s).exists()), default=0.0)
    if path.stat().st_mtime < newest:
        return {}
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if meta.get("version") != MIX_VERSION:
                return {}
            out = {}
            for i, t in enumerate(np.asarray(z["t"], float)):
                m = {k: float(z[k][i]) for k in _MIX_SCALARS}
                m["pdf_edges"] = np.asarray(z["pdf_edges"], float)
                m["x"] = np.asarray(z["x"], float)
                for k in _MIX_ARRAYS:
                    m[k] = np.asarray(z[k][i], float)
                out[round(float(t), 6)] = m
            return out
    except Exception:
        return {}


def _write_mix(path, per, meta):
    ts = sorted(per)
    arrs = {"t": np.asarray(ts, float), "x": per[ts[0]]["x"], "pdf_edges": per[ts[0]]["pdf_edges"]}
    for k in _MIX_SCALARS:
        arrs[k] = np.asarray([per[t][k] for t in ts], float)
    for k in _MIX_ARRAYS:
        arrs[k] = np.stack([np.asarray(per[t][k], float) for t in ts])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + "_tmp.npz")
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrs)
    os.replace(tmp, path)


def mixing_measures(c, times, grid=None, log=print):
    """{t: measures} of a case at those `times` that have a snapshot, cached in CACHE_DIR. With `grid`, a neural solver
    is evaluated on the iLES grid with this N_pts."""
    want = [round(float(t), 6) for t in times]
    if c.kind == "iles":
        tag, sources = c.name, _dump_files(c)

        def fields(t):
            return _iles_dump(c, t)
    else:
        d = c.d if grid is None else _grid_snapshots(c, want, grid, log)
        n = len(np.asarray(d["y"]))
        tag = f"{c.name}_n{n}"
        sources = [Path(c.path) / "eval.npz"] if grid is None else [Path(d["_src"])]

        def fields(t):
            return _fields_at(d, t)
    path = CACHE_DIR / f"{tag}_Y_mixing.npz"
    have = _read_mix(path, sources)
    new = 0
    for t in want:
        if t in have:
            continue
        f = fields(t)
        if f is None:
            continue
        have[t] = _measure(f, c.phys)
        new += 1
    if new:
        meta = {"version": MIX_VERSION, "kind": "mixing_measures", "case": c.name, "grid": grid,
                "sources": [str(s) for s in sources], "nbins": int(len(next(iter(have.values()))["pdf_layer"]))}
        _write_mix(path, have, meta)
        log(f"[mixing_figs] cache {path.name}: {new} new snapshot(s)")
    return {t: have[t] for t in want if t in have}


# ---- drawing helpers ----
def _stairs(ax, edges, values, **kw):
    """Step curve drawn as a Line2D, so that the label placement of common.py sees it."""
    e, v = np.asarray(edges, float), np.asarray(values, float)
    return ax.plot(np.repeat(e, 2)[1:-1], np.repeat(v, 2), **kw)[0]


def _nice_down(v):
    """Largest 1-2-5 number <= v (v > 0)."""
    e = math.floor(math.log10(v))
    for m in (5.0, 2.0, 1.0):
        if m * 10.0 ** e <= v * (1 + 1e-9):
            return m * 10.0 ** e
    return 10.0 ** e


def _round_up(v, sig=2):
    """v rounded up to `sig` significant digits (v > 0)."""
    e = math.floor(math.log10(v)) - (sig - 1)
    return math.ceil(v / 10.0 ** e - 1e-9) * 10.0 ** e


def _math_tick(v, _pos=None):
    """Tick label with a true minus sign, like those of the axes."""
    if abs(v) < 1e-300:
        return r"$\mathdefault{0}$"
    return rf"$\mathdefault{{{v:g}}}$"


def _hyphen_tick(v, _pos=None):
    """Tick label in plain text with the short hyphen as minus sign."""
    s = f"{v:g}"
    return "0" if s in ("0", "-0") else s


def _print_dpi():
    """dpi of the saved figures. At the lower figure.dpi, hinting makes texts a few points wider than in print."""
    d = mpl.rcParams["savefig.dpi"]
    return float(mpl.rcParams["figure.dpi"] if isinstance(d, str) else d)


def _text_widths(texts, size, rotation=0, dpi=None, **kw):
    """Widths [in] of texts at `size` [pt], turned by `rotation` [degrees], as printed or at another dpi."""
    fig = plt.figure(figsize=(1.0, 1.0), dpi=_print_dpi() if dpi is None else dpi)
    try:
        ts = [fig.text(0.5, 0.5, s, fontsize=size, rotation=rotation, **kw) for s in texts]
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        return [t.get_window_extent(r).width / fig.dpi for t in ts]
    finally:
        plt.close(fig)


def _inner_cbar(cb, ticks, label=None):
    """Put the tick labels of a color bar on its inner (left) side in plain text, and the label on its outer side."""
    cb.set_ticks(list(ticks))
    yax = cb.ax.yaxis
    yax.set_major_formatter(mpl.ticker.FuncFormatter(_hyphen_tick))
    yax.set_minor_locator(mpl.ticker.NullLocator())
    yax.set_ticks_position("left")
    yax.set_label_position("right")
    cb.ax.tick_params(labelsize=C.FS["tick"])
    if label is not None:
        cb.set_label(label)


def _map_left(titles, yticks=(0, 3, 6)):
    """Left margin [in] of a map grid for the lateral label, the row titles, and the y tick labels."""
    lay = mpl.rcParams["figure.dpi"]
    w_lab = _text_widths([C.LABELS["lateral"]], C.FS["label"], rotation=90)[0]
    w_lab_lay = _text_widths([C.LABELS["lateral"]], C.FS["label"], rotation=90, dpi=lay)[0]
    w_tit = max(_text_widths(titles, C.FS["title"], rotation=90, multialignment="center"))
    w_tick = max(_text_widths([rf"$\mathdefault{{{v:g}}}$" for v in yticks], C.FS["tick"], dpi=lay))
    tick_pad = (3.0 + C.LW["frame"]) / 72.0
    gap = (LAB_GAP_PT + 3.0) / 72.0
    # the lateral label keeps EDGE_IN from the canvas edge in print and also fits the canvas at figure.dpi
    return max(EDGE_IN + w_lab, w_lab_lay) + gap + w_tit + w_tick + tick_pad


def _lateral_next_to_titles(fig, rows):
    """Move the lateral label of a map grid next to the row titles (annotations of common.column_headers)."""
    lab = next(t for t in fig.texts if t.get_text() == C.LABELS["lateral"])
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    lefts = []
    for t in rows:
        bb = t.get_window_extent(r)
        w = _text_widths([t.get_text()], t.get_fontsize(), rotation=t.get_rotation())[0]
        lefts.append(bb.x1 / fig.dpi - w)
    lab.set_horizontalalignment("right")
    lab.set_x((min(lefts) - LAB_GAP_PT / 72.0) / fig.get_size_inches()[0])


def _legend_samples(cases):
    """Legend entries of the cases, one color each."""
    return [C.sample(c.label, color=c.color) for c in cases]


def _legend_layout(first, rest=()):
    """(handles, ncol) of a figure legend with `first` in the top row and `rest` below it. matplotlib fills a legend
    column by column, so short rows get blank entries and the handles are sorted into that order."""
    first, rest = list(first), list(rest)
    ncol = max(1, min(4, len(first) if first else len(rest)))
    rows = [first[i:i + ncol] for i in range(0, len(first), ncol)]
    rows += [rest[i:i + ncol] for i in range(0, len(rest), ncol)]
    for row in rows[:-1]:
        row += [C.sample("", color="none", ls="none") for _ in range(ncol - len(row))]
    return [row[j] for j in range(ncol) for row in rows if j < len(row)], ncol


# ---- interface length, mixed fraction, PDF, and spectrum ----
def _x_pad(ax):
    """X_PAD_PT in data units of the x axis."""
    x0, x1 = ax.get_xlim()
    return X_PAD_PT * ax.figure.dpi / 72.0 * (x1 - x0) / max(ax.bbox.width, 1.0)


def _mixing_figure(pinn, iles, phys, grid=None, log=print):
    """Interface length and mixed fraction against time, and the PDF and the lateral spectrum of Y_h at T_PICK."""
    C.use_style()
    t_series = max(c.t_marg for c in pinn if c.key == "chain")
    tau0 = C.time_scale(phys)
    fig, axs = plt.subplots(2, 2, figsize=C.FIGSIZE["grid2x2_tall"])
    aL, aM, aP, aS = axs.ravel()
    drawn, T_last, Lmin, Lmax, Mmax, pdfs, spec, n_max = [], 0.0, [], [], [], [], [], 1
    for c in list(iles) + list(pinn):  # iLES underneath
        times = _snapshot_times(c, t_series)
        per = mixing_measures(c, times, grid if c.kind == "pinn" else None, log)
        if not per:
            log(f"[mixing_figs] supp/mixing: {c.label} has no snapshot up to t = {t_series:g}; left out")
            continue
        drawn.append(c)
        ts = np.asarray(sorted(per), float)
        L = np.asarray([per[t]["interface_length"] for t in ts])
        M = np.asarray([per[t]["mixed_fraction"] for t in ts])
        kw = dict(marker="o", mec=c.color, mfc=c.color, clip_on=False, zorder=3)
        C.plot_trusted(aL, c, ts, L, t_scale=tau0, **kw)
        C.plot_trusted(aM, c, ts, M, t_scale=tau0, **kw)
        ok = ts <= c.t_marg + 1e-9
        T_last = max(T_last, float(ts[ok][-1]) / tau0 if ok.any() else 0.0)
        Lmin.append(float(L[ok].min()))
        Lmax.append(float(L[ok].max()))
        Mmax.append(float(M[ok].max()))
        m = per.get(T_PICK)
        if m is None:
            log(f"[mixing_figs] supp/mixing: {c.label} has no snapshot at t = {T_PICK:g}; left out of (c) and (d)")
            continue
        pdf = np.where(m["pdf_layer"] > 0, m["pdf_layer"], np.nan)  # empty bins leave gaps on the log axis
        kw_pick = C.faded_at(c, T_PICK, color=c.color, zorder=3)  # faded beyond the validated window
        _stairs(aP, m["pdf_edges"], pdf, **kw_pick)
        pdfs.append(pdf)
        sp = np.asarray(m["spec_layer"][1:], float)
        n = np.arange(1, sp.size + 1)
        floor = 1e-10 * max(float(np.max(sp)), 1e-300)  # modes below are round-off
        ok = sp > floor
        # a symmetric field has only the harmonics n_m = 4, 8, 12, ... above the round-off, and the curve joins them
        aS.plot(n[ok], sp[ok], **kw_pick)
        spec.append(sp[ok])
        n_max = max(n_max, int(n[-1]))
    if not drawn:
        plt.close(fig)
        raise C.NeedsData("snapshots of the single-mode cases")
    # preliminary limits, since the pad after the last point needs the final layout
    for ax in (aL, aM):
        ax.set_xlim(0.0, T_last)
        ax.set_xlabel(C.LABELS["time"])
    aL.set_ylabel(C.LABELS["length"])
    pad = 0.05 * ((max(Lmax) - min(Lmin)) or max(Lmax) or 1.0)
    aL.set_ylim(min(Lmin) - pad, max(Lmax) + pad)
    aM.set_ylabel(C.LABELS["mixedfrac"])
    aM.set_ylim(0.0, 1.1 * max(Mmax))
    aM.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
    # log axis for the PDF, since the bins of the pure fluids are far above the others
    aP.set_xlim(0.0, 1.0)
    if pdfs:
        C.set_log_lim(aP, pdfs, axis="y")
    aP.set_xlabel(C.LABELS["Y"])
    aP.set_ylabel(C.LABELS["pdf"])
    aS.set_xscale("log")
    aS.set_xlim(1.0, float(n_max))
    P._log_ticks(aS, "x")
    if spec:
        C.set_log_lim(aS, spec, axis="y")
    aS.set_xlabel(C.LABELS["mode_no"])
    aS.set_ylabel(C.LABELS["spec_Y"])
    for ax in (aP, aS):
        C.time_label(ax, T_PICK, tau0)
    handles, ncol = _legend_layout(_legend_samples([c for c in drawn if c.kind != "iles"]),
                                   _legend_samples([c for c in drawn if c.kind == "iles"]))
    # with gaps="rows", the column gap of each row fits the labels of that row
    C.finish_grid(fig, axs, handles, ncol=ncol, gaps="rows")
    x_hi = T_last + _x_pad(aL)
    for ax in (aL, aM):
        ax.set_xlim(0.0, x_hi)
    # shading beyond the shortest validated window that ends within the axis
    t_hi = x_hi * tau0
    partial = [c for c in drawn if c.t_ok < min(t_hi, c.t_end if c.t_end is not None else math.inf) - 1e-9]
    if partial:
        shaded = min(partial, key=lambda k: k.t_ok)
        for ax in (aL, aM):
            C.mark_spans(ax, shaded, tau0, t_hi)
    return fig


def fig_mixing(ctx):
    """Interface length and mixed fraction against time, and the PDF and lateral spectrum of the mass fraction."""
    C.use_style()
    pinn = _single_cases()
    phys = pinn[-1].phys
    iles = _iles_mixing_cases(phys, log=ctx.log)
    return _mixing_figure(pinn, iles, phys, grid=280 if iles else None, log=ctx.log)


# ---- profiles of the second moments ----
def _extent(x, f, level):
    """(first, last) x where |f| > level, or None."""
    idx = np.nonzero(np.abs(np.asarray(f, float)) > level)[0]
    return None if idx.size == 0 else (float(x[idx[0]]), float(x[idx[-1]]))


def profile_range(profiles, x_max):
    """(lo, hi) of x that holds every profile above PROFILE_FRAC of its panel maximum, within [0, x_max]. profiles is
    {panel: [(x, f)]}."""
    per = {}
    for k, lst in profiles.items():
        top = max((float(np.max(np.abs(f))) for _, f in lst if np.size(f)), default=0.0)
        ext = [e for x, f in lst for e in [_extent(x, f, PROFILE_FRAC * top)] if top > 0 and e is not None]
        if ext:
            per[k] = (min(a for a, _ in ext), max(b for _, b in ext))
    lo, hi = min(a for a, _ in per.values()) - X_PAD, max(b for _, b in per.values()) + X_PAD
    return max(0.0, lo), min(float(x_max), hi)


def _profiles_figure(cases, phys, grid=None, log=print):
    """Profiles of b, a_x, R_xx, and R_yy across the layer at T_PICK."""
    C.use_style()
    U0 = C.scales(phys)[2]
    tau0 = C.time_scale(phys)
    fig, (ab, aa, ar) = plt.subplots(1, 3, figsize=(C.WIDTH_DOUBLE, 3.2), sharex=True)
    drawn, prof = [], {"b": [], "a_x": [], "R": []}
    for c in sorted(cases, key=lambda k: k.kind != "iles"):  # iLES underneath
        m = mixing_measures(c, [T_PICK], grid if c.kind == "pinn" else None, log).get(T_PICK)
        if m is None:
            log(f"[mixing_figs] supp/mixing_profiles: {c.label} has no snapshot at t = {T_PICK:g}; left out")
            continue
        drawn.append(c)
        x = m["x"]
        kw = C.faded_at(c, T_PICK, color=c.color, zorder=3)  # faded beyond the validated window
        ab.plot(x, m["b"], **kw)
        aa.plot(x, m["a_x"] / U0, **kw)
        ar.plot(x, m["R_xx"] / U0 ** 2, ls="-", **kw)
        ar.plot(x, m["R_yy"] / U0 ** 2, ls=RYY_LS, **kw)
        prof["b"].append((x, m["b"]))
        prof["a_x"].append((x, m["a_x"] / U0))
        prof["R"] += [(x, m["R_xx"] / U0 ** 2), (x, m["R_yy"] / U0 ** 2)]
    if not drawn:
        plt.close(fig)
        raise C.NeedsData(f"snapshots at t = {T_PICK:g}")
    xr = profile_range(prof, phys.Lx)
    for ax in (ab, aa, ar):
        ax.set_xlim(*xr)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        ax.set_xlabel(C.LABELS["height"])
        C.auto_lim(ax)
    ab.set_ylabel(C.LABELS["b"])
    aa.set_ylabel(C.LABELS["ax"])
    ar.set_ylabel(C.LABELS["Rii"])
    C.time_label(ab, T_PICK, tau0)
    styles = [C.sample(r"$R_{xx}$", ls="-"), C.sample(r"$R_{yy}$", ls=RYY_LS)]
    handles, ncol = _legend_layout(_legend_samples([c for c in drawn if c.kind != "iles"]),
                                   _legend_samples([c for c in drawn if c.kind == "iles"]) + styles)
    C.finish_grid(fig, (ab, aa, ar), handles, ncol=ncol, gaps="each")
    # y labels with the definitions where they fit, on one or two lines
    C.def_labels([(ab, "b"), (aa, "ax")], two_line=True)
    return fig


def fig_mixing_profiles(ctx):
    """Density-specific-volume correlation, turbulent mass flux, and Favre stresses across the layer."""
    C.use_style()
    pinn = _single_cases()
    phys = pinn[-1].phys
    iles = _iles_mixing_cases(phys, log=ctx.log)
    return _profiles_figure(pinn + iles, phys, grid=280 if iles else None, log=ctx.log)


# ---- vorticity and pressure ----
def _pv_grid(nrows, phys, row_titles, om_ticks, p_ticks, width=C.WIDTH_DOUBLE, top=0.3, bottom=0.45, wspace=0.10,
             hspace=MAP_HSPACE, gap3=PV_GAP3, cbar_width=0.09, xticks=(0, 4, 8), yticks=(0, 3, 6)):
    """Map grid with a layout in inches: two vorticity columns with a shared color bar and a pressure column with one
    color bar per row. Returns (fig, axs [nrows, 3], axes of the vorticity bar, [axes of the pressure bars])."""
    Lx, Ly = phys.Lx, phys.Ly
    tick_pt, lab_pt = C.FS["tick"], C.FS["label"]
    w_om = max(_text_widths(om_ticks, tick_pt))
    w_p = max(_text_widths(p_ticks, tick_pt))
    lab_om, lab_p = _text_widths([C.LABELS["omega"], DP_LABEL], lab_pt, rotation=90)
    lab_p_lay = _text_widths([DP_LABEL], lab_pt, rotation=90, dpi=mpl.rcParams["figure.dpi"])[0]
    tpad = mpl.rcParams["ytick.major.pad"] / 72.0  # tick labels to the bar
    lpad = mpl.rcParams["axes.labelpad"] / 72.0  # bar to its label
    clear = (C.LW["frame"] + CB_CLEAR_PT) / 72.0  # frame of the map to the tick labels
    pad_om, pad_p = clear + w_om + tpad, clear + w_p + tpad
    mid = pad_om + cbar_width + lpad + lab_om + gap3
    # the pressure label keeps EDGE_IN from the canvas edge in print and also fits the canvas at figure.dpi
    right = pad_p + cbar_width + lpad + max(lab_p + EDGE_IN, lab_p_lay)
    left = _map_left(row_titles, yticks)
    pw = (width - left - mid - right - wspace) / 3.0
    ph = pw * Ly / Lx
    H = top + bottom + nrows * ph + (nrows - 1) * hspace
    fig = plt.figure(figsize=(width, H))
    xs = (left, left + pw + wspace, left + 2.0 * pw + wspace + mid)
    pad = 3.0 + C.LW["frame"]
    axs = np.empty((nrows, 3), dtype=object)
    caxs = []
    for i in range(nrows):
        y0 = H - top - (i + 1) * ph - i * hspace
        for j in range(3):
            ax = fig.add_axes([xs[j] / width, y0 / H, pw / width, ph / H])
            ax.set_xlim(0, Lx)
            ax.set_ylim(0, Ly)
            ax.set_aspect("equal")
            ax.grid(False)
            ax.set_xticks(list(xticks))
            ax.set_yticks(list(yticks))
            ax.tick_params(labelbottom=(i == nrows - 1), labelleft=(j == 0), pad=pad)
            axs[i, j] = ax
        caxs.append(fig.add_axes([(xs[2] + pw + pad_p) / width, y0 / H, cbar_width / width, ph / H]))
    cax = fig.add_axes([(xs[1] + pw + pad_om) / width, bottom / H, cbar_width / width, (H - top - bottom) / H])
    gx1 = xs[2] + pw
    yc = (bottom + 0.5 * (H - top - bottom)) / H
    fig.text(0.5 * (left + gx1) / width, 0.04 / H, C.LABELS["height"], ha="center", va="bottom", fontsize=lab_pt)
    # _lateral_next_to_titles moves this label once the row titles are drawn
    fig.text(EDGE_IN / width, yc, C.LABELS["lateral"], rotation=90, ha="left", va="center", fontsize=lab_pt)
    fig.text((gx1 + pad_p + cbar_width + lpad) / width, yc, DP_LABEL, rotation=90, ha="left", va="center",
             fontsize=lab_pt)
    return fig, axs, cax, caxs


def _key_size(ax, length, label):
    """(w, h, pads) of the box of the quiver key [axes fraction] for an arrow of `length` data units and its label."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    probe = mpl.text.Text(0, 0, label, fontsize=C.FS["note"])
    probe.set_figure(fig)
    ext = probe.get_window_extent(r)
    tw, th = ext.width / ax.bbox.width, ext.height / ax.bbox.height  # label [axes fraction]
    L = length / (ax.get_xlim()[1] - ax.get_xlim()[0])  # arrow [axes fraction]
    px = fig.dpi / 72.0
    pad_x, pad_y, gap = 4.0 * px / ax.bbox.width, 3.0 * px / ax.bbox.height, 3.0 * px / ax.bbox.width
    return pad_x + L + gap + tw + pad_x, pad_y + th + pad_y, (pad_x, pad_y, gap)


def _corner_xy(loc, w, h):
    """Lower-left corner [axes fraction] of a w x h box in the corner `loc` of a panel."""
    return (1.0 - w if "right" in loc else 0.0), (1.0 - h if "upper" in loc else 0.0)


def _key_corner(x, y, F, w, h, xlim, ylim):
    """Corner of the quiver key on the map F [nx, ny]: the first of KEY_CORNERS that hides at most KEY_TOL more of
    max|F| than the best one."""
    top = float(np.max(np.abs(F))) or 1.0
    hidden = {}
    for loc in KEY_CORNERS:
        x0, y0 = _corner_xy(loc, w, h)
        xa, xb = xlim[0] + x0 * (xlim[1] - xlim[0]), xlim[0] + (x0 + w) * (xlim[1] - xlim[0])
        ya, yb = ylim[0] + y0 * (ylim[1] - ylim[0]), ylim[0] + (y0 + h) * (ylim[1] - ylim[0])
        sx, sy = (x >= xa) & (x <= xb), (y >= ya) & (y <= yb)
        hidden[loc] = float(np.max(np.abs(F[np.ix_(sx, sy)]))) / top if sx.any() and sy.any() else 0.0
    low = min(hidden.values())
    return next(k for k in KEY_CORNERS if hidden[k] <= low + KEY_TOL)


def _arrows_clear_of(xq, yq, uq, vq, scale, box, pad):
    """Mask [nx, ny] of the arrows whose tail, middle, and tip stay outside the box (xa, xb, ya, yb) widened by pad."""
    xa, xb, ya, yb = box
    X, Y = np.meshgrid(xq, yq, indexing="ij")
    ok = np.ones(X.shape, bool)
    for s in (0.0, 0.5, 1.0):
        px, py = X + s * uq / scale, Y + s * vq / scale
        ok &= ~((px >= xa - pad) & (px <= xb + pad) & (py >= ya - pad) & (py <= yb + pad))
    return ok


def _quiver_key_corner(ax, q, U, label, loc):
    """Quiver key for the speed U (in units of U_0) on a white box in the corner `loc` of a map."""
    fig = ax.figure
    w, h, (pad_x, pad_y, gap) = _key_size(ax, U / q.scale, label)
    L = U / q.scale / (ax.get_xlim()[1] - ax.get_xlim()[0])
    x0, y0 = _corner_xy(loc, w, h)
    ax.add_patch(Rectangle((x0, y0), w, h, transform=ax.transAxes, facecolor="white", edgecolor="none", zorder=4.5))
    for s in ax.spines.values():  # the white box must not cover the frame
        s.set_zorder(5.5)
    # with labelpos="E", X is the tip of the key arrow
    ax.quiverkey(q, x0 + pad_x + L, y0 + 0.5 * h, U, label, labelpos="E", coordinates="axes",
                 labelsep=gap * ax.bbox.width / fig.dpi, fontproperties={"size": C.FS["note"]}, zorder=5)


def _pv_figure(rows, phys, log=print):
    """Vorticity at both PV_TIMES and pressure with velocity vectors at the second one, one row per case."""
    C.use_style()
    tau_s = C.time_scale(phys)
    U0 = C.scales(phys)[2]
    t0, t1 = PV_TIMES
    data = []
    for c in rows:
        om = [C.snapshot(c, "omega", t) for t in PV_TIMES]
        dp = C.snapshot(c, "dp", t1)
        su, sv = C.snapshot(c, "u", t1), C.snapshot(c, "v", t1)
        if any(s is None for s in om + [dp, su, sv]):
            log(f"[mixing_figs] main/pressure_vorticity: {c.label} lacks a snapshot at t = {t0:g} or {t1:g}; left out")
            continue
        data.append((c, [(s[0], s[1], s[2] * tau_s) for s in om], dp, su[2], sv[2]))
    if not data:
        raise C.NeedsData(f"snapshots at t = {t0:g} and {t1:g}")
    vmax_om = max(float(np.max(np.abs(F))) for _, oms, _, _, _ in data for (_, _, F) in oms)
    vmax_om = _round_up(max(vmax_om, 10 * OMEGA_LINTHRESH), 1)
    norm_om = SymLogNorm(linthresh=OMEGA_LINTHRESH, linscale=1.0, vmin=-vmax_om, vmax=vmax_om, base=10)
    pos = [10.0 ** e for e in range(math.ceil(math.log10(OMEGA_LINTHRESH)), math.floor(math.log10(vmax_om)) + 1)]
    om_ticks = [-v for v in reversed(pos)] + [0.0] + pos
    # symmetric pressure scale and three ticks per row
    p_lim = [_round_up(max(P_SCALE * float(np.max(np.abs(dp[2]))), 1e-12), 2) for _, _, dp, _, _ in data]
    p_ticks = [[-_nice_down(vp), 0.0, _nice_down(vp)] for vp in p_lim]
    titles = [_row_title(c) for c, *_ in data]
    fig, axs, cax, caxs = _pv_grid(len(data), phys, row_titles=titles, om_ticks=[_hyphen_tick(v) for v in om_ticks],
                                   p_ticks=[_hyphen_tick(v) for tk in p_ticks for v in tk])
    for i, (c, oms, dp, u, v) in enumerate(data):
        for j, (x, y, F) in enumerate(oms):
            m_om = C.draw_map(axs[i, j], x, y, F, cmap="bwr", norm=norm_om)
            if not np.any(F):  # fluid at rest
                axs[i, j].text(0.5, 0.5, r"$\omega_z = 0$", transform=axs[i, j].transAxes, ha="center",
                               va="center", fontsize=C.FS["label"])
        x, y, P_ = dp
        vp = p_lim[i]
        m_p = C.draw_map(axs[i, 2], x, y, P_SCALE * P_, cmap="bwr",
                         norm=TwoSlopeNorm(vcenter=0.0, vmin=-vp, vmax=vp))
        _inner_cbar(fig.colorbar(m_p, cax=caxs[i]), p_ticks[i])
        # velocity vectors with the same physical spacing on every grid and one length scale per row
        spacing = QUIVER_STRIDE * phys.Ly / 140.0
        sx = max(1, int(round(spacing / (x[1] - x[0]))))
        sy = max(1, int(round(spacing / (y[1] - y[0]))))
        sl = (slice(sx // 2, None, sx), slice(sy // 2, None, sy))
        xq, yq = x[sl[0]], y[sl[1]]
        uq, vq = u[sl] / U0, v[sl] / U0
        spd = float(np.max(np.hypot(u, v))) / U0
        scale = max(spd, 1e-12) / (QUIVER_LONGEST * spacing)  # |u|/U_0 per data unit of arrow length
        Uk = _nice_down(0.8 * spd) if spd > 0 else 0.1
        key_label = rf"${Uk:g}\,U_0$"
        # white corner for the key where it hides the least pressure, without arrows in it
        ax = axs[i, 2]
        xl, yl = ax.get_xlim(), ax.get_ylim()
        w, h, _ = _key_size(ax, Uk / scale, key_label)
        loc = _key_corner(x, y, P_, w, h, xl, yl)
        x0, y0 = _corner_xy(loc, w, h)
        box = (xl[0] + x0 * (xl[1] - xl[0]), xl[0] + (x0 + w) * (xl[1] - xl[0]),
               yl[0] + y0 * (yl[1] - yl[0]), yl[0] + (y0 + h) * (yl[1] - yl[0]))
        keep = _arrows_clear_of(xq, yq, uq, vq, scale, box, pad=0.25 * spacing)
        uq, vq = np.ma.masked_where(~keep, uq), np.ma.masked_where(~keep, vq)
        q = ax.quiver(xq, yq, uq.T, vq.T, color="k", angles="xy", scale_units="xy", scale=scale,
                      width=0.006, headwidth=3.5, headlength=4.0, headaxislength=3.5, zorder=3)
        _quiver_key_corner(ax, q, Uk, key_label, loc=loc)
    _inner_cbar(fig.colorbar(m_om, cax=cax), om_ticks, label=C.LABELS["omega"])
    heads = [rf"Vorticity, {C.t_text(t0, tau_s)}", rf"Vorticity, {C.t_text(t1, tau_s)}",
             rf"Pressure, {C.t_text(t1, tau_s)}"]
    # gray frame around panels beyond the validated window of their solver
    flags = {(i, j) for i, (c, *_r) in enumerate(data) for j, t in enumerate((t0, t1, t1)) if t > c.t_ok + 1e-9}
    hdr = C.column_headers(fig, axs, heads, tau_s, row_titles=titles, flags=flags)
    _lateral_next_to_titles(fig, hdr["rows"])
    return fig


def _row_title(c):
    """Rotated row title of a case on two lines."""
    if c.kind == "iles":
        return c.label.replace(", ", ",\n", 1)
    return c.label.replace("IC, ", "IC,\n") if len(c.label) > 16 else c.label.replace(", ", ",\n", 1)


def fig_pressure_vorticity(ctx):
    """Vorticity at t = 0 and 20 and pressure with velocity vectors at t = 20, iLES against three neural solvers."""
    C.use_style()
    pinn = _single_cases(MAP_ROWS)
    phys = pinn[-1].phys
    iles = _standard_iles(C.iles_cases(phys, "single", grids=(280,)), log=ctx.log)
    pinn = [C.on_iles_grid(c, PV_TIMES, log=ctx.log) for c in pinn]
    return _pv_figure(iles + pinn, phys, log=ctx.log)


# ---- difference maps ----
def _periodic_interp(ref, x, y, Ly):
    """Bilinear interpolant of an iLES field (xr, yr, F) at the nodes (x, y), periodic in y."""
    from scipy.interpolate import RegularGridInterpolator
    xr, yr, Fr = ref
    yw = np.concatenate([yr, [yr[0] + Ly]])
    Fw = np.concatenate([Fr, Fr[:, :1]], axis=1)
    it = RegularGridInterpolator((np.asarray(xr, float), yw), Fw)
    X, Yg = np.meshgrid(np.asarray(x, float), np.mod(np.asarray(y, float) - yr[0], Ly) + yr[0], indexing="ij")
    return it(np.stack([X.ravel(), Yg.ravel()], 1)).reshape(X.shape)


def _difference_figure(rows, ref, phys, times):
    """Maps of Y_h - Y_h,iLES, one row per case and one column per time. Red means more heavy fluid than iLES."""
    C.use_style()
    tau_s = C.time_scale(phys)
    panels = []
    for c in rows:
        row = []
        for t in times:
            a, b = C.snapshot(c, "Y", t), C.snapshot(ref, "Y", t)
            if a is None or b is None:
                raise C.NeedsData(f"Y_h at t = {t:g} ({c.label if a is None else ref.label})")
            row.append((a[0], a[1], a[2] - _periodic_interp(b, a[0], a[1], phys.Ly)))
        panels.append((c, row))
    titles = [_row_title(c) for c, _ in panels]
    fig, axs, cax = C.map_grid(len(panels), len(times), phys, hspace=MAP_HSPACE, left=_map_left(titles))
    for i, (c, row) in enumerate(panels):
        for j, (x, y, D) in enumerate(row):
            m = C.draw_map(axs[i, j], x, y, D, cmap=DIFF_CMAP, vmin=-1.0, vmax=1.0)
    cb = fig.colorbar(m, cax=cax)
    cb.set_ticks(list(DIFF_TICKS))
    cb.ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(_math_tick))
    cb.set_label(DY_LABEL)
    # gray frame around panels beyond the validated window of their solver
    flags = {(i, j) for i, (c, _) in enumerate(panels) for j, t in enumerate(times) if t > c.t_ok + 1e-9}
    hdr = C.column_headers(fig, axs, list(times), tau_s, row_titles=titles, flags=flags)
    _lateral_next_to_titles(fig, hdr["rows"])
    return fig


def fig_difference_Y(ctx):
    """Maps of the difference in heavy-fluid mass fraction between three neural solvers and the iLES."""
    C.use_style()
    phys = C.load_config(C.RUNS["chain"]).physics
    refs = _standard_iles(C.require_iles(phys, "single", grids=(280,)), log=ctx.log)
    if not refs:
        raise C.NeedsData("iLES N280 with the standard interface")
    cases = [C.on_iles_grid(c, DIFF_TIMES, log=ctx.log) for c in _single_cases(MAP_ROWS)]
    return _difference_figure(cases, refs[0], phys, DIFF_TIMES)


FIGURES = {
    "supp/mixing": fig_mixing,
    "supp/mixing_profiles": fig_mixing_profiles,
    "main/pressure_vorticity": fig_pressure_vorticity,
    "supp/difference_Y": fig_difference_Y,
}
