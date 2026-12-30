"""Figure of the vortex roll-up experiments in two files, one with the curves against time and one with the Y_h maps.

    python scripts/vortex_rollup/experiments_figure.py

The data come from experiments_series.py, experiments_fields.py, experiments_residual.py, and experiments_collect.py,
in this order. Writes results/figures/supp/vortex_rollup_experiments_{lines,maps}.{pdf,png}.
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
sys.dont_write_bytecode = True

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("RTPINN_DATA") or CODE).resolve()  # the folder that holds results/
sys.path.insert(0, str(CODE))
CACHE = ROOT / "results" / "figures" / "cache" / "vortex_rollup_experiments"
OUT = ROOT / "results" / "figures" / "supp"

import matplotlib as mpl  # noqa: E402

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from rtpinn.figs import common as C  # noqa: E402

DPI = 400
PINN = ("nl05_chain_w5", "nl05_chain_w5_causal", "nl05_chain_w20", "nl05_chain_w20_epochs4x",
        "nl05_chain_iles_seeded_t15")  # columns of the maps after the iLES
COL = {"nl05_chain_w5": C.FWD_COLORS["chain"], "nl05_chain_w20": C.CHAIN_W20_COLOR,
       "nl05_chain_w20_epochs4x": "#E8590C", "nl05_chain_w5_causal": "#C51B7D",
       "nl05_chain_iles_seeded_t15": "#007F99", "N560": C.ILES_COLORS[560], "N1120": C.ILES_COLORS[1120]}
LAB = {"nl05_chain_w5": C.SOLVER_LABELS["chain"], "nl05_chain_w20": r"PINN, one$\,\approx\,1.1\,\tau_0$ window",
       "nl05_chain_w20_epochs4x": r"PINN, one$\,\approx\,1.1\,\tau_0$ window, 4× epochs",
       "nl05_chain_w5_causal": "PINN, marching, causal weights",
       "nl05_chain_iles_seeded_t15": r"PINN, iLES-seeded at $t/\tau_0 = 0.85$", "N560": C.iles_label(560),
       "N1120": C.iles_label(1120)}
# column headers of the maps
HEAD = {"N560": "iLES,\n" + r"$N_\mathrm{pts} = 560$", "nl05_chain_w5": "Marching\nsolver",
        "nl05_chain_w5_causal": "Marching,\ncausal weights",
        "nl05_chain_w20": "One" + r"$\,\approx\,1.1\,\tau_0$" + "\nwindow",
        "nl05_chain_w20_epochs4x": "One" + r"$\,\approx\,1.1\,\tau_0$" + "\nwindow, 4×\nepochs",
        "nl05_chain_iles_seeded_t15": "iLES-seeded at\n" + r"$t/\tau_0 = 0.85$"}
DRAW = ("N1120", "N560", "nl05_chain_w20", "nl05_chain_w20_epochs4x", "nl05_chain_iles_seeded_t15",
        "nl05_chain_w5_causal", "nl05_chain_w5")
Z = {"N1120": 2.0, "N560": 2.05, "nl05_chain_w20": 2.2, "nl05_chain_w20_epochs4x": 2.25,
     "nl05_chain_iles_seeded_t15": 2.3, "nl05_chain_w5_causal": 2.35, "nl05_chain_w5": 2.4}
# end of the validated time of the trainings that FADE does not list
T_OK = 20.0
T_END = 30.0
# end of the validated time of the two marching solvers, after which their curves fade
FADE = {"nl05_chain_w5": C.trust_window(Path(C.RUNS["chain"]).name, T_END)[0],
        "nl05_chain_w20": C.trust_window(Path(C.RUNS["chain_w20"]).name, T_END)[0]}
# start of the shading in the line panels
T_SHADE = min(FADE.values())
SEEDED_FROM = {"h": 15.0, "hdot": 17.5, "fold": 15.0}  # first drawn times of the seeded training, a fit before t = 15
MAP_T = (15.0, 17.5, 20.0, 25.0)
MAP_COLS = ("N560",) + PINN
Y0 = np.pi / 8
HX = 2.8  # height range of the maps [-]

# ---- layout [in] ----
W = C.WIDTH_DOUBLE  # figure width
L_LEFT, L_GAP, L_RIGHT = 0.62, 0.74, 0.12
L_H = 1.75
LEG_GAP = 0.06
LETTER = 0.22
XLAB = 0.45
M_LEFT, M_RIGHT, M_WS, M_HS = 0.58, 0.74, 0.07, 0.30  # margins, column gap, and row gap of the maps
M_HEAD = 0.50  # room for headers of three lines
ILES_LINE_COLOR = C.FRAME_COLOR  # iLES contour Y_h = 1/2 on the maps
M_BOTTOM = 0.47


def step_xy(e0, e1, v):
    xs, ys = [], []
    for a, b, r in zip(e0, e1, v):
        xs += [a, b]
        ys += [r, r]
    return np.asarray(xs), np.asarray(ys)


def blank():
    return Line2D([], [], ls="none", marker=None, color="none", label="", gid="sample")


def draw_run(ax, k, ts, ys, tau0, **kw):
    """y(t) of training k against t/tau_0 (ts in solver units), faded beyond the validated time if FADE has one."""
    ts, ys = np.asarray(ts, float), np.asarray(ys, float)
    if k in FADE:
        c = SimpleNamespace(t_ok=FADE[k], t_marg=T_END, color=COL[k], phys=None)
        return C.plot_trusted(ax, c, ts, ys, t_scale=tau0, **kw)
    return ax.plot(ts / tau0, ys, **kw)


def legend_height(handles, ncol):
    """Height [in] of a figure legend and the line width [pt] of its frame, measured on a scratch figure."""
    fig = plt.figure(figsize=(W, 3.0))
    leg = fig.legend(handles=handles, loc="upper center", ncol=ncol, borderaxespad=0.0)
    fig.canvas.draw()
    h = leg.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi
    lw = float(leg.get_frame().get_linewidth()) if leg.get_frame_on() else 0.0
    plt.close(fig)
    return h, lw


def map_windows(meas):
    """Height range (x_lo, x_lo + HX) of each map row, from 0.15 below the lowest spike tip, rounded down to 0.05. The
    training with causal weights counts only to T_OK."""
    Lx2 = 0.5 * 8.79645943005142
    out = {}
    for t in MAP_T:
        row = meas["per_t"][f"{t:g}"]
        keys = ["N560", "N1120"] + [k for k in PINN if not (k == "nl05_chain_w5_causal" and t > T_OK)]
        tips = [Lx2 - row[k]["a_s"] for k in keys if row.get(k) and row[k].get("a_s") is not None]
        lo = np.floor((min(tips) - 0.15) / 0.05) * 0.05
        out[t] = (float(lo), float(lo + HX))
    return out


def build_lines(meas, ser, phys):
    """Mixing width, growth rate, fold fractions, and PDE residual of the iLES and the experiments against time."""
    tau0, lam0, U0 = float(ser["tau0"]), float(ser["lambda0"]), float(ser["U0"])
    t = np.asarray(ser["t"], float)
    smp = {k: C.sample(LAB[k], color=COL[k]) for k in COL}
    # legend rows: marching solvers, trainings with a first window of 20 time units (about 1.1 tau_0), and iLES
    rows = [[smp["nl05_chain_w5"], smp["nl05_chain_w5_causal"], smp["nl05_chain_iles_seeded_t15"]],
            [smp["nl05_chain_w20"], smp["nl05_chain_w20_epochs4x"], blank()], [smp["N560"], smp["N1120"], blank()]]
    handles = [r[j] for j in range(3) for r in rows]
    leg_h, lw_frame = legend_height(handles, 3)
    leg_top = (0.5 * lw_frame + 0.5) / 72.0
    top_line1 = leg_top + leg_h + LEG_GAP + LETTER
    top_line2 = top_line1 + L_H + XLAB + LETTER
    H = top_line2 + L_H + XLAB + 0.04
    fig = plt.figure(figsize=(W, H))
    pw_l = (W - L_LEFT - L_GAP - L_RIGHT) / 2.0

    def ax_at(x0, ytop, w, h):
        return fig.add_axes([x0 / W, (H - ytop - h) / H, w / W, h / H])

    ah = ax_at(L_LEFT, top_line1, pw_l, L_H)
    av = ax_at(L_LEFT + pw_l + L_GAP, top_line1, pw_l, L_H)
    af = ax_at(L_LEFT, top_line2, pw_l, L_H)
    ar = ax_at(L_LEFT + pw_l + L_GAP, top_line2, pw_l, L_H)
    axl = [ah, av, af, ar]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0 - leg_top / H),
               bbox_transform=fig.transFigure, borderaxespad=0.0)
    x_hi = 1.005 * T_END / tau0

    # mixing width and growth rate
    for k in DRAW:
        h, hd = np.asarray(ser[f"{k}_h"], float), np.asarray(ser[f"{k}_hdot"], float)
        seeded = k == "nl05_chain_iles_seeded_t15"
        m_h = np.isfinite(h) & (t <= T_END + 1e-9) & ((t >= SEEDED_FROM["h"] - 1e-9) if seeded else True)
        m_d = np.isfinite(hd) & (t <= T_END + 1e-9) & ((t >= SEEDED_FROM["hdot"] - 1e-9) if seeded else True)
        kw = dict(color=COL[k], lw=C.LW["data"], zorder=Z[k], solid_capstyle="butt")
        draw_run(ah, k, t[m_h], h[m_h] / lam0, tau0, **kw)
        draw_run(av, k, t[m_d], hd[m_d] / U0, tau0, **kw)

    # fold fractions, of the iLES on N560 only (the dumps of N1120 are 5 time units apart)
    tt = np.array(sorted(float(s) for s in meas["per_t"]))
    for k in [k for k in DRAW if k != "N1120"]:
        for q, ls in (("f_fold5", "-"), ("f_fold3", C.LS["pass"])):
            xs, ys = [], []
            for tv in tt:
                e = meas["per_t"][f"{tv:g}"].get(k, {})
                if e.get(q) is None or (k == "nl05_chain_iles_seeded_t15" and tv < SEEDED_FROM["fold"] - 1e-9):
                    continue
                xs.append(tv)
                ys.append(e[q])
            draw_run(af, k, xs, ys, tau0, color=COL[k], lw=C.LW["data"], ls=ls, zorder=Z[k], solid_capstyle="butt",
                     dash_capstyle="butt")

    # residual ratio in bins of 2.5 time units
    for k in [k for k in DRAW if k in PINN]:
        b = meas["residual_bins"][k]
        xs, ys = step_xy([r["t0"] / tau0 for r in b], [r["t1"] / tau0 for r in b], [r["ratio"] for r in b])
        ar.plot(xs, ys, color=COL[k], lw=C.LW["data"], zorder=Z[k], solid_joinstyle="miter", solid_capstyle="butt")
    ar.set_yscale("log")

    for ax in axl:
        ax.set_xlim(0.0, x_hi)
        ax.set_xlabel(C.LABELS["time"])
    ah.set_ylabel(C.LABELS["h"])
    av.set_ylabel(C.LABELS["hdot"])
    af.set_ylabel(r"Fold fractions $F_3$, $F_5$ [-]")
    ar.set_ylabel(C.LABELS["llf"])
    C.auto_lim(ah)
    C.auto_lim(av)
    C.auto_lim(af, lo=0.0)
    vals = [r["ratio"] for k in PINN for r in meas["residual_bins"][k]]
    ar.set_ylim(10 ** np.floor(np.log10(min(vals))), 2.0 * max(vals))
    for ax in axl:
        ax.axvspan(T_SHADE / tau0, x_hi, facecolor=C.SPAN_COLOR, edgecolor="none", lw=0, zorder=0.2, gid="span")
        ax.set_xlim(0.0, x_hi)
    ref = C.ref_color(ar)
    ar.axhline(0.5, color=ref, ls=C.LS["pass"], lw=C.LW["ref"], gid="ref", zorder=1.6)
    ar.axhline(1.0, color=ref, ls=C.LS["frozen"], lw=C.LW["ref"], gid="ref", zorder=1.6)
    for ax, s in zip(axl, "abcd"):
        C.panel_label(ax, f"({s})")
    params, notes = C.box_lines(phys)
    C.param_box(ah, params=params, notes=notes, prefer=("upper left", "center left"), fallback=None, spans="avoid")
    lst = [C.sample(r"$F_5$", color="k"), C.sample(r"$F_3$", color="k", ls=C.LS["pass"])]
    C.legend(af, handles=lst, prefer=("upper left", "center left"), fallback=None, spans="avoid")
    lev = [C.label_level(ar, y, text, xs=(0.02, 0.3, 0.5), fallback=None)
           for y, text in ((1.0, "frozen"), (0.5, "pass"))]
    if None in lev:  # a legend where the two labels find no room
        for v in lev:
            if v is not None:
                v.remove()
        hl = [C.sample("frozen field", color=ref, ls=C.LS["frozen"], lw=C.LW["ref"]),
              C.sample("pass level", color=ref, ls=C.LS["pass"], lw=C.LW["ref"])]
        C.legend(ar, handles=hl, prefer=("upper left", "center left"), fallback=None, spans="avoid")
    return fig


def build_maps(meas, ser):
    """Y_h maps of the iLES and of each experiment at the times MAP_T, with the iLES interface on every map."""
    tau0 = float(ser["tau0"])
    pw_m = (W - M_LEFT - M_RIGHT - (len(MAP_COLS) - 1) * M_WS) / len(MAP_COLS)
    ph_m = pw_m * np.pi / HX
    top_maps = LETTER + M_HEAD
    H = top_maps + len(MAP_T) * ph_m + (len(MAP_T) - 1) * M_HS + M_BOTTOM
    fig = plt.figure(figsize=(W, H))

    def ax_at(x0, ytop, w, h):
        return fig.add_axes([x0 / W, (H - ytop - h) / H, w / W, h / H])

    maps = {}
    for k in MAP_COLS:
        with np.load(CACHE / f"fields_{k}.npz") as z:
            ts = [round(float(v), 6) for v in z["t"]]
            maps[k] = (np.asarray(z["x"], float), np.asarray(z["y"], float),
                       {tv: np.asarray(z["Y"][ts.index(round(tv, 6))], float) for tv in MAP_T})
    xw = map_windows(meas)
    axm = np.empty((len(MAP_T), len(MAP_COLS)), dtype=object)
    mesh = None
    for i, tv in enumerate(MAP_T):
        lo, hi = xw[tv]
        xr, yr, Yr = maps["N560"][0], maps["N560"][1], maps["N560"][2][tv]
        for j, k in enumerate(MAP_COLS):
            x0 = M_LEFT + j * (pw_m + M_WS)
            ytop = top_maps + i * (ph_m + M_HS)
            ax = ax_at(x0, ytop, pw_m, ph_m)
            axm[i, j] = ax
            x, y, Ys = maps[k]
            Y = Ys[tv]
            dx, dy = x[1] - x[0], y[1] - y[0]
            ix = (x >= lo - 2 * dx) & (x <= hi + 2 * dx)
            iy = (y >= Y0 - 2 * dy) & (y <= Y0 + np.pi + 2 * dy)
            mesh = ax.pcolormesh(x[ix], y[iy], Y[np.ix_(ix, iy)].T, cmap=C.Y_CMAP, vmin=C.Y_LIM[0], vmax=C.Y_LIM[1],
                                 shading="gouraud", rasterized=True)
            ixr = (xr >= lo - 2 * dx) & (xr <= hi + 2 * dx)
            iyr = (yr >= Y0 - 2 * dy) & (yr <= Y0 + np.pi + 2 * dy)
            ax.contour(xr[ixr], yr[iyr], Yr[np.ix_(ixr, iyr)].T, levels=[0.5], colors=ILES_LINE_COLOR,
                       linewidths=0.7, zorder=3)
            ax.set_xlim(lo, hi)
            ax.set_ylim(Y0, Y0 + np.pi)
            ax.set_aspect("equal")
            ax.grid(False)
            ax.set_xticks([v for v in np.arange(np.ceil(lo + 0.1), hi - 0.1 + 1e-9, 1.0)])  # none at the edges
            ax.set_yticks([1.0, 2.0, 3.0])
            ax.tick_params(labelleft=(j == 0), labelbottom=True, pad=3.0 + C.LW["frame"])
    cax = fig.add_axes([(W - M_RIGHT + 0.08) / W, (M_BOTTOM) / H, 0.09 / W,
                        (len(MAP_T) * ph_m + (len(MAP_T) - 1) * M_HS) / H])
    cb = fig.colorbar(mesh, cax=cax, ticks=C.Y_TICKS)
    cb.set_label(C.LABELS["Y"], fontsize=C.FS["label"])
    cb.ax.tick_params(labelsize=C.FS["tick"])
    gx0, gx1 = M_LEFT, M_LEFT + len(MAP_COLS) * pw_m + (len(MAP_COLS) - 1) * M_WS
    fig.text(0.5 * (gx0 + gx1) / W, 0.04 / H, C.LABELS["height"], ha="center", va="bottom", fontsize=C.FS["label"])
    fig.text(0.04 / W, (M_BOTTOM + 0.5 * (H - top_maps - M_BOTTOM)) / H, C.LABELS["lateral"], rotation=90, ha="left",
             va="center", fontsize=C.FS["label"])
    headers = [HEAD[k] for k in MAP_COLS]
    # light-gray frames around the maps beyond the validated time
    flags = {(i, j) for i, tv in enumerate(MAP_T) for j, k in enumerate(MAP_COLS)
             if k in PINN and tv > FADE.get(k, T_OK) + 1e-9}
    C.column_headers(fig, axm, headers, tau0, row_titles=[C.t_text(tv, tau0) for tv in MAP_T], flags=flags)
    fig.text(0.04 / W, 1.0 - (top_maps - M_HEAD + 0.02) / H, "(e)", ha="left", va="bottom", fontsize=C.FS["panel"])
    return fig


def main():
    OUT.mkdir(exist_ok=True)
    meas = json.loads((CACHE / "measures.json").read_text(encoding="utf-8"))
    ser = np.load(CACHE / "series.npz")
    C.use_style()
    from rtpinn.config import RunCfg
    phys = RunCfg.load(ROOT / "results/growth/nl05_chain_w20/w00/config.json").physics
    for part, fig in (("lines", build_lines(meas, ser, phys)), ("maps", build_maps(meas, ser))):
        with mpl.rc_context({"savefig.bbox": "standard"}):
            for ext in ("pdf", "png"):
                fig.savefig(OUT / f"vortex_rollup_experiments_{part}.{ext}", dpi=DPI,
                            metadata=C.PDF_INFO if ext == "pdf" else None)
        print(f"[saved] {OUT / f'vortex_rollup_experiments_{part}.pdf'} ({fig.get_size_inches()[0]:.2f} x "
              f"{fig.get_size_inches()[1]:.2f} in)", flush=True)
        plt.close(fig)


if __name__ == "__main__":
    main()
