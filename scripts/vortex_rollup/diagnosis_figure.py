"""Figure of the missing vortex roll-up, with the first window of the marching solver nl05_chain_w20 beside the iLES.

    python scripts/vortex_rollup/diagnosis_figure.py

Draws vortex_rollup_diag.json and vortex_rollup_figdata.npz (written by diagnosis_measures.py into
results/figures/cache/vortex_rollup_diag). The maps go to vortex_rollup_diag_maps and the line plots to
vortex_rollup_diag_lines (.png, .pdf) in results/figures/supp.
"""
import json
import os
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm, SymLogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ROOT = os.environ.get("RTPINN_DATA") or CODE  # the folder that holds results/
CACHE = os.path.join(ROOT, "results", "figures", "cache", "vortex_rollup_diag")
OUT = os.path.join(ROOT, "results", "figures", "supp")
sys.path.insert(0, CODE)
from rtpinn.figs import common as C  # noqa: E402
from rtpinn.figs.evolution import _curve_points  # noqa: E402

TAU0 = 17.72  # (lambda_0 / (A_t g))^(1/2)
XL = (3.05, 5.55)  # x range of the maps
YL = (np.pi / 8, 5 * np.pi / 8)  # one wavelength, with the spike in the middle
OM_LIN, OM_MAX = 1.0, 100.0  # linear range and limit of the vorticity color scale
COL = {"pinn": C.CHAIN_W20_COLOR, "iles560": C.ILES_COLORS[560], "iles1120": C.ILES_COLORS[1120],
       "fit": "#E69F00", "pts": "k"}
PINN_HEAD = r"One$\,\approx\,1.1\,\tau_0$ window"  # header of a map column
LR_COLOR = "#1f77b4"  # learning rate curve and label
FIT_LS = (0, (5, 2.5))


def g_legend_spot(fig, ax, leg, avoid=(), pad_pt=2.0, xs=np.linspace(0.40, 0.95, 111)):
    """Move leg along the bottom of ax to the leftmost anchor x (axes fraction) that keeps pad_pt from the curves and
    from the texts in avoid. Returns False if there is no such place."""
    from matplotlib.transforms import Bbox
    r = fig.canvas.get_renderer()
    pad = pad_pt * fig.dpi / 72.0
    P = _curve_points(ax, r)
    boxes = [t.get_window_extent(r) for t in avoid if t.get_text()]
    for x in xs:
        leg.set_bbox_to_anchor((x, 0.0), transform=ax.transAxes)
        bb = leg.get_window_extent(r)
        x0, y0, x1, y1 = bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad
        if np.any((P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)):
            continue
        if any(b.overlaps(Bbox.from_extents(x0, y0, x1, y1)) for b in boxes):
            continue
        return True
    return False


def bottom_spot(fig, axes, leg, pad_pt=2.0, xs=np.linspace(0.0, 1.0, 201)):
    """Move leg to the place at the bottom of axes[0] that covers the fewest curve points of all axes, and to the most
    central one of equal places."""
    r = fig.canvas.get_renderer()
    pad = pad_pt * fig.dpi / 72.0
    P = np.vstack([_curve_points(a, r) for a in axes])
    axbb = axes[0].get_window_extent(r)
    best = None
    for x in xs:
        leg.set_bbox_to_anchor((x, 0.0), transform=axes[0].transAxes)
        bb = leg.get_window_extent(r)
        if bb.x0 < axbb.x0 - 0.5 or bb.x1 > axbb.x1 + 0.5:
            continue
        n = int(np.sum((P[:, 0] > bb.x0 - pad) & (P[:, 0] < bb.x1 + pad) & (P[:, 1] > bb.y0 - pad)
                       & (P[:, 1] < bb.y1 + pad)))
        key = (n, abs(0.5 * (bb.x0 + bb.x1) - 0.5 * (axbb.x0 + axbb.x1)))
        if best is None or key < best[0]:
            best = (key, float(x))
    leg.set_bbox_to_anchor((best[1], 0.0), transform=axes[0].transAxes)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = json.load(open(os.path.join(CACHE, "vortex_rollup_diag.json")))
    z = np.load(os.path.join(CACHE, "vortex_rollup_figdata.npz"))
    st = "fitst_Y" in z.files  # line plots: fit to the iLES history, else to the snapshot
    fk = "fitst" if st else "fit"
    LAB = {"pinn": r"PINN, one$\,\approx\,1.1\,\tau_0$ window", "iles560": C.iles_label(560),
           "iles1120": C.iles_label(1120),
           "fit": "network fitted to the iLES" + (" history" if st else " snapshot")}
    DELTA = d["setup"]["Delta"]
    C.use_style()
    FS = C.FS
    x, y = z["x"], z["y"]
    W = 7.0
    # ---- layout [in] ----
    left, right = 0.52, 0.78  # margins of the map block
    gap = 0.06
    pw = (W - left - right - 3 * gap) / 4.0  # map width
    ph = pw * (YL[1] - YL[0]) / (XL[1] - XL[0])
    top = 0.50  # headers of the maps
    xlab = 0.48  # tick labels and x label below the maps
    cb_h, cb_lab = 0.08, 0.38  # color bar, and the ticks and label below it
    head3 = 0.50  # headers of the third map row
    lp_w, lp_h = 1.43, 1.45  # size of a line panel
    lp_left, lp_gapx = 0.62, 0.76  # left margin and column gap of the line panels
    leg_h = 0.72  # legend and panel headers above the line panels
    lp_top_gap = 0.52  # tick labels and x label below the third map row
    lp_gapy = 0.70  # row gap of the line panels
    H = (top + 2 * ph + gap + xlab + cb_h + cb_lab + head3 + ph + lp_top_gap + leg_h + 2 * lp_h + lp_gapy + 0.50)
    fig = plt.figure(figsize=(W, H))

    def ax_at(x0, y_top, w, h):
        return fig.add_axes([x0 / W, (H - y_top - h) / H, w / W, h / H])

    def map_ax(y_top, j):
        ax = ax_at(left + j * (pw + gap), y_top, pw, ph)
        ax.set_xlim(*XL)
        ax.set_ylim(*YL)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xticks([3.5, 4.5, 5.5])
        ax.set_yticks([0.5, 1.0, 1.5])
        ax.tick_params(labelleft=(j == 0), labelbottom=False, pad=3.0)
        return ax

    def header(ax, txt):
        ax.annotate(txt, xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=FS["title"])

    def row_title(ax, txt):  # 6 pt left of the tick labels
        ax.annotate(txt, xy=(0, 0.5), xycoords="axes fraction", xytext=(-20, 0), textcoords="offset points",
                    rotation=90, ha="right", va="center", fontsize=FS["title"])

    lab_x = -(left - 0.05) / pw  # panel letters 0.05 in from the left edge

    def periodic(F):
        return np.r_[y, y[0] + y.size * (y[1] - y[0])], np.c_[F, F[:, :1]].T

    om_norm = SymLogNorm(linthresh=OM_LIN, linscale=1.0, vmin=-OM_MAX, vmax=OM_MAX, base=10)
    y1 = top
    y2 = top + ph + gap
    rows = {}
    for t, ytop in ((15.0, y1), (20.0, y2)):
        axs = [map_ax(ytop, j) for j in range(4)]
        mY = C.draw_map(axs[0], x, y, z[f"map_Y_iles_{t:g}"], cmap=C.Y_CMAP, vmin=0, vmax=1)
        C.draw_map(axs[1], x, y, z[f"map_Y_pinn_{t:g}"], cmap=C.Y_CMAP, vmin=0, vmax=1)
        mO = C.draw_map(axs[2], x, y, z[f"map_O_iles_{t:g}"] * TAU0, cmap="bwr", norm=om_norm)
        C.draw_map(axs[3], x, y, z[f"map_O_pinn_{t:g}"] * TAU0, cmap="bwr", norm=om_norm)
        rows[t] = axs
        row_title(axs[0], C.t_text(t, TAU0))
    for ax, txt in zip(rows[15.0], [LAB["iles560"], PINN_HEAD, LAB["iles560"], PINN_HEAD]):
        header(ax, txt)
    for j, txt in ((0, C.LABELS["Y"]), (2, C.LABELS["omega"])):  # field of each column pair
        xc = (left + j * (pw + gap) + pw + 0.5 * gap) / W
        fig.text(xc, 1 - (y1 - 0.24) / H, txt, ha="center", va="bottom", fontsize=FS["title"])
    for ax in rows[20.0]:
        ax.tick_params(labelbottom=True)
    C.panel_label(rows[15.0][0], "(a)").set_position((lab_x, 1.02))
    xmid = (left + 2 * pw + 1.5 * gap) / W
    fig.text(xmid, 1 - (y2 + ph + 0.22) / H, C.LABELS["height"], ha="center", va="top", fontsize=FS["label"])
    # color bars
    ycb = y2 + ph + xlab
    cbw = 2 * pw + gap - 0.25
    caY = ax_at(left, ycb, cbw, cb_h)
    caO = ax_at(left + 2 * (pw + gap) + 0.25, ycb, cbw, cb_h)
    cb = fig.colorbar(mY, cax=caY, orientation="horizontal")
    cb.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cb.set_label(C.LABELS["Y"], fontsize=FS["label"], labelpad=2)
    cb = fig.colorbar(mO, cax=caO, orientation="horizontal")
    cb.set_ticks([-100, -10, -1, 0, 1, 10, 100])
    cb.ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    cb.ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    cb.set_label(C.LABELS["omega"], fontsize=FS["label"], labelpad=2)
    for c_ in (caY, caO):
        c_.tick_params(labelsize=FS["tick"])
    # ---- fitted network, collocation points, and residual ----
    y3 = ycb + cb_h + cb_lab + head3
    b = [map_ax(y3, j) for j in range(4)]
    for ax in b:
        ax.tick_params(labelbottom=True)
    # maps of the snapshot fit, also where the line plots show the history fit
    C.draw_map(b[0], x, y, z["fit_Y"], cmap=C.Y_CMAP, vmin=0, vmax=1)
    C.draw_map(b[1], x, y, z["fit_omega"] * TAU0, cmap="bwr", norm=om_norm)
    band, halo = z["band_15"].astype(float), z["halo_15"].astype(float)
    shade = np.where(band > 0, 0.72, np.where(halo > 0, 0.90, 1.0))
    C.draw_map(b[2], x, y, shade, cmap="gray", vmin=0, vmax=1, shading="nearest")
    P = z["pts_ckpt_15"]
    yf = YL[0] + np.mod(P[:, 2] - YL[0], np.pi / 2)
    inz = (P[:, 1] >= XL[0]) & (P[:, 1] <= XL[1])
    b[2].plot(P[inz, 1], yf[inz], ls="none", marker="o", ms=1.5, mec="none", mfc=COL["pts"], zorder=3)
    yy, Fp = periodic(z["Ypinn_15"])
    b[2].contour(x, yy, Fp, levels=[0.5], colors="k", linewidths=0.6, zorder=2)
    mR = C.draw_map(b[3], x, y, z["r2_15"], cmap="viridis", norm=LogNorm(1e-2, 1e1))
    b[3].contour(x, yy, Fp, levels=[0.5], colors="w", linewidths=0.6)
    for ax, txt in zip(b, [r"$Y_h$", r"$\omega_z\tau_0$", "PDE points", r"Residual $r^2/\mathcal{L}_\mathrm{f}$"]):
        header(ax, txt)
    for j, txt in ((0, "Network fitted to the iLES snapshot, " + C.t_text(20, TAU0)),
                   (2, LAB["pinn"] + ", " + C.t_text(15, TAU0))):
        xc = (left + j * (pw + gap) + pw + 0.5 * gap) / W
        fig.text(xc, 1 - (y3 - 0.24) / H, txt, ha="center", va="bottom", fontsize=FS["title"])
    caR = ax_at(left + 4 * pw + 3 * gap + 0.08, y3, 0.09, ph)
    cb = fig.colorbar(mR, cax=caR)
    cb.ax.tick_params(labelsize=FS["tick"])
    cb.set_label(r"Ratio $r^2/\mathcal{L}_\mathrm{f}$ [-]", fontsize=FS["label"], labelpad=2)
    C.panel_label(b[0], "(b)").set_position((lab_x, 1.02))
    fig.text(xmid, 1 - (y3 + ph + 0.22) / H, C.LABELS["height"], ha="center", va="top", fontsize=FS["label"])
    # ---- line plots ----
    yl0 = y3 + ph + lp_top_gap + leg_h
    lx = [lp_left + k * (lp_w + lp_gapx) for k in range(3)]
    A = [[ax_at(lx[k], yl0 + r * (lp_h + lp_gapy), lp_w, lp_h) for k in range(3)] for r in range(2)]
    hm = z["spec_m"][4::4][:35]

    def spec(ax, kind, ylab):
        sc = TAU0 ** 2 if kind == "O" else 1.0
        for k in ("iles1120", "iles560", "pinn"):
            ax.plot(hm, z[f"spec{kind}_{k}_20"][hm] * sc, color=COL[k], lw=C.LW["data"], zorder=3 if k == "pinn" else 2)
        ax.plot(hm, z[f"spec{kind}_{fk}_20"][hm] * sc, color=COL["fit"], lw=C.LW["data"], ls=FIT_LS, zorder=4)
        ax.set_xscale("log")
        ax.set_xlim(4, 140)
        ax.set_xticks([4, 10, 40, 100])
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.set_xlabel(C.LABELS["mode_no"])
        ax.set_ylabel(ylab)
        C.set_log_lim(ax, [z[f"spec{kind}_{k}_20"][hm] * sc for k in ("iles1120", "iles560", "pinn", fk)], axis="y")
        C.time_label(ax, 20, TAU0)
    spec(A[0][0], "Y", C.LABELS["spec_Y"])
    spec(A[0][1], "O", r"Spectrum $E_\omega$ [-]")
    # vorticity across the spike stem
    ax = A[0][2]
    for k in ("iles1120", "iles560", "pinn", fk):
        c = "fit" if k == fk else k
        ax.plot(z[f"cut_s_{k}_20"] / DELTA, z[f"cut_O_{k}_20"] * TAU0, color=COL[c], lw=C.LW["data"],
                ls=FIT_LS if c == "fit" else "-", zorder=4 if c == "fit" else 3)
    ax.set_xlim(-6, 6)
    ax.set_xticks([-6, -3, 0, 3, 6])
    ax.set_ylim(-5, 70)
    ax.set_xlabel(r"Normal distance $s/\Delta$ [-]")
    ax.set_ylabel(C.LABELS["omega"])
    C.time_label(ax, 20, TAU0)
    # thickness of the vortex sheet and of the interface against time
    ax = A[1][0]
    ts = [2.5, 5.0, 10.0, 15.0, 20.0]
    for k in ("iles1120", "iles560", "pinn"):
        tt = [t for t in ts if k in d["flank_cuts"][f"{t:g}"]]
        T = np.array(tt) / TAU0
        ax.plot(T, [d["flank_cuts"][f"{t:g}"][k]["delta_omega_over_Delta"] for t in tt], color=COL[k],
                lw=C.LW["data"], marker="o", ms=4.0, zorder=3)
        ax.plot(T, [d["flank_cuts"][f"{t:g}"][k]["delta_Y_over_Delta"] for t in tt], color=COL[k], lw=C.LW["data"],
                ls=FIT_LS, marker="s", ms=3.6, zorder=3)
    ax.set_xlim(0, 1.2)
    ax.set_ylim(0, 2.6)
    ax.set_xlabel(C.LABELS["time"])
    ax.set_ylabel(r"Thickness $\delta/\Delta$ [-]")
    ax.legend(handles=[C.sample(r"$\delta_\omega$", ls="-", marker="o"),
                       C.sample(r"$\delta_Y$", ls=FIT_LS, marker="s")],
              loc="upper center", ncol=2, fontsize=FS["legend"], handlelength=2.4, columnspacing=1.0)
    # residual, vorticity, and collocation points against the distance from the interface
    ax = A[1][1]
    db = z["dist_bins"]
    dc = 0.5 * (db[1:] + db[:-1])
    ax.plot(dc, z["dprof_r_15"], color=COL["pinn"], lw=C.LW["data"], zorder=3)
    ax.plot(dc, z["dprof_o_15"], color=COL["pinn"], lw=C.LW["data"], ls=FIT_LS, zorder=3)
    ax.plot(dc, np.where(z["dprof_o_iles_15"] > 0, z["dprof_o_iles_15"], np.nan), color=COL["iles560"],
            lw=C.LW["data"], ls=FIT_LS, zorder=2)
    ax.plot(dc, np.where(z["dprof_p_15"] > 0, z["dprof_p_15"], np.nan), color=COL["pts"], lw=C.LW["data"],
            ls=(0, (1.2, 2.0)), zorder=4)
    ax.set_yscale("log")
    ax.set_xlim(-16, 16)
    ax.set_xticks([-16, -8, 0, 8, 16])
    ax.set_ylim(1e-3, 1e2)
    ax.set_xlabel(r"Distance $d/\Delta$ [-]")
    ax.set_ylabel(r"Ratio to mean [-]")
    C.time_label(ax, 15, TAU0)
    # g_legend_spot moves this legend once the layout is final
    ax_g = ax
    leg_g = ax.legend(handles=[C.sample(r"$r^2$", ls="-"), C.sample(r"$|\omega_z|$", ls=FIT_LS),
                               C.sample("points", ls=(0, (1.2, 2.0)))], loc="lower left", bbox_to_anchor=(0.6, 0.0),
                      bbox_transform=ax.transAxes, fontsize=FS["legend"], handlelength=1.8, handletextpad=0.6)
    # PDE loss and learning rate
    ax = A[1][2]
    lc = d["loss_curve"]
    ep, L = np.array(lc["epoch"]), np.array(lc["pde"])
    fresh = np.array(lc["fresh_rows"], bool)
    fit_ = ~fresh
    ax.plot(ep[fit_], L[fit_], color="k", lw=C.LW["data"], marker="o", ms=3.6, zorder=3)
    ax.plot(ep[fresh], L[fresh], ls="none", marker="o", mfc="white", mec="k", mew=C.OPEN_MEW, ms=C.open_ms(), zorder=3)
    ax.set_yscale("log")
    ax.set_xlim(0, 1500)
    ax.set_xticks([0, 500, 1000, 1500])
    ax.set_ylim(4e-3, 2e-1)
    ax.set_xlabel(C.LABELS["epoch"])
    ax.set_ylabel(C.LABELS["loss_pde"])
    ax2 = ax.twinx()
    ax2.plot(ep, np.array(lc["lr"]) * 1e3, color=LR_COLOR, lw=C.LW["ref"], zorder=1)
    ax2.set_ylim(0, 1.1)
    ax2.set_ylabel(r"Learning rate $\times 10^{3}$ [-]", color="k")
    ax2.grid(False)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    # filled markers show the loss on points of earlier steps, open markers that on a new draw before any step on it
    # bottom_spot moves this legend once the layout is final
    leg_h = ax.legend(handles=[C.sample("fitted points", marker="o", ms=3.6),
                                C.sample("unseen points", ls="none", marker="o", mfc="white")],
                       loc="lower left", bbox_to_anchor=(0.2, 0.0), bbox_transform=ax.transAxes,
                       fontsize=FS["legend"], handlelength=1.5)
    ax_h, ax_h2 = ax, ax2
    ax2.text(325, 0.975, "learning rate", ha="left", va="center", fontsize=FS["note"], color=LR_COLOR)
    for k, ax in enumerate([A[0][0], A[0][1], A[0][2], A[1][0], A[1][1], A[1][2]]):
        C.panel_label(ax, "(%s)" % "cdefgh"[k])
    hs = [Line2D([], [], color=COL[k], lw=C.LW["data"], ls=FIT_LS if k == "fit" else "-", label=LAB[k])
          for k in ("pinn", "fit", "iles560", "iles1120")]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 1 - (y3 + ph + lp_top_gap) / H), ncol=2,
               fontsize=FS["legend"], handlelength=2.6, columnspacing=1.5, frameon=True)
    # two files of full width, split above the legend of the line plots
    from matplotlib.transforms import Bbox
    y_split = H - (y3 + ph + 0.44)
    fig.set_dpi(600)  # text extents at the saved resolution
    fig.canvas.draw()
    bottom_spot(fig, [ax_h, ax_h2], leg_h)
    if not g_legend_spot(fig, ax_g, leg_g, avoid=[A[1][2].yaxis.label] + A[1][2].get_yticklabels(), pad_pt=3.0):
        print("WARNING: no spot of (g) keeps its legend 3 pt from the curves; left in the lower left")
        leg_g.set_bbox_to_anchor((0.0, 0.0), transform=ax_g.transAxes)
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())  # [in]
    if tb.x0 < 0.0 or tb.x1 > W:
        print(f"WARNING: drawn extent {tb.x0:.3f}-{tb.x1:.3f} in leaves the {W:.1f}-in width")
    x0, x1 = 0.0, W
    for part, bb in (("maps", Bbox.from_extents(x0, y_split, x1, tb.y1 + 0.03)),
                     ("lines", Bbox.from_extents(x0, tb.y0 - 0.03, x1, y_split))):
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(OUT, f"vortex_rollup_diag_{part}.{ext}"), dpi=600, bbox_inches=bb,
                        metadata=C.PDF_INFO if ext == "pdf" else None)
        print(f"saved {os.path.join(OUT, f'vortex_rollup_diag_{part}')}.png/pdf ({bb.width:.2f} x {bb.height:.2f} in)")


if __name__ == "__main__":
    main()
