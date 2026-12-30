"""Measures of the missing vortex roll-up in the first window of the marching solver nl05_chain_w20 against the iLES.

    python scripts/vortex_rollup/diagnosis_measures.py [FOLDER]

FOLDER (default: results/figures/cache/vortex_rollup_diag/scratch) holds the files of diagnosis_eval.py,
diagnosis_colloc.py, diagnosis_fit_snapshot.py, and diagnosis_fit_history.py. The measures go to vortex_rollup_diag.json
and the data of diagnosis_figure.py to vortex_rollup_figdata.npz, both in results/figures/cache/vortex_rollup_diag.
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.stats import spearmanr

CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ROOT = os.environ.get("RTPINN_DATA") or CODE  # the folder that holds results/
CACHE = os.path.join(ROOT, "results", "figures", "cache", "vortex_rollup_diag")
sys.path.insert(0, CODE)
from rtpinn import mixing as MX  # noqa: E402
from rtpinn import rtdiag as R  # noqa: E402
from rtpinn.config import RunCfg  # noqa: E402

W00 = os.path.join(ROOT, "results", "growth", "nl05_chain_w20", "w00")
# RT_2D_cfl0.5_N1120 continues RT_2D_N1120 from t = 36 and holds copies of the earlier field dumps
ILES = {560: os.path.join(ROOT, "results", "pyranda", "RT_2D_N560"),
        1120: os.path.join(ROOT, "results", "pyranda", "RT_2D_cfl0.5_N1120")}
T_SPEC = (5.0, 10.0, 15.0, 20.0)  # spectra, circulation, and flank cuts
T_CUT_EXTRA = (2.5,)  # circulation and flank cuts only, from the iLES video
EQ_W = {"mass": 1.0, "species": 1.0, "mom_x": 1.0, "mom_y": 1.0, "energy": 5.0}  # equation weights of the PDE loss
SLAB, SLAB_D = 1.25, 0.5  # half widths in time of the points counted in the regions and in the distance profiles
FLANK_F = (0.4, 0.5, 0.6)  # heights of the flank cuts, from the spike tip (0) to the bubble tip (1)
BANDS = ((4, 8), (12, 24), (28, 48), (52, 96), (100, 140))  # bands of harmonics m
REGIONS = ["spike cap", "spike stem", "bubble flank", "bubble top", "halo", "interior", "far field"]

cfg = RunCfg.load(os.path.join(os.path.dirname(W00), "config.json"))
cfg.physics.t_max, cfg.train.epochs = 20.0, 1500  # the first window
PH = cfg.physics
DELTA = float(PH.delta)
LAM = float(PH.lambda0)
U0 = float(PH.U0)
TAU0 = 17.72  # (lambda_0 / (A_t g))^(1/2)
AXES = [np.pi / 8 + k * np.pi / 4 for k in range(9)]  # y of the bubble (even k) and spike axes (odd k), x is vertical


def iles(N, t):
    """iLES state at time t on grid N from the field dump, else Y_h and omega from the video frame, else None."""
    p = os.path.join(ILES[N], "fields_t%07.3f.npz" % t)
    if os.path.exists(p):
        with np.load(p) as z:
            assert abs(float(z["t"]) - t) < 1e-9
            d = {k: np.asarray(z[k], float) for k in ("x", "y", "u", "v", "Yh")}
        d["omega"] = MX.vorticity(d["x"], d["y"], d["u"], d["v"])
        d["Y"] = d.pop("Yh")
        d["src"] = os.path.basename(p)
        return d
    p = os.path.join(ILES[N], "video", "video_t%07.3f.npz" % t)
    if os.path.exists(p):
        with np.load(p) as z:
            assert abs(float(z["t"]) - t) < 1e-9
            return {"x": np.asarray(z["x"], float), "y": np.asarray(z["y"], float), "Y": z["Yh"].astype(float),
                    "omega": z["omega"].astype(float), "src": "video/" + os.path.basename(p)}
    return None


# ---- spectra ----
def layer_rows(x, Y):
    """Edges of the layer 0.01 < Ybar < 0.99 in x, or the wall on a side without a crossing."""
    Yb = Y.mean(1)
    lo = R._outer_cross(x, Yb, 0.01, from_top=False)
    hi = R._outer_cross(x, Yb, 0.99, from_top=True)
    return (x[0] if not np.isfinite(lo) else lo), (x[-1] if not np.isfinite(hi) else hi)


def lat_spectrum(x, F, xlo, xhi):
    """Lateral spectrum E(m) = int |c_m(x)|^2 dx from xlo to xhi. The one-sided Fourier coefficients c_m of F in y are
    scaled such that sum_m |c_m|^2 is the variance in y."""
    ny = F.shape[1]
    sel = (x >= xlo) & (x <= xhi)
    c = np.fft.rfft(F[sel] - F[sel].mean(1, keepdims=True), axis=1) / ny
    P = np.abs(c) ** 2
    P[:, 1:] *= 2.0
    if ny % 2 == 0:
        P[:, -1] *= 0.5
    return R.trapz(P, x[sel], axis=0)


def follow(Ep, Ei, mmax=140):
    """Ratio Ep / Ei at the harmonics m = 4, 8, ..., mmax and in BANDS. m_follow_2 is the last harmonic and
    m_follow_band the end of the last band up to which all ratios lie between 1/2 and 2, and m_below_tenth is the first
    harmonic with a ratio below 1/10."""
    ms = np.arange(4, mmax + 1, 4)
    r = Ep[ms] / np.maximum(Ei[ms], 1e-300)
    ok = (r > 0.5) & (r < 2.0)
    m2 = int(ms[np.argmin(ok)] - 4) if not ok.all() else int(ms[-1])
    bad = np.nonzero(r < 0.1)[0]
    m10 = int(ms[bad[0]]) if bad.size else None
    rb = []
    for a, b in BANDS:
        mm = np.arange(a, b + 1, 4)
        rb.append(float(Ep[mm].sum() / max(Ei[mm].sum(), 1e-300)))
    mb = 0
    for (a, b), v in zip(BANDS, rb):
        if 0.5 < v < 2.0:
            mb = b
        else:
            break
    return {"m_follow_2": m2, "m_below_tenth": m10, "harmonics": ms.tolist(), "ratio": r.tolist(),
            "bands": [list(b) for b in BANDS], "band_ratio": rb, "m_follow_band": mb}


# ---- vortex roll-up ----
def folds(x, y, Y):
    """Mean number of Y_h = 1/2 crossings per column, shares of the columns with at least 3 and 5 of them, and length of
    the Y_h = 1/2 line over L_y."""
    up = Y >= 0.5
    n = (up[:-1] != up[1:]).sum(0)
    return {"n_cross": float(n.mean()), "f_fold3": float(np.mean(n >= 3)), "f_fold5": float(np.mean(n >= 5)),
            "Lc_Y": float(MX.contour_length(x, y, Y, 0.5) / PH.Ly)}


# ---- vorticity ----
def band_distance(x, y, band):
    """Distance of every node from the nearest node of `band` (0 inside), periodic in y."""
    dx, dy = x[1] - x[0], y[1] - y[0]
    tiled = np.concatenate([~band, ~band, ~band], 1)
    return distance_transform_edt(tiled, sampling=(dx, dy))[:, y.size:2 * y.size]


def strips(x, y, om, Y=None):
    """Circulation int omega dA of the strips between neighboring bubble and spike axes (mean magnitude, and parts of
    the same and of the opposite sign), and peak vorticity. With Y, also |omega| tau_0 in the pure fluids and the shares
    of int |omega| dA in the layer, within 4 Delta of it, and beyond."""
    dy, ny = y[1] - y[0], y.size
    js = [int(round(a / dy)) for a in AXES]
    col = R.trapz(om, x, axis=0)
    colp = R.trapz(np.maximum(om, 0.0), x, axis=0)
    coln = R.trapz(np.minimum(om, 0.0), x, axis=0)

    def strip(c, a, b):
        idx = np.arange(a, b + 1) % ny
        w = np.ones(idx.size)
        w[0] = w[-1] = 0.5
        return float(np.sum(c[idx] * w) * dy)
    net = [strip(col, js[k], js[k + 1]) for k in range(8)]
    pos = [strip(colp, js[k], js[k + 1]) for k in range(8)]
    neg = [strip(coln, js[k], js[k + 1]) for k in range(8)]
    same = [pos[k] if net[k] > 0 else -neg[k] for k in range(8)]
    opp = [-neg[k] if net[k] > 0 else pos[k] for k in range(8)]
    alt = all(np.sign(net[k]) == -np.sign(net[k + 1]) for k in range(7))
    out = {"net_abs": float(np.mean(np.abs(net))), "net_spread": float(np.std(np.abs(net))),
           "same_sign": float(np.mean(same)), "opp_sign": float(np.mean(opp)),
           "omega_max": float(np.abs(om).max()), "omega_p999": float(np.percentile(np.abs(om), 99.9)),
           "signs_alternate": bool(alt)}
    if Y is not None:
        pure = (Y < 0.001) | (Y > 0.999)
        o = np.abs(om[pure]) * TAU0
        out["pure_fluid_omega_tau0"] = {"median": float(np.median(o)), "p90": float(np.percentile(o, 90)),
                                        "p99": float(np.percentile(o, 99)),
                                        "area_share_above_1": float(np.mean(o > 1.0)),
                                        "pure_area_share": float(pure.mean())}
        band = (Y > 0.01) & (Y < 0.99)
        dist = band_distance(x, y, band)
        a = np.abs(om)
        tot = a.sum()
        out["abs_omega_location"] = {"band": float(a[band].sum() / tot),
                                     "halo_4Delta": float(a[~band & (dist <= 4 * DELTA)].sum() / tot),
                                     "pure_beyond_4Delta": float(a[dist > 4 * DELTA].sum() / tot)}
    return out


def sample(F, x, y, X, Yp, order=3):
    """F at the points (X, Yp) from cubic splines."""
    ix = (np.asarray(X) - x[0]) / (x[1] - x[0])
    iy = (np.asarray(Yp) - y[0]) / (y[1] - y[0])
    return map_coordinates(F, [ix, iy], order=order, mode="grid-wrap")


def first_cross_up(x, col):
    """First x (from the bottom wall) where col reaches 1/2."""
    i = int(np.argmax(col >= 0.5))
    if i == 0:
        return np.nan
    return x[i - 1] + (0.5 - col[i - 1]) * (x[i] - x[i - 1]) / (col[i] - col[i - 1])


def tips(x, y, Y):
    """x of the four bubble tips and of the four spike tips, where Y_h = 1/2 on the axes."""
    dy = y[1] - y[0]
    js = [int(round(a / dy)) % y.size for a in AXES[:8]]
    xb = [first_cross_up(x, Y[:, js[k]]) for k in range(0, 8, 2)]
    xs = [first_cross_up(x, Y[:, js[k]]) for k in range(1, 8, 2)]
    return np.array(xb), np.array(xs)


def flank_cuts(d, gradY=None, s_max=0.6, ds=0.0015):
    """Cuts along the normal s of the Y_h = 1/2 line on the eight flanks of the spike stems, at the heights FLANK_F.
    Returns the measures of every cut (delta_Y is the 10-90 % thickness, gamma the circulation per length of the sheet,
    and delta_omega = gamma / omega_pk), the mean profile of omega (> 0 in the sheet) at f = 0.5, and the tips."""
    x, y, Y, om = d["x"], d["y"], d["Y"], d["omega"]
    if gradY is None:
        Yx = np.gradient(Y, x, axis=0, edge_order=2)
        Yy = (np.roll(Y, -1, 1) - np.roll(Y, 1, 1)) / (2.0 * (y[1] - y[0]))
    else:
        Yx, Yy = gradY
    xb, xs = tips(x, y, Y)
    s = np.arange(-s_max, s_max + 1e-12, ds)
    rows, prof = [], []
    for k in range(8):
        ya, yb_ = AXES[k], AXES[k + 1]
        spike_hi = k % 2 == 0  # spike axis at the larger y of strip k
        j_b = k // 2 if k % 2 == 0 else ((k + 1) // 2) % 4
        j_s = k // 2
        x_b, x_s = xb[j_b], xs[j_s]
        y_spike = yb_ if spike_hi else ya
        for f in FLANK_F:
            xf = x_s + f * (x_b - x_s)
            yy = np.linspace(ya, yb_, 801)
            Yl = sample(Y, x, y, np.full_like(yy, xf), yy)
            c = np.nonzero((Yl[:-1] - 0.5) * (Yl[1:] - 0.5) < 0)[0]
            if c.size == 0:
                continue
            yc_all = yy[c] + (0.5 - Yl[c]) * (yy[c + 1] - yy[c]) / (Yl[c + 1] - Yl[c])
            yc = yc_all[np.argmin(np.abs(yc_all - y_spike))]
            gx, gy = float(sample(Yx, x, y, [xf], [yc])[0]), float(sample(Yy, x, y, [xf], [yc])[0])
            g = np.hypot(gx, gy)
            nx_, ny_ = gx / g, gy / g
            Xs, Ys = xf + s * nx_, yc + s * ny_
            Yc = sample(Y, x, y, Xs, Ys)
            Oc = sample(om, x, y, Xs, Ys)
            i0 = int(np.argmin(np.abs(s)))

            def cross(level):
                a = np.nonzero((Yc[:-1] - level) * (Yc[1:] - level) <= 0)[0]
                if a.size == 0:
                    return np.nan
                a = a[np.argmin(np.abs(a - i0))]
                return s[a] + (level - Yc[a]) * (s[a + 1] - s[a]) / (Yc[a + 1] - Yc[a] + 1e-300)
            dY = cross(0.9) - cross(0.1)
            win = np.abs(s) < 0.25
            ipk = int(np.nonzero(win)[0][np.argmax(np.abs(Oc[win]))])
            sg = np.sign(Oc[ipk]) or 1.0
            a = ipk
            while a > 0 and sg * Oc[a - 1] > 0:
                a -= 1
            b = ipk
            while b < s.size - 1 and sg * Oc[b + 1] > 0:
                b += 1
            gam = float(R.trapz(sg * Oc[a:b + 1], s[a:b + 1]))
            pk = float(abs(Oc[ipk])) or float("nan")  # nan without vorticity
            half = sg * Oc >= 0.5 * pk
            a2, b2 = ipk, ipk
            while a2 > 0 and half[a2 - 1]:
                a2 -= 1
            while b2 < s.size - 1 and half[b2 + 1]:
                b2 += 1
            rows.append({"strip": k, "f": f, "x": float(xf), "y": float(yc), "n": [float(nx_), float(ny_)],
                         "delta_Y": float(dY), "gamma": gam, "omega_pk": pk, "delta_omega": gam / pk,
                         "fwhm": float(s[b2] - s[a2]) if np.isfinite(pk) else float("nan"), "s_pk": float(s[ipk]),
                         "sheet_extent": [float(s[a]), float(s[b])], "n_cross_row": int(c.size), "sign": int(sg)})
            if f == 0.5:
                prof.append(sg * Oc)
    return rows, {"s": s, "omega": np.array(prof).mean(0)}, {"x_b": xb.tolist(), "x_s": xs.tolist()}


def summarize_cuts(rows):
    """Median, mean, and range of each measure over the cuts, and the median thicknesses over Delta."""
    out = {}
    for k in ("delta_Y", "gamma", "omega_pk", "delta_omega", "fwhm", "s_pk"):
        v = np.array([r[k] for r in rows], float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            out[k] = {"median": None, "mean": None, "min": None, "max": None, "n": 0}
            continue
        out[k] = {"median": float(np.median(v)), "mean": float(np.mean(v)), "min": float(v.min()),
                  "max": float(v.max()), "n": int(v.size)}
    ratio = lambda k: out[k]["median"] / DELTA if out[k]["median"] is not None else None
    out["delta_Y_over_Delta"] = ratio("delta_Y")
    out["delta_omega_over_Delta"] = ratio("delta_omega")
    out["fwhm_over_Delta"] = ratio("fwhm")
    ext = np.array([r["sheet_extent"] for r in rows], float)
    out["sheet_extent_median"] = np.median(ext, 0).tolist() if ext.size else None
    return out


def exact_ic():
    """Initial interface on the N560 grid, without vorticity."""
    x, y = R.grid(PH, 560)
    X, Yg = np.meshgrid(x, y, indexing="ij")
    eta = 0.5 * PH.Lx + sum(a * np.cos(n * Yg + ph) for n, a, ph in PH.modes)
    Y = 0.5 * (1.0 + np.tanh((X - eta) / DELTA))
    return {"x": x, "y": y, "Y": Y, "omega": np.zeros_like(Y)}


# ---- residual by region ----
def regions(x, y, Y):
    """Region of every node (index into REGIONS), the geometry, and the distance from the layer 0.01 < Y_h < 0.99.
    The layer has a spike side and a bubble side. The outer quarters of the height H between the tips are the spike cap
    and the bubble top. The halo lies within 4 Delta of the layer, and the interior ends 4 Delta beyond the tips."""
    X, Yg = np.meshgrid(x, y, indexing="ij")
    band = (Y > 0.01) & (Y < 0.99)
    xb, xs = tips(x, y, Y)
    x_b, x_s = float(np.mean(xb)), float(np.mean(xs))
    H = x_b - x_s
    d_sp = np.abs(((Yg - 3 * np.pi / 8) + np.pi / 4) % (np.pi / 2) - np.pi / 4)  # distance to the nearest spike axis
    spike_side = d_sp < np.pi / 8
    reg = np.full(Y.shape, 6, dtype=np.int8)
    dist = band_distance(x, y, band)
    inner = (X > x_s - 4 * DELTA) & (X < x_b + 4 * DELTA)
    reg[inner] = 5
    reg[(dist <= 4 * DELTA) & ~band] = 4
    reg[band & spike_side & (X < x_s + 0.25 * H)] = 0
    reg[band & spike_side & (X >= x_s + 0.25 * H)] = 1
    reg[band & ~spike_side & (X <= x_b - 0.25 * H)] = 2
    reg[band & ~spike_side & (X > x_b - 0.25 * H)] = 3
    return reg, {"x_b": x_b, "x_s": x_s, "H": H}, dist


def point_regions(P, Yown, geo, x, y, dist):
    """Regions of the points P, as in regions, but with the layer from the network's Y_h at the points (Yown)."""
    xp, yp = P[:, 1], P[:, 2]
    band = (Yown > 0.01) & (Yown < 0.99)
    d_sp = np.abs(((yp - 3 * np.pi / 8) + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    spike_side = d_sp < np.pi / 8
    x_b, x_s, H = geo["x_b"], geo["x_s"], geo["H"]
    ix, iy = nearest(x, y, xp, yp)
    reg = np.full(P.shape[0], 6, dtype=np.int8)
    reg[(xp > x_s - 4 * DELTA) & (xp < x_b + 4 * DELTA)] = 5
    reg[(dist[ix, iy] <= 4 * DELTA) & ~band] = 4
    reg[band & spike_side & (xp < x_s + 0.25 * H)] = 0
    reg[band & spike_side & (xp >= x_s + 0.25 * H)] = 1
    reg[band & ~spike_side & (xp <= x_b - 0.25 * H)] = 2
    reg[band & ~spike_side & (xp > x_b - 0.25 * H)] = 3
    return reg


def nearest(x, y, xp, yp):
    """Indices of the grid nodes nearest to the points (xp, yp)."""
    ix = np.clip(np.rint((xp - x[0]) / (x[1] - x[0])).astype(int), 0, x.size - 1)
    iy = np.rint((yp - y[0]) / (y[1] - y[0])).astype(int) % y.size
    return ix, iy


def signed_distance(x, y, Y):
    """Distance of every node from the Y_h = 1/2 line, positive in the heavy fluid."""
    heavy = Y >= 0.5
    dx, dy = x[1] - x[0], y[1] - y[0]
    th = np.concatenate([heavy] * 3, 1)
    dh = distance_transform_edt(th, sampling=(dx, dy))[:, y.size:2 * y.size]
    dl = distance_transform_edt(~th, sampling=(dx, dy))[:, y.size:2 * y.size]
    return np.where(heavy, dh, -dl)


# ---- loss history ----
def loss_curve():
    """Loss history of the first window (log.csv), with the weighted parts of the PDE loss, the integral of the
    learning rate, and the loss on new points over the loss on fitted points."""
    with open(os.path.join(W00, "log.csv"), newline="") as fh:
        rows = list(csv.DictReader(fh))
    f = lambda k: np.array([float(r[k]) for r in rows])
    ep, L, lr = f("epoch"), f("pde"), f("lr")
    parts = {k: EQ_W[k] * f("pde_" + k) for k in EQ_W}
    t0parts = {k: EQ_W[k] * f("t0_" + k) for k in EQ_W}
    fresh = (ep % 40 == 0) & (ep > 0)  # logged on a new draw of the points, before any step on it
    ilr = np.concatenate([[0.0], np.cumsum(0.5 * (lr[1:] + lr[:-1]) * np.diff(ep))])
    fit_rows = ~fresh & (ep >= 300)
    sel = fit_rows & (ep <= 1300)
    sl = np.polyfit(ilr[sel], np.log(L[sel]), 1)[0]
    at = lambda e: float(L[ep == e][0])
    # loss on a new draw over the mean of the neighboring rows, which come 20 epochs into a draw
    gaps = {}
    for e in (400, 600, 800, 1000, 1200):
        gaps[str(e)] = at(e) / (0.5 * (at(e - 100) + at(e + 100)))
    t0sum = sum(t0parts.values())
    return {"epoch": ep.tolist(), "pde": L.tolist(), "lr": lr.tolist(), "ic": f("ic").tolist(), "bc": f("bc").tolist(),
            "parts": {k: v.tolist() for k, v in parts.items()}, "t0_total": t0sum.tolist(),
            "fresh_rows": fresh.tolist(), "integrated_lr": ilr.tolist(),
            "dlnL_dintlr_300_1300": float(sl),
            "late": {"L_900": at(900), "L_1100": at(1100), "L_1300": at(1300), "L_1499": at(1499),
                     "lr_900": float(lr[ep == 900][0]), "lr_1100": float(lr[ep == 1100][0]),
                     "lr_1300": float(lr[ep == 1300][0]), "lr_1499": float(lr[ep == 1499][0])},
            "drop_900_1100_pct": float(100 * (1 - at(1100) / at(900))),
            "drop_1100_1300_pct": float(100 * (1 - at(1300) / at(1100))),
            "drop_1300_1499_pct": float(100 * (1 - at(1499) / at(1300))),
            "fresh_over_fitted": gaps,
            "share_final": {k: float(v[-1] / L[-1]) for k, v in parts.items()},
            "share_t0_final": float(t0sum[-1] / L[-1]), "ic_final": float(f("ic")[-1]), "bc_final": float(f("bc")[-1])}


def fit_block(F, T, pinnT, iles5, x, y, what):
    """Measures of a network fitted to the iLES at time T, with the errors of the PDE-trained network for comparison.
    Returns (measures, spectrum of Y_h, spectrum of omega, mean cut profile of omega)."""
    lo = min(layer_rows(x, pinnT["Y"])[0], layer_rows(x, iles5["Y"])[0]) - 2 * DELTA
    hi = max(layer_rows(x, pinnT["Y"])[1], layer_rows(x, iles5["Y"])[1]) + 2 * DELTA
    Ef = lat_spectrum(x, F["Y"], lo, hi)
    Ei = lat_spectrum(x, iles5["Y"], lo, hi)
    Eof = lat_spectrum(x, MX.vorticity(x, y, F["u"], F["v"]), lo, hi)
    Eoi = lat_spectrum(x, iles5["omega"], lo, hi)
    rel = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2) / np.mean(b ** 2)))
    rows, prof, _ = flank_cuts(F, None)
    return {"what": what, "t": T,
            "rel_L2": {"Y": rel(F["Y"], iles5["Y"]), "u": rel(F["u"], iles5["u"]), "v": rel(F["v"], iles5["v"])},
            "rel_L2_pinn": {"Y": rel(pinnT["Y"], iles5["Y"]), "u": rel(pinnT["u"], iles5["u"]),
                            "v": rel(pinnT["v"], iles5["v"])},
            "vortex_rollup": folds(x, y, F["Y"]), "spectrum_Y": follow(Ef, Ei), "spectrum_omega": follow(Eof, Eoi),
            "circulation": strips(x, y, F["omega"], F["Y"]), "flank": summarize_cuts(rows)}, Ef, Eof, prof


def main(scr):
    out, fig = {}, {}
    pf = np.load(os.path.join(scr, "pinn_w00_fields_n560.npz"))
    pe = np.load(os.path.join(scr, "pinn_w00_fields_early_n560.npz"))
    pr = np.load(os.path.join(scr, "pinn_w00_resid_n560.npz"))
    pc = np.load(os.path.join(scr, "colloc_w00.npz"))
    x, y = pf["x"], pf["y"]
    keys = ("u", "v", "Y", "omega", "Y_x", "Y_y")
    pinn = {}
    for z in (pe, pf):
        for i, t in enumerate(z["t"]):
            pinn[float(t)] = {"x": x, "y": y, **{k: z[k][i].astype(float) for k in keys}}
    for t in pinn:
        pinn[t]["omega_fd"] = MX.vorticity(x, y, pinn[t]["u"], pinn[t]["v"])  # finite differences, as for the iLES
    out["setup"] = {"run": "results/growth/nl05_chain_w20/w00 (model_final.pt), window 0 on [0, 20]",
                    "grid": "N560 (784 x 560), the pyranda grid of rtdiag.grid", "Delta": DELTA, "lambda0": LAM,
                    "U0": U0, "tau0": TAU0, "dx_N560": float(x[1] - x[0]),
                    "Delta_over_dx_N560": DELTA / float(x[1] - x[0]),
                    "iles": {"N560": "results/pyranda/RT_2D_N560",
                             "N1120": "results/pyranda/RT_2D_cfl0.5_N1120 (t <= 36: copies of the RT_2D_N1120 dumps)"},
                    "architecture": {k: getattr(cfg.model, k) for k in (
                        "width", "depth", "activation", "fourier_features", "fourier_scales", "periodic_modes",
                        "iface_features", "ansatz")},
                    "sampling": {k: getattr(cfg.train, k) for k in ("n_pde", "sampler", "rad_k", "rad_c", "rad_pool",
                                                                    "pde_band_frac", "pde_band", "pde_t_power",
                                                                    "resample_every", "epochs", "eq_weights")},
                    "physics_viscous": bool(PH.viscous)}
    # ---- spectra, folds, vorticity, and flank cuts ----
    spec, vort, thick, roll = {}, {}, {}, {}
    fig["spec_m"] = np.arange(0, 281)
    for t in sorted(T_SPEC + T_CUT_EXTRA):
        P5, I5, I11 = pinn[t], iles(560, t), iles(1120, t)
        key = f"{t:g}"
        vort[key], thick[key] = {}, {}
        sets = [("pinn", P5, P5["omega"], (P5["Y_x"], P5["Y_y"])), ("pinn_fd", P5, P5["omega_fd"], None),
                ("iles560", I5, I5["omega"], None)]
        if I11 is not None:
            sets.append(("iles1120", I11, I11["omega"], None))
        for nm, d, om, g in sets:
            vort[key][nm] = strips(d["x"], d["y"], om, d["Y"])
            if nm == "pinn_fd":
                continue
            rows, prof, tp = flank_cuts({**d, "omega": om}, g)
            thick[key][nm] = {**summarize_cuts(rows), "tips": tp, "cuts": rows}
            fig[f"cut_s_{nm}_{key}"] = prof["s"]
            fig[f"cut_O_{nm}_{key}"] = prof["omega"]
        vort[key]["iles_source"] = {"N560": I5["src"], "N1120": None if I11 is None else I11["src"]}
        if t not in T_SPEC:
            continue
        lo = min(layer_rows(x, P5["Y"])[0], layer_rows(x, I5["Y"])[0]) - 2 * DELTA
        hi = max(layer_rows(x, P5["Y"])[1], layer_rows(x, I5["Y"])[1]) + 2 * DELTA
        E = {"pinn": lat_spectrum(x, P5["Y"], lo, hi), "iles560": lat_spectrum(x, I5["Y"], lo, hi),
             "iles1120": lat_spectrum(I11["x"], I11["Y"], lo, hi)}
        Eb = {k: lat_spectrum(d["x"], (d["Y"] > 0.5).astype(float), lo, hi)
              for k, d in (("pinn", P5), ("iles560", I5), ("iles1120", I11))}
        Eo = {"pinn": lat_spectrum(x, P5["omega_fd"], lo, hi), "pinn_autograd": lat_spectrum(x, P5["omega"], lo, hi),
              "iles560": lat_spectrum(x, I5["omega"], lo, hi), "iles1120": lat_spectrum(I11["x"], I11["omega"], lo, hi)}
        harm = lambda Ed: float(Ed[4::4][:70].sum() / Ed[1:281].sum())
        spec[key] = {"layer_x": [float(lo), float(hi)],
                     "Y": {**follow(E["pinn"], E["iles560"]),
                           "vs_iles1120": follow(E["pinn"], E["iles1120"]),
                           "iles560_vs_1120": follow(E["iles560"], E["iles1120"]),
                           "E_m4": {k: float(v[4]) for k, v in E.items()},
                           "share_in_m_ge_16": {k: float(v[16:281].sum() / v[1:281].sum()) for k, v in E.items()},
                           "share_non_harmonic": {k: 1.0 - harm(v) for k, v in E.items()}},
                     "Y_binary": follow(Eb["pinn"], Eb["iles560"]),
                     "omega": {**follow(Eo["pinn"], Eo["iles560"]),
                               "vs_iles1120": follow(Eo["pinn"], Eo["iles1120"]),
                               "iles560_vs_1120": follow(Eo["iles560"], Eo["iles1120"]),
                               "pinn_fd_over_autograd_m4_8_16": [float(Eo["pinn"][m] / Eo["pinn_autograd"][m])
                                                                 for m in (4, 8, 16)]}}
        for k, v in E.items():
            fig[f"specY_{k}_{key}"] = v[:281]
        for k, v in Eo.items():
            fig[f"specO_{k}_{key}"] = v[:281]
        roll[key] = {"pinn": folds(x, y, P5["Y"]), "iles560": folds(x, y, I5["Y"]),
                     "iles1120": folds(I11["x"], I11["y"], I11["Y"])}
        print(f"t = {t:g}: Y band follow {spec[key]['Y']['m_follow_band']} "
              f"({np.round(spec[key]['Y']['band_ratio'], 2)}), "
              f"omega band {np.round(spec[key]['omega']['band_ratio'], 3)}; "
              f"f_fold5 pinn {roll[key]['pinn']['f_fold5']:.3f} iles {roll[key]['iles560']['f_fold5']:.3f}", flush=True)
    rows0, _, _ = flank_cuts(exact_ic(), None)
    thick["0"] = {"exact_ic": summarize_cuts(rows0)}
    out["spectra"], out["vortex_rollup_measures"], out["vorticity"], out["flank_cuts"] = spec, roll, vort, thick
    # ---- residual regions, distance profiles, and collocation density ----
    tr = [float(v) for v in pr["t"]]
    # L_f, the PDE loss of the initial state held fixed in time, with and without the equation weights
    Lf_w = float(sum(EQ_W[k] * np.mean(pr["frozen_" + k].astype(float) ** 2) for k in EQ_W))
    Lf_u = float(sum(np.mean(pr["frozen_" + k].astype(float) ** 2) for k in EQ_W))
    allP = np.concatenate([pc["X_ckpt"]] + list(pc["X_redraw"]), 0)
    allY = np.concatenate([pc["Y_ckpt"]] + list(pc["Y_redraw"]), 0)
    ndraw = 1 + pc["X_redraw"].shape[0]
    dA = (x[1] - x[0]) * (y[1] - y[0])
    area_dom = PH.Lx * PH.Ly
    res = {"L_f_weighted": Lf_w, "L_f_unweighted": Lf_u, "n_draws": int(ndraw), "slab_half_width": SLAB,
           "ckpt_draw_epoch": 1480, "redraw_epochs": [int(e) for e in pc["epochs"]],
           "ckpt_vs_redraw_1480_common_rows": None, "times": {}}
    a_ck = set(map(tuple, np.round(pc["X_ckpt"], 10)))
    res["ckpt_vs_redraw_1480_common_rows"] = len(a_ck & set(map(tuple, np.round(pc["X_redraw"][-1], 10))))
    dbins = np.arange(-20.0, 20.0 + 1e-9, 1.0)
    fig["dist_bins"] = dbins
    for i, t in enumerate(tr):
        key = f"{t:g}"
        r = {k: pr[k][i].astype(float) for k in EQ_W}
        r2 = sum(EQ_W[k] * r[k] ** 2 for k in EQ_W)
        r2u = sum(r[k] ** 2 for k in EQ_W)
        reg, geo, dist = regions(x, y, pinn[t]["Y"])
        sel = np.abs(allP[:, 0] - t) < SLAB
        preg = point_regions(allP[sel], allY[sel], geo, x, y, dist)
        tot, totu = r2.sum(), r2u.sum()
        rows = {}
        for q, nm in enumerate(REGIONS):
            msk = reg == q
            n_pts = int(np.sum(preg == q))
            rows[nm] = {"area_share": float(msk.sum() / reg.size), "resid_share": float(r2[msk].sum() / tot),
                        "resid_share_unweighted": float(r2u[msk].sum() / totu),
                        "mean_r2_over_Lf": float(r2[msk].mean() / Lf_w) if msk.any() else None,
                        "point_share": float(n_pts / max(sel.sum(), 1)),
                        "points_per_area_per_time_per_draw": float(n_pts / ndraw / max(msk.sum() * dA, 1e-300)
                                                                    / (2 * SLAB)),
                        "eq_share": {k: float((EQ_W[k] * r[k][msk] ** 2).sum() / max(r2[msk].sum(), 1e-300))
                                     for k in EQ_W}}
            rows[nm]["points_per_resid"] = (rows[nm]["point_share"] / rows[nm]["resid_share"]
                                            if rows[nm]["resid_share"] > 0 else None)
        # residual and point density in the mixing zone, in bins of 0.1 x 0.1
        bx = np.arange(0.0, PH.Lx + 0.1, 0.1)
        byy = np.arange(0.0, PH.Ly + 0.1, 0.1)
        X, Yg = np.meshgrid(x, y, indexing="ij")
        Hr, _, _ = np.histogram2d(X.ravel(), Yg.ravel(), bins=[bx, byy], weights=r2.ravel() * dA)
        Ha, _, _ = np.histogram2d(X.ravel(), Yg.ravel(), bins=[bx, byy], weights=np.full(X.size, dA))
        Hp, _, _ = np.histogram2d(allP[sel, 1], allP[sel, 2], bins=[bx, byy])
        zone = np.outer((bx[:-1] > geo["x_s"] - 0.3) & (bx[1:] < geo["x_b"] + 0.3), np.ones(byy.size - 1, bool))
        rd = (Hr / np.maximum(Ha, 1e-300))[zone]
        pdn = (Hp / np.maximum(Ha, 1e-300))[zone]
        lowp = pdn <= np.median(pdn)
        top = rd >= np.quantile(rd, 0.9)
        # profiles against the distance from the interface, with the points at |t - t_i| < SLAB_D
        sd = signed_distance(x, y, pinn[t]["Y"]) / DELTA
        selD = np.abs(allP[:, 0] - t) < SLAB_D
        ixp, iyp = nearest(x, y, allP[selD, 1], allP[selD, 2])
        sdp = sd[ixp, iyp]
        nb, _ = np.histogram(sd.ravel(), bins=dbins)
        rb, _ = np.histogram(sd.ravel(), bins=dbins, weights=r2.ravel())
        ob, _ = np.histogram(sd.ravel(), bins=dbins, weights=np.abs(pinn[t]["omega"]).ravel())
        pb, _ = np.histogram(sdp, bins=dbins)
        mean_r2, mean_om = r2.mean(), np.abs(pinn[t]["omega"]).mean()
        pdens_dom = selD.sum() / (ndraw * area_dom * 2 * SLAB_D)
        with np.errstate(invalid="ignore", divide="ignore"):
            prof_r = rb / nb / mean_r2
            prof_o = ob / nb / mean_om
            prof_p = pb / (ndraw * nb * dA * 2 * SLAB_D) / pdens_dom
        cum = lambda w, lo_, hi_: float(w[(np.abs(sd) >= lo_) & (np.abs(sd) < hi_)].sum() / w.sum())
        cump = lambda lo_, hi_: float(np.mean((np.abs(sdp) >= lo_) & (np.abs(sdp) < hi_)))
        shells = {f"{a:g}-{b:g}": {"resid": cum(r2, a, b), "abs_omega_pinn": cum(np.abs(pinn[t]["omega"]), a, b),
                                   "points": cump(a, b), "area": cum(np.ones_like(r2), a, b)}
                  for a, b in ((0, 2), (2, 4), (4, 8), (8, 16), (16, 1e9))}
        res["times"][key] = {
            "L_over_Lf_weighted": float(r2.mean() / Lf_w), "L_over_Lf_unweighted": float(r2u.mean() / Lf_u),
            "eq_share": {k: float((EQ_W[k] * r[k] ** 2).sum() / tot) for k in EQ_W}, "geometry": geo,
            "regions": rows, "n_points_slab_all_draws": int(sel.sum()),
            "points_in_band_share": float(np.mean((allY[sel] > 0.01) & (allY[sel] < 0.99))),
            "binned_0p1": {"spearman_resid_density_vs_point_density": float(spearmanr(rd, pdn).correlation),
                           "resid_share_in_low_point_bins": float(Hr[zone][lowp].sum() / Hr[zone].sum()),
                           "zone_resid_share_of_domain": float(Hr[zone].sum() / Hr.sum()),
                           "top10pct_bins_resid_share": float(Hr[zone][top].sum() / Hr[zone].sum()),
                           "top10pct_bins_point_share": float(Hp[zone][top].sum() / max(Hp[zone].sum(), 1)),
                           "top10pct_bins_area_share": float(Ha[zone][top].sum() / Ha[zone].sum())},
            "distance_shells_Delta": shells, "n_points_distance_slab": int(selD.sum())}
        fig[f"dprof_r_{key}"] = prof_r
        fig[f"dprof_o_{key}"] = prof_o
        fig[f"dprof_p_{key}"] = prof_p
        fig[f"r2_{key}"] = (r2 / Lf_w).astype(np.float32)
        fig[f"band_{key}"] = ((pinn[t]["Y"] > 0.01) & (pinn[t]["Y"] < 0.99))
        fig[f"halo_{key}"] = (dist <= 4 * DELTA)
        fig[f"Ypinn_{key}"] = pinn[t]["Y"].astype(np.float32)
        fig[f"pts_ckpt_{key}"] = pc["X_ckpt"][np.abs(pc["X_ckpt"][:, 0] - t) < SLAB].astype(np.float32)
        print(f"residual t = {t:g}: L/L_f {r2.mean() / Lf_w:.3f}; " + ", ".join(
            f"{nm} {rows[nm]['resid_share']:.2f}/{rows[nm]['point_share']:.2f}/{rows[nm]['area_share']:.3f}"
            for nm in REGIONS) + "; shells " + ", ".join(f"{k}: r {v['resid']:.2f} p {v['points']:.2f} "
                                                        f"w {v['abs_omega_pinn']:.2f}" for k, v in shells.items()),
              flush=True)
    # the iLES |omega| at t = 15 against the distance from the iLES interface
    I15 = iles(560, 15.0)
    sdi = signed_distance(x, y, I15["Y"]) / DELTA
    nbi, _ = np.histogram(sdi.ravel(), bins=dbins)
    obi, _ = np.histogram(sdi.ravel(), bins=dbins, weights=np.abs(I15["omega"]).ravel())
    with np.errstate(invalid="ignore", divide="ignore"):
        fig["dprof_o_iles_15"] = obi / nbi / np.abs(I15["omega"]).mean()
    res["iles_abs_omega_shells_15"] = {
        f"{a:g}-{b:g}": float(np.abs(I15["omega"])[(np.abs(sdi) >= a) & (np.abs(sdi) < b)].sum() /
                              np.abs(I15["omega"]).sum())
        for a, b in ((0, 2), (2, 4), (4, 8), (8, 16), (16, 1e9))}
    out["residual"] = res
    # ---- loss history ----
    out["loss_curve"] = loss_curve()
    # ---- networks fitted to the iLES ----
    fp = os.path.join(scr, "fitcap_t20.npz")
    if os.path.exists(fp):
        z = np.load(fp)
        T = float(z["t"])
        F = {"x": z["x"], "y": z["y"], **{k: z[k].astype(float) for k in ("Y", "u", "v", "omega")}}
        blk, Ef, Eof, prof = fit_block(F, T, pinn[T], iles(560, T), x, y,
                                       "w00's network, embedding, and hard map, from w00's initial draw, trained by "
                                       f"regression on the iLES N560 snapshot (Y_h, u/U0, v/U0) at t = {T:g} with "
                                       f"w00's optimizer and budget ({int(z['epochs'])} SOAP steps, "
                                       "8192 nodes per step)")
        log = z["log"]
        blk.update(final_loss=float(log[-1, 1]), final_parts={"Y": float(log[-1, 2]), "u": float(log[-1, 3]),
                                                              "v": float(log[-1, 4])}, wall_s=float(log[-1, 6]))
        out["representation_fit_snapshot"] = blk
        fig["specY_fit_20"], fig["specO_fit_20"] = Ef[:281], Eof[:281]
        fig["cut_s_fit_20"], fig["cut_O_fit_20"] = prof["s"], prof["omega"]
        fig["fit_Y"], fig["fit_omega"] = F["Y"].astype(np.float32), F["omega"].astype(np.float32)
        print(f"snapshot fit: f_fold5 {blk['vortex_rollup']['f_fold5']:.3f}, rel L2 Y {blk['rel_L2']['Y']:.3f} u "
              f"{blk['rel_L2']['u']:.3f}; delta_omega/Delta {blk['flank']['delta_omega_over_Delta']:.2f}", flush=True)
    fp = os.path.join(scr, "fitcap_st.npz")
    if os.path.exists(fp):
        z = np.load(fp)
        st = {"what": "w00's network, embedding, and hard map, from w00's initial draw, trained by regression on the "
                      "iLES N560 history, Y_h of the video frames every 0.5 on (0, 20], and Y_h, u/U0, and v/U0 of the "
                      "field dumps at t = 5, 10, 15, and 20, with w00's optimizer and budget "
                      f"({int(z['epochs'])} SOAP steps)",
              "final_loss": float(z["log"][-1, 1]), "wall_s": float(z["log"][-1, 5]), "times": {}}
        for i, T in enumerate(z["t"]):
            T = float(T)
            F = {"x": z["x"], "y": z["y"], **{k: z[k][i].astype(float) for k in ("Y", "u", "v", "omega")}}
            blk, Ef, Eof, prof = fit_block(F, T, pinn[T], iles(560, T), x, y, "")
            blk.pop("what")
            st["times"][f"{T:g}"] = blk
            if T == 20.0:
                fig["specY_fitst_20"], fig["specO_fitst_20"] = Ef[:281], Eof[:281]
                fig["cut_s_fitst_20"], fig["cut_O_fitst_20"] = prof["s"], prof["omega"]
                fig["fitst_Y"] = F["Y"].astype(np.float32)
            print(f"space-time fit t = {T:g}: f_fold5 {blk['vortex_rollup']['f_fold5']:.3f}, rel L2 Y "
                  f"{blk['rel_L2']['Y']:.3f}, "
                  f"delta_omega/Delta {blk['flank']['delta_omega_over_Delta']:.2f}", flush=True)
        out["representation_fit_spacetime"] = st
    # ---- maps ----
    for t in (15.0, 20.0):
        I5 = iles(560, t)
        fig[f"map_Y_iles_{t:g}"] = I5["Y"].astype(np.float32)
        fig[f"map_O_iles_{t:g}"] = I5["omega"].astype(np.float32)
        fig[f"map_Y_pinn_{t:g}"] = pinn[t]["Y"].astype(np.float32)
        fig[f"map_O_pinn_{t:g}"] = pinn[t]["omega"].astype(np.float32)
    fig["x"], fig["y"] = x, y
    out["notes"] = {"omega": "omega_z = v_x - u_y [1/time]; PINN by autograd ('pinn') and by the iLES' second-order "
                             "differences on the same grid ('pinn_fd'); iLES by rtpinn.mixing.vorticity (fields) or "
                             "the video's omega (t = 2.5, N560 only)",
                    "units": "solver units (tau0 = 17.72, lambda0 = pi/2, U0 = 0.0886, Delta = 0.0687)"}
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "vortex_rollup_diag.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    np.savez_compressed(os.path.join(CACHE, "vortex_rollup_figdata.npz"), **fig)
    print("written vortex_rollup_diag.json, vortex_rollup_figdata.npz", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(CACHE, "scratch"))
