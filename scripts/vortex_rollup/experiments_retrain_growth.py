"""Growth and vortex roll-up to t = 40 of nl05_chain_w20 and four retrainings of its window [20, 40], against the iLES.

    python scripts/vortex_rollup/experiments_retrain_growth.py

Writes retrain_growth.json to results/figures/cache/vortex_rollup_experiments. The Y_h fields of the networks on the
iLES grids are kept in the subfolder retrain_fields and evaluated only if they are missing there.
"""
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("RTPINN_DATA") or CODE).resolve()  # the folder that holds results/
sys.path.insert(0, str(CODE))
OUT = ROOT / "results" / "figures" / "cache" / "vortex_rollup_experiments"
TMP = OUT / "retrain_fields"

import numpy as np  # noqa: E402

import experiments_measures as M  # noqa: E402
from rtpinn import rtdiag as R  # noqa: E402
from rtpinn.figs import common as C  # noqa: E402

RUNS = {"nl05_chain_w20": "results/growth/nl05_chain_w20",
        "nl05_chain_w20_retrain_epochs4x": "results/growth/nl05_chain_w20_retrain_epochs4x",
        "nl05_chain_w20_retrain_w10": "results/growth/nl05_chain_w20_retrain_w10",
        "nl05_chain_w20_retrain_width256": "results/growth/nl05_chain_w20_retrain_width256",
        "nl05_chain_w20_retrain_points2x": "results/growth/nl05_chain_w20_retrain_points2x"}
W20 = "nl05_chain_w20"  # windows of 20 time units, of which the other four train [20, 40] again
CHANGE = {W20: "window [20, 40] with 1500 epochs, width 128 (135 301 parameters), and 6144 PDE points",
          "nl05_chain_w20_retrain_epochs4x": "6000 epochs, with the schedule stretched by a factor of 4",
          "nl05_chain_w20_retrain_w10": "two windows, [20, 30] and [30, 40], of 1500 epochs each",
          "nl05_chain_w20_retrain_width256": "width 256 (499 973 parameters), started from the widened network",
          "nl05_chain_w20_retrain_points2x": "12288 PDE points"}
PINN = tuple(RUNS)
ILES = M.ILES
SOLVERS = PINN + ILES
QUANT = M.QUANT
T_END = 40.0
TGRID = np.round(np.arange(0.0, T_END + 1e-9, 0.5), 10)
N1120_VALID = 36.5  # last sample of the N1120 iLES, which failed at t = 36.64
WIN = (TGRID >= 20.0 - 1e-9) & (TGRID <= 40.0 + 1e-9)  # span of the errors
HDOT_ALT_SWITCH = 34.0  # last N1120 time with a centered window of the derivative
HDOT_LOW = 0.01  # |hdot| of the reference below which the growth stalls
TABLE_T = (15.0, 20.0, 25.0, 30.0, 35.0, 40.0)
TABLE_Q = ("h", "hdot", "a_b", "a_s", "Theta", "theta_Y", "a4", "f_fold5")
ROLL_T = (10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0)
VERDICT_T = (20.0, 25.0, 30.0, 35.0, 40.0)
CHECK560_T = (30.0, 40.0)
CURL_MIN = 0.05  # smallest f_fold5 of a vortex roll-up
OVERHANG_MIN = 0.05  # smallest f_fold3 of an overhang
# N1120: the simulation that continues RT_2D_N1120 from t = 36, whose folder also holds the dumps before that time
DUMP_DIR = {"N280": "RT_2D_N280", "N560": "RT_2D_N560", "N1120": "RT_2D_cfl0.5_N1120"}


def index(t):
    """Index of time t in TGRID."""
    return int(np.flatnonzero(np.isclose(TGRID, t))[0])


# ---- fields ----
def iles_dump(k, t):
    """Field dump {x, y, rho, u, v, p, Yh} of the iLES k at time t, or None."""
    p = C.PYRANDA_ROOT / DUMP_DIR[k] / ("fields_t%07.3f.npz" % t)
    if not p.exists() or (k == "N1120" and t > N1120_VALID):
        return None
    with np.load(p) as z:
        assert abs(float(z["t"]) - t) < 1e-9
        return {q: np.asarray(z[q], float) for q in ("x", "y", "rho", "u", "v", "p", "Yh")}


def evaluate_Y(run, n_pts, times):
    """(x, y, Y_h [nt, nx, ny], source) of a training on the iLES grid of n_pts."""
    import torch
    torch.set_num_threads(1)
    from rtpinn import diagnostics as D
    from rtpinn.chain import load_chain
    model = load_chain(ROOT / run)
    x, y = R.grid(model.cfg.physics, n_pts)
    print(f"[fields] {Path(run).name}, n = {n_pts}, t = {list(times)}", flush=True)
    return x, y, D.evaluate_fields(model, times, x, y)["Y"].astype(np.float32), model.src


def pinn_Y(n_pts, times, names):
    """{training: (x, y, {t: Y_h [nx, ny]}, source)} on the iLES grid of n_pts, from the files names in TMP. Missing
    fields are evaluated and stored in the first file."""
    stores = []
    for name in names:
        stores.append({})
        if (TMP / name).exists():
            with np.load(TMP / name) as z:
                stores[-1].update({k: z[k] for k in z.files})
    out, new = {}, False
    for k, run in RUNS.items():
        d = next((s for s in stores if np.isin(times, s.get(f"{k}_t_s", [])).all()), None)
        if d is None:
            d, new = stores[0], True
            d[f"{k}_t_s"] = np.asarray(times, float)
            d[f"{k}_x"], d[f"{k}_y"], d[f"{k}_Y_s"], src = evaluate_Y(run, n_pts, times)
            d[f"{k}_src"] = np.array(src)
        ts = list(d[f"{k}_t_s"])
        out[k] = (d[f"{k}_x"], d[f"{k}_y"], {t: np.asarray(d[f"{k}_Y_s"][ts.index(t)], float) for t in times},
                  str(d[f"{k}_src"]))
    if new:
        TMP.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(TMP / names[0], **stores[0])
    return out


# ---- series ----
def cut_case(c, t_end=np.inf):
    """Copy of a Case with the record cut at t_end."""
    nt, sel = len(c.d["t"]), np.asarray(c.d["t"], float) <= t_end + 1e-9
    d = {k: (v[sel] if isinstance(v, np.ndarray) and v.ndim and len(v) == nt else v) for k, v in c.d.items()}
    return C.Case(c.label, d, c.color, c.kind, phys=c.phys)


def stats(rel, m):
    """Mean, largest, and signed mean relative error at the times m, and the time of the largest one."""
    m = m & np.isfinite(rel)
    a = np.abs(rel[m])
    return {"mean_abs": float(a.mean()), "max_abs": float(a.max()), "mean_signed": float(rel[m].mean()),
            "n": int(m.sum()), "t_of_max": float(TGRID[m][a.argmax()])}


def error_block(G, ref, q, keys, masks=None):
    """Relative error of series q against ref for each solver of keys, on [20, 40] and on the two halves."""
    out = {}
    for k in keys:
        rel = (G[k][q] - ref) / ref
        win = WIN & (masks or {}).get(k, True)
        e = {}
        for name, m in (("20-40", win), ("20-30", win & (TGRID <= 30.0)), ("30-40", win & (TGRID >= 30.0))):
            e[name] = {**stats(rel, m), "window": [float(TGRID[m][0]), float(TGRID[m][-1])]}
        e["mean_abs_err_over_mean_abs_ref"] = float(np.mean(np.abs(G[k][q] - ref)[win]) / np.mean(np.abs(ref[win])))
        out[k] = e
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pinn = M.pinn_cases(RUNS)
    phys = pinn[W20].phys
    tau0, lam0, U0 = C.scales(phys)
    iles = M.iles_cases_std(phys)
    cases = {**pinn, **iles}

    # ---- series on [0, 40] ----
    G = {k: M.on_grid(M.series_of(c, T_END), TGRID) for k, c in cases.items()}
    uncut = {k: M.on_grid(M.series_of(cases[k], np.inf), TGRID) for k in ("N280", "N560")}
    i20, i25, i40 = index(20.0), index(25.0), index(40.0)

    # differences on t < 20, where the network is the same in all trainings
    ident = {}
    before = TGRID < 20.0 - 1e-9
    for k in PINN[1:]:
        ident[k] = {q: float(np.nanmax(np.abs(G[k][q][before] - G[W20][q][before]))) for q in
                    ("h", "h_V", "a_b", "a_s", "Theta", "theta_Y", "a4")}
        ident[k]["h_at_t20"] = float(G[k]["h"][i20] - G[W20]["h"][i20])
        ident[k]["Y_s_max_abs_diff_t_le_20"] = float(max(
            np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)))
            for t, a, b in zip(cases[k].d["t_s"], cases[k].d["Y_s"], cases[W20].d["Y_s"]) if t <= 20.0 + 1e-9))
        # the derivative reaches 2.5 time units ahead, so hdot differs already before t = 20
        dhd = np.abs(G[k]["hdot"] - G[W20]["hdot"])
        ident[k]["hdot_max_abs_diff_t_lt_20"] = float(np.nanmax(dhd[before]))
        ident[k]["hdot_identical_t_le"] = float(TGRID[np.flatnonzero(dhd > 0)[0] - 1]) if (dhd > 0).any() else None

    # ---- reference and spread over the iLES grids ----
    use1120 = TGRID <= N1120_VALID + 1e-9
    ref = {q: np.where(use1120, G["N1120"][q], G["N560"][q]) for q in QUANT}
    ref_grid = np.where(use1120, 1120, 560)
    spread = {}
    for q in QUANT:
        stack = np.vstack([G[k][q] for k in ILES])
        spread[q] = (np.fmin.reduce(stack), np.fmax.reduce(stack))  # NaN only where every grid has NaN

    # ---- errors on [20, 40] ----
    keys = PINN + ("N280", "N560")
    n560_mask = {"N560": use1120}  # after t = 36.5, N560 is the reference itself
    errors = {q: error_block(G, ref[q], q, keys, n560_mask) for q in ("h", "hdot", "h_V", "hdot_V")}
    alt_ref = np.where(TGRID <= HDOT_ALT_SWITCH + 1e-9, G["N1120"]["hdot"], G["N560"]["hdot"])
    errors_alt = error_block(G, alt_ref, "hdot", PINN)
    spread_rel = {}
    for q in ("h", "hdot", "h_V", "hdot_V"):
        width = (spread[q][1] - spread[q][0])[WIN]
        r = width / np.abs(ref[q][WIN])
        spread_rel[q] = {"mean": float(r.mean()), "max": float(r.max()), "t_of_max": float(TGRID[WIN][r.argmax()]),
                         "abs_range_mean": float(width.mean()), "abs_range_max": float(width.max())}
    gv = {k: float((G[k]["h"][i40] - G[k]["h"][i20]) / 20.0) for k in keys}
    gv["reference"] = float((ref["h"][i40] - ref["h"][i20]) / 20.0)
    growth_velocity = {"definition": "(h(40) - h(20)) / 20, reference with h(20) of N1120 and h(40) of N560",
                       "values": gv, "ratio_to_reference": {k: gv[k] / gv["reference"] for k in keys}}
    endcut = {}
    for k in ("N280", "N560"):
        a, b = G[k]["hdot"][TGRID >= 37.5], uncut[k]["hdot"][TGRID >= 37.5]
        endcut[k] = {"max_rel_diff_t37.5_40": float(np.max(np.abs((a - b) / b))), "hdot40_cut_at_40": float(a[-1]),
                     "hdot40_whole_record": float(b[-1])}
    hd_ref = ref["hdot"]
    low = WIN & (np.abs(hd_ref) < HDOT_LOW)
    hdot_ref_low = {"t_with_abs_ref_hdot_below_0.01": TGRID[low].tolist(),
                    "min_ref_hdot_20_40": float(hd_ref[WIN].min()),
                    "t_of_min": float(TGRID[WIN][hd_ref[WIN].argmin()])}

    # ---- error of hdot outside the stall, and growth of each solver ----
    hdot_masked = {k: stats((G[k]["hdot"] - hd_ref) / hd_ref, WIN & ~low & n560_mask.get(k, True)) for k in keys}
    growth_summary = {}
    for k in SOLVERS:
        h, hd = G[k]["h"], G[k]["hdot"]
        ok = np.flatnonzero(WIN & np.isfinite(hd))
        i_min, i_max = ok[hd[ok].argmin()], ok[hd[ok].argmax()]
        row = {"h20": float(h[i20]), "h40": float(h[i40]), "hdot_25": float(hd[i25]),
               "hdot_min_20_40": float(hd[i_min]), "t_hdot_min": float(TGRID[i_min]),
               "hdot_max_20_40": float(hd[i_max]), "t_hdot_max": float(TGRID[i_max])}
        if k in PINN:
            eh, ed = errors["h"][k], errors["hdot"][k]
            row.update({"growth_velocity": gv[k], "growth_velocity_ratio": gv[k] / gv["reference"],
                        "h_mean_abs_rel_20_40": eh["20-40"]["mean_abs"], "h_max_abs_rel_20_40": eh["20-40"]["max_abs"],
                        "h_t_of_max": eh["20-40"]["t_of_max"], "h_mean_signed_rel_20_40": eh["20-40"]["mean_signed"],
                        "hdot_mean_abs_rel_20_40": ed["20-40"]["mean_abs"],
                        "hdot_max_abs_rel_20_40": ed["20-40"]["max_abs"], "hdot_t_of_max": ed["20-40"]["t_of_max"],
                        "hdot_mean_abs_err_over_mean_abs_ref_20_40": ed["mean_abs_err_over_mean_abs_ref"],
                        "hdot_mean_abs_rel_30_40": ed["30-40"]["mean_abs"],
                        "hdot_max_abs_rel_30_40": ed["30-40"]["max_abs"],
                        "hdot_mean_abs_rel_excl_stall": hdot_masked[k]["mean_abs"],
                        "hdot_max_abs_rel_excl_stall": hdot_masked[k]["max_abs"]})
        growth_summary[k] = row
    vs_w20 = {}
    for k in PINN[1:]:
        o, r = growth_summary[W20], growth_summary[k]
        vs_w20[k] = {
            **{q: [o[q], r[q]] for q in ("h_mean_abs_rel_20_40", "growth_velocity_ratio",
                                         "hdot_mean_abs_err_over_mean_abs_ref_20_40")},
            "toward_iles_h": r["h_mean_abs_rel_20_40"] < o["h_mean_abs_rel_20_40"],
            "toward_iles_growth_velocity": (abs(r["growth_velocity_ratio"] - 1.0) <
                                            abs(o["growth_velocity_ratio"] - 1.0)),
            "h_minus_nl05_chain_w20_at": {f"{t:g}": float(G[k]["h"][index(t)] - G[W20]["h"][index(t)])
                                          for t in (25.0, 30.0, 35.0, 40.0)}}
    closest = {q: sorted(PINN, key=lambda k: errors[q][k]["20-40"]["mean_abs"]) for q in ("h", "hdot")}
    closest["growth_velocity"] = sorted(PINN, key=lambda k: abs(gv[k] / gv["reference"] - 1.0))
    closest["hdot_mean_abs_err_over_mean_abs_ref"] = sorted(
        PINN, key=lambda k: errors["hdot"][k]["mean_abs_err_over_mean_abs_ref"])

    # window [0, 20], which the five trainings share, against the reference, and loss of window [20, 40] against growth
    h0, hd0 = G[W20]["h"], G[W20]["hdot"]
    above = np.flatnonzero((TGRID > 0.0) & (TGRID <= 20.0) & (hd0 > hd_ref))
    i_peak = int(hd_ref[:i20 + 1].argmax())
    window0 = {"h_rel_err": {f"{t:g}": float((h0[index(t)] - ref["h"][index(t)]) / ref["h"][index(t)])
                             for t in (5.0, 10.0, 12.5, 15.0, 17.5, 20.0)},
               "hdot": {f"{t:g}": [float(hd0[index(t)]), float(hd_ref[index(t)])]
                        for t in (10.0, 14.0, 15.0, 17.5, 20.0)},
               "t_ref_hdot_peak_0_20": float(TGRID[i_peak]), "ref_hdot_peak_0_20": float(hd_ref[i_peak]),
               "first_t_pinn_hdot_above_ref": float(TGRID[above[0]]) if above.size else None,
               "note": "hdot as [neural solver, reference]"}
    loss1 = {k: json.loads((ROOT / RUNS[k] / "w01" / "summary.json").read_text())["final"]["total"] for k in PINN}
    gr = {k: gv[k] / gv["reference"] for k in PINN}
    rl, rg = (np.argsort(np.argsort(v)) for v in ([loss1[k] for k in PINN], [-gr[k] for k in PINN]))
    n = len(PINN)
    loss_vs_growth = {"window1_final_training_loss": loss1, "growth_velocity_ratio": gr,
                      "spearman_loss_vs_minus_growth": float(1.0 - 6.0 * np.sum((rl - rg) ** 2) / (n * (n ** 2 - 1))),
                      "note": "final loss of the window that starts at t = 20, Spearman coefficient 1 if a lower loss "
                              "always goes with faster growth"}

    # ---- transition time on each iLES grid, and rate of theta_Y of every solver ----
    trans = {}
    for k in ILES:
        tr, trv = (C.transition_time(cut_case(cases[k]), comp=q) for q in ("Y", "V"))
        trans[k] = {"t_tr_theta_Y": tr.t if tr else None, "h_tr": tr.h if tr else None,
                    "t_tr_theta_V": trv.t if trv else None}
    theta_rate = {}
    for k in SOLVERS:
        cc = cut_case(cases[k], T_END)
        tr = C.transition_time(cc, comp="Y")
        s = C.comp_series(cc.d, phys, comp="Y")
        t, theta = s["t"], np.asarray(s["theta"], float)
        rate = R.time_derivative(t, theta, C.TRANSITION_WIN)
        m = (t >= 20.0 - 1e-9) & (t <= t[-1] - 0.5 * C.TRANSITION_WIN + 1e-9)
        theta_rate[k] = {"t_tr_theta_Y_cut": tr.t if tr else None, "max_dtheta_dt_20_end": float(rate[m].max()),
                         "t_of_max": float(t[m][rate[m].argmax()]),
                         "theta_Y_20": float(theta[np.isclose(t, 20.0)][0]), "theta_Y_end": float(theta[-1]),
                         "t_end": float(t[-1])}

    # ---- fields and vortex roll-up measures ----
    x280, y280 = R.grid(phys, 280)
    x140, y140 = R.grid(phys, 140)
    P280 = pinn_Y(280, ROLL_T, ("pinn_Y_n280.npz", "pinn_Y_n280_epochs4x_width256.npz"))
    P560 = pinn_Y(560, CHECK560_T, ("pinn_Y_n560_check.npz", "pinn_Y_n560_check_epochs4x_width256.npz"))
    grids = ("common280", "common140", "native")
    roll = {g: {k: {} for k in SOLVERS} for g in grids}
    macro = {g: {k: {} for k in SOLVERS} for g in grids}
    check560 = {k: {} for k in PINN}
    for k in SOLVERS:
        d = cases[k].d
        for tt in ROLL_T:
            key = f"{tt:g}"
            if k in PINN:
                xp, yp, Yd, _ = P280[k]
                assert np.allclose(xp, x280) and np.allclose(yp, y280)
                assert np.allclose(d["x"], x140) and np.allclose(d["y"], y140)
                Y140 = np.asarray(d["Y_s"][C.snapshot_index(d, tt)], float)
                fields = {"common280": (x280, y280, Yd[tt]), "common140": (x140, y140, Y140),
                          "native": (x140, y140, Y140)}
                if tt in CHECK560_T:
                    x5, y5, Y5, _ = P560[k]
                    check560[k][key] = {"vortex_rollup": M.vortex_rollup_measures(x5, y5, Y5[tt], phys),
                                        "macro": M.macro_from_Y(x5, y5, Y5[tt], phys)}
            else:
                f = iles_dump(k, tt)
                if f is None:
                    continue
                x, y, Y = f["x"], f["y"], f["Yh"]
                fields = {"common280": (x280, y280, M.regrid(x, y, Y, x280, y280)),
                          "common140": (x140, y140, M.regrid(x, y, Y, x140, y140)), "native": (x, y, Y)}
                # snapshot_record on the dump must reproduce the record of the simulation
                s = R.snapshot_record(x, y, f["rho"], f["u"], f["v"], f["p"], Y, phys)[0]
                i = int(np.flatnonzero(np.isclose(d["t"], tt))[0])
                for q in ("h", "h_Y4", "a_b", "a_s", "Theta"):
                    assert abs(s[q] - float(d[q][i])) < 1e-9 * max(1.0, abs(s[q])), (k, tt, q, s[q], d[q][i])
            for g, (x, y, Y) in fields.items():
                roll[g][k][key] = M.vortex_rollup_measures(x, y, Y, phys)
                macro[g][k][key] = M.macro_from_Y(x, y, Y, phys)
        print(f"[roll] {k} done", flush=True)

    common = roll["common280"]
    verdict = {k: {f"{t:g}": {"vortex_rollup": common[k][f"{t:g}"]["f_fold5"] >= CURL_MIN,
                              "overhang": common[k][f"{t:g}"]["f_fold3"] >= OVERHANG_MIN,
                              **{q: common[k][f"{t:g}"][q] for q in ("f_fold5", "f_fold3", "n_cross", "n_cross_max",
                                                                     "Lc_Y", "Lc_V", "A_mix")}}
                   for t in VERDICT_T if f"{t:g}" in common[k]} for k in SOLVERS}
    any_vortex_rollup = {}
    for k in PINN:
        by_grid = {g: roll[g][k] for g in grids}
        by_grid["n560_check"] = {t: v["vortex_rollup"] for t, v in check560[k].items()}
        every = [m for r in by_grid.values() for m in r.values()]
        any_vortex_rollup[k] = {g: [t for t, m in r.items() if m["f_fold5"] >= CURL_MIN] for g, r in by_grid.items()}
        any_vortex_rollup[k].update({"max_f_fold5_any_grid_t": max(m["f_fold5"] for m in every),
                                     "max_n_cross_any_grid_t": max(m["n_cross_max"] for m in every)})
    onset = {k: {t: {q: r[t][q] for q in ("f_fold3", "f_fold5", "Lc_Y")} for t in ("10", "15", "20") if t in r}
             for k, r in roll["native"].items()}
    grid_effect = {k: {t: {q: {g: macro[g][k][t][q] for g in grids} for q in macro["native"][k][t]}
                       for t in macro["native"][k]} for k in SOLVERS}
    ge_max = {q: {k: max(abs(v[q]["common280"] - v[q]["native"]) / abs(v[q]["common280"])
                         for t, v in grid_effect[k].items() if float(t) >= 20.0) for k in SOLVERS}
              for q in ("h", "a_b", "a_s", "Theta", "theta_Y", "a4")}

    # ---- table ----
    table = []
    for tt in TABLE_T:
        i, key = index(tt), f"{tt:g}"
        for q in TABLE_Q:
            if q == "f_fold5":
                vals = {k: common[k][key][q] for k in SOLVERS if key in common[k]}
            else:
                vals = {k: float(G[k][q][i]) for k in SOLVERS if np.isfinite(G[k][q][i])}
            by_grid = {k: vals[k] for k in ILES if k in vals}
            rg = f"N{ref_grid[i]}"
            table.append({"t": tt, "quantity": q, "iles_ref_grid": rg, "iles": vals[rg], "iles_by_grid": by_grid,
                          "spread_lo": min(by_grid.values()), "spread_hi": max(by_grid.values()),
                          **{k: vals[k] for k in PINN}})

    # ---- json ----
    info = {
        "sources": M.sources(cases),
        "changes": CHANGE,
        "windows": {k: C.chain_edges(cases[k].path) for k in PINN},
        "window1_final_training_loss": loss1,
        "pinn_field_sources": {"n280": {k: P280[k][3] for k in PINN}, "n560": {k: P560[k][3] for k in PINN},
                               "n140": "eval.npz Y_s"},
        "scales": {"tau0": tau0, "lambda0": lam0, "U0": U0,
                   "note": "all values in solver units, tau0 = scale of t, lambda0 of h, a_b, and a_s, and U0 of hdot"},
        "iles_status": {k: {"status": c.status, "run_t_end": c.run_t_end, "record_t_end": c.t_end}
                        for k, c in iles.items()},
        "definitions": {
            **M.DEFINITIONS,
            "record": "cut at t = 40 before the derivative (N1120 ends at t = 36.5)",
            "grids": "series: networks on 196 x 140 (eval.npz), iLES in situ on 392 x 280, 784 x 560, and 1568 x 1120",
            "common280, common140": "iLES dumps sampled at the nodes of the coarser grid (linear in x)",
            "native": "networks on 196 x 140, iLES on the grid of the simulation",
            "vortex_rollup, overhang": f"f_fold5 >= {CURL_MIN} and f_fold3 >= {OVERHANG_MIN}",
            "excl_stall": f"without the times at which |hdot| of the reference is below {HDOT_LOW}",
            "mean_abs_err_over_mean_abs_ref": "mean |X - X_ref| / mean |X_ref|"},
        "reference_rule": "N1120 to t = 36.5 and N560 after it, for the fields N1120 to t = 35 and N560 at t = 40",
        "identity_t_lt_20": ident,
        "table": table,
        "errors_20_40": errors,
        "errors_20_40_hdot_ref_switch_34": {"rule": "hdot reference N1120 to t = 34 (last centered window), N560 after",
                                            "errors": errors_alt},
        "growth_velocity_20_40": growth_velocity,
        "iles_spread_rel_20_40": spread_rel,
        "hdot_reference_near_zero": hdot_ref_low,
        "hdot_end_effects": endcut,
        "extra_hdot_rel_err_excl_stall_20_40": hdot_masked,
        "extra_growth_summary": growth_summary,
        "extra_vs_nl05_chain_w20": vs_w20,
        "extra_closest_first": closest,
        "extra_window0_context": window0,
        "extra_loss_vs_growth": loss_vs_growth,
        "transition": trans,
        "extra_theta_Y_rate_cut40": theta_rate,
        "vortex_rollup": roll,
        "vortex_rollup_reference_grid": {f"{t:g}": f"N{ref_grid[index(t)]}" for t in ROLL_T},
        "vortex_rollup_verdict_common280": verdict,
        "vortex_rollup_any_grid": any_vortex_rollup,
        "vortex_rollup_onset_native": onset,
        "pinn_n560_check": check560,
        "grid_effect_macro": grid_effect,
        "grid_effect_macro_max_rel_common280_vs_native_t_ge_20": ge_max,
    }
    (OUT / "retrain_growth.json").write_text(json.dumps(M.finite(info), indent=1, allow_nan=False))
    print(f"[saved] {OUT / 'retrain_growth.json'}")


if __name__ == "__main__":
    main()
