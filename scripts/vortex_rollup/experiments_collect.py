"""All results of the vortex roll-up experiments in one file, measures.json.

    python scripts/vortex_rollup/experiments_collect.py

It reads what experiments_series.py, experiments_fields.py (for each of the five trainings, N560, and N1120), and
experiments_residual.py (for each training, with the options named there) wrote to
results/figures/cache/vortex_rollup_experiments, and the training logs.
"""
import csv
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import experiments_measures as M  # noqa: E402
from experiments_series import PINN, RUNS  # noqa: E402

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("RTPINN_DATA") or CODE).resolve()  # the folder that holds results/
CACHE = ROOT / "results" / "figures" / "cache" / "vortex_rollup_experiments"
ILES = ("N560", "N1120")
T_ALL = tuple(f"{t:g}" for t in np.arange(0.0, 30.0 + 1e-9, 2.5))
EQW = (1.0, 1.0, 1.0, 1.0, 5.0)  # equation weights of the training loss
EQS = ("mass", "species", "mom_x", "mom_y", "energy")
CHANGE = {"nl05_chain_w20": "windows of 20 time units, 1500 epochs each",
          "nl05_chain_w20_epochs4x": "6000 epochs in the window [0, 20], then windows of 5 time units with 1500",
          "nl05_chain_w5": "windows of 5 time units, 1500 epochs each",
          "nl05_chain_w5_causal": "as nl05_chain_w5, with causal weights in the loss",
          "nl05_chain_iles_seeded_t15": "window [0, 15] fitted to the iLES N560 at t = 15, then windows of 2.5 time "
                                        "units trained on the equations"}


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def read_log(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def eqw(row, pre):
    """Weighted sum over the equations of the loss columns <pre>_<equation> of one log row."""
    return sum(w * float(row[f"{pre}_{e}"]) for w, e in zip(EQW, EQS))


def ratios(bins):
    """Bins of the residual without the parts of the loss."""
    return [{q: b[q] for q in ("t0", "t1", "ratio")} for b in bins]


def per_t_table(series, fields):
    """{t: {solver: measures}} on t = 0, 2.5, ..., 30."""
    out = {}
    for t in T_ALL:
        row = {"t_over_tau0": series["per_t"][t]["t_over_tau0"]}
        ref_iles_field = fields["N560"]["times"].get(t)
        for k in PINN + ILES:
            s = series["per_t"][t][k]
            e = {q: s[q] for q in ("h", "h_over_lambda0", "h_err_pct", "hdot", "hdot_over_U0", "a_b", "a_s",
                                   "a_b_err_pct", "a_s_err_pct")}
            if k in ILES:
                e["hdot_cut40"] = s.get("hdot_cut40")
            f = fields[k]["times"].get(t)
            if f is not None:
                r, m, sh = f["roll"], f["macro"], f.get("sheet") or {}
                e.update({"f_fold3": r["f_fold3"], "f_fold5": r["f_fold5"], "n_cross": r["n_cross"],
                          "n_cross_max": r["n_cross_max"], "Lc_Y": r["Lc_Y"], "A_mix": r["A_mix"],
                          "h_on_N560_grid": m["h"],
                          "delta_omega_over_Delta": sh.get("delta_omega_over_Delta"),
                          "delta_Y_over_Delta": sh.get("delta_Y_over_Delta"),
                          "pure_share": sh.get("pure_share"),
                          "band_share": (sh.get("abs_omega_location") or {}).get("band"),
                          "pure_fluid_omega_tau0_p90": (sh.get("pure_fluid_omega_tau0") or {}).get("p90"),
                          "omega_pk_median": sh.get("omega_pk_median"), "gamma_median": sh.get("gamma_median")})
                if k in PINN:
                    e["window"] = f.get("window")
                if ref_iles_field is not None and ref_iles_field["roll"]["Lc_Y"]:
                    e["Lc_Y_over_iles_N560"] = r["Lc_Y"] / ref_iles_field["roll"]["Lc_Y"]
            row[k] = e
        out[t] = row
    return out


def training_epochs4x(res, table):
    """First window of nl05_chain_w20_epochs4x (6000 epochs) against that of nl05_chain_w20 (1500 epochs). The epochs
    compared are multiples of 200, which are logged on newly drawn points."""
    a, b = "nl05_chain_w20", "nl05_chain_w20_epochs4x"
    rk = "ratio_nl05_chain_w20_epochs4x_over_nl05_chain_w20"
    to, ta = ({int(float(r["epoch"])): r for r in read_log(ROOT / RUNS[k] / "w00" / "log.csv")} for k in (a, b))
    so, sa = (jload(ROOT / RUNS[k] / "w00" / "summary.json") for k in (a, b))

    def row(r):
        return {"total": float(r["total"]), "lr": float(r["lr"]), "t0_slice_eqw": eqw(r, "t0"),
                "pde_draw_eqw": eqw(r, "pde")}

    def pair(ro, ra):
        return {a: row(ro), b: row(ra), rk: float(ra["total"]) / float(ro["total"])}

    epochs = range(200, 1500, 200)
    rb = {k: [r for r in res[k]["bins"] if r["t1"] <= 20.0 + 1e-9] for k in (a, b, "nl05_chain_w5")}
    return {
        "final_total": {"nl05_chain_w20_epoch_1499": so["final"]["total"],
                        "nl05_chain_w20_epochs4x_epoch_5999": sa["final"]["total"],
                        rk: sa["final"]["total"] / so["final"]["total"]},
        "wall_s": {a: so["wall_s"], b: sa["wall_s"]},
        "matched_epoch": {str(e): pair(to[e], ta[e]) for e in epochs},
        "matched_schedule_fraction_e_vs_4e": {f"{e}/{4 * e}": pair(to[e], ta[4 * e]) for e in epochs},
        "residual_bins_0_20": {k: ratios(v) for k, v in rb.items()},
        "residual_ratio_nl05_chain_w20_epochs4x_over_nl05_chain_w20_0_20": [
            q["ratio"] / o["ratio"] for q, o in zip(rb[b], rb[a])],
        "width_and_sheet": {t: {k: {q: table[t][k].get(q) for q in (
            "h_err_pct", "a_b_err_pct", "a_s_err_pct", "Lc_Y", "delta_omega_over_Delta", "pure_share", "f_fold3",
            "f_fold5")} for k in (a, b, "nl05_chain_w5") + ILES} for t in ("2.5", "5", "10", "15", "17.5", "20")}}


def causal_issue(res, series):
    """Where the causal weights of nl05_chain_w5_causal stop the training, with nl05_chain_w5 for comparison."""
    two = ("nl05_chain_w5_causal", "nl05_chain_w5")
    wins = []
    for k in range(6):
        logs = {r: read_log(ROOT / RUNS[r] / f"w{k:02d}" / "log.csv") for r in two}
        c = res["nl05_chain_w5_causal"]["causal"][k]
        wins.append({
            "window": k, "t": [c["t_min"], c["t_max"]],
            "final_total": {r: float(v[-1]["total"]) for r, v in logs.items()},
            "epoch0_total": {r: float(v[0]["total"]) for r, v in logs.items()},
            "epoch0_t0_slice_eqw": {r: eqw(v[0], "t0") for r, v in logs.items()},
            "final_t0_slice_eqw": {r: eqw(v[-1], "t0") for r, v in logs.items()},
            "final_draw_pde_uniform_mean_eqw": {r: eqw(v[-1], "pde") for r, v in logs.items()},
            "logged_causal_min_w": [[int(float(r["epoch"])), float(r["causal_min_w"])] for r in logs[two[0]]],
            "end_weights_per_bin": c["weights"], "end_bin_loss_eqw": c["bin_loss_eqw"], "bin_edges": c["bin_edges"],
            "end_points_per_bin": c["bin_points"], "t_first_end_weight_below_0.01": c["t_first_weight_below_0.01"],
            "share_of_bins_below_0.01": c["share_of_window_weight_below_0.01"]})
    ev = {}
    for k, p, qs in ((two[0], f"{RUNS[two[0]]}/eval.npz", ("max_mach", "K", "mass_drift")),
                     (two[1], f"{RUNS[two[1]]}/eval.npz", ("max_mach", "K", "mass_drift")),
                     ("N560", "results/pyranda/RT_2D_N560/timeseries.npz", ("max_mach", "K")),
                     ("N1120", "results/pyranda/RT_2D_N1120/timeseries.npz", ("max_mach", "K"))):
        with np.load(ROOT / p) as z:
            v = {q: z["mach" if q == "max_mach" else q] for q in qs}
            ev[k] = {f"{t:g}": {q: float(v[q][i]) for q in qs} for i, t in enumerate(z["t"])
                     if t in (15.0, 17.5, 20.0, 22.5, 24.5, 25.0, 26.0, 27.5, 30.0)}
    fine = {k: ratios(res[k]["fine_bins"]) for k in two}
    above = {k: next((b["t0"] for b in v if b["ratio"] > 1.0), None) for k, v in fine.items()}
    return {
        "windows": wins, "fine_residual_15_30": fine, "first_fine_bin_above_frozen": above, "eval_series": ev,
        "h": {t: {k: series["per_t"][t][k]["h"] for k in two + ("N1120",)}
              for t in ("17.5", "20", "22.5", "25", "27.5", "30")}}


def compact(table, resid, times=("5", "10", "15", "17.5", "20", "25", "30")):
    """Rows of the key measures per time and solver, with the residual ratio of the bin that ends at t."""
    rows = []
    for t in times:
        for k in PINN + ILES:
            e = table[t][k]
            b = next((r["ratio"] for r in resid.get(k, []) if abs(r["t1"] - float(t)) < 1e-9), None)
            rows.append({"t": float(t), "solver": k, **{q: e.get(q) for q in (
                "h", "h_err_pct", "hdot_over_U0", "a_b_err_pct", "a_s_err_pct", "f_fold3", "f_fold5", "Lc_Y",
                "delta_omega_over_Delta", "pure_share")}, "ratio_bin_ending_at_t": b})
    return rows


def iles_checks(fields):
    """Folds, interface length, and sheet thickness of the iLES in two ways: N560 from the field dump and from the video
    frame, and N1120 on the N560 grid and on the grid of the simulation."""
    def pair(m, m2, roll_keys):
        return {**{q: [m["roll"][q], m2["roll"][q]] for q in roll_keys},
                "delta_omega_over_Delta": [(v.get("sheet") or {}).get("delta_omega_over_Delta") for v in (m, m2)]}
    return {"N560_video_vs_dump": {t: pair(m, m["video_check"], ("f_fold3", "f_fold5"))
                                   for t, m in fields["N560"]["times"].items() if m.get("video_check")},
            "N1120_on_N560_grid_vs_native": {t: pair(m, m["native"], ("f_fold5", "f_fold3", "Lc_Y"))
                                             for t, m in fields["N1120"]["times"].items()}}


def main():
    series = jload(CACHE / "series.json")
    fields = {k: jload(CACHE / f"fields_{k}.json") for k in PINN + ILES}
    res = {k: jload(CACHE / f"residual_{k}.json") for k in PINN}
    table = per_t_table(series, fields)
    cols = ("t0", "t1", "ratio", "loss", "frozen", "loss_eqw", "parts")
    resid = {k: [{q: b[q] for q in cols} for b in res[k]["bins"]] for k in PINN}
    causal = causal_issue(res, series)
    out = {
        "runs": {k: {"folder": RUNS[k], "change": CHANGE[k], "windows": series["windows"][k],
                     "src": fields[k].get("src")} for k in PINN},
        "scales": series["scales"],
        "definitions": {
            **{q: v for q, v in series["definitions"].items() if q not in ("h_V", "Theta", "theta_Y", "a4")},
            "grid": "folds, interface length, and vortex sheet on the N560 grid (784 x 560) for every solver",
            **{q: M.DEFINITIONS[q] for q in ("f_fold3, f_fold5", "Lc_Y", "A_mix")},
            "delta_omega_over_Delta": "sheet thickness int omega ds / max |omega| over Delta = 2 L_x/256, median of "
                                      "cuts normal to Y_h = 1/2 on the spike stems",
            "delta_Y_over_Delta": "10-90 % thickness of Y_h over Delta, on the same cuts",
            "gamma_median, omega_pk_median": "circulation per length and largest |omega| of the sheet on the cuts",
            "band_share": "share of int |omega| dA in the layer 0.01 < Y_h < 0.99",
            "pure_share": "share of int |omega| dA more than 4 Delta from the layer",
            "pure_fluid_omega_tau0_p90": "90th percentile of |omega| tau_0 where Y_h < 0.001 or Y_h > 0.999",
            "ratio": "L_PDE / L_f at 4096 uniform points per bin (1024 per fine bin), L_f = PDE loss of the frozen "
                     "initial state"},
        "compact_table": compact(table, resid),
        "per_t": table,
        "residual_bins": resid,
        "residual_fine_15_30": causal["fine_residual_15_30"],
        "stall_test_24_27": series["stall_24_27"],
        "growth_velocity_20_30": series["growth_velocity_20_30"],
        "errors_vs_N1120": series["errors"],
        "nl05_chain_w20_epochs4x_training": training_epochs4x(res, table),
        "nl05_chain_w5_causal_issue": causal,
        "iles_checks": iles_checks(fields),
    }
    (CACHE / "measures.json").write_text(json.dumps(M.finite(out), indent=1, allow_nan=False), encoding="utf-8")
    print(f"[saved] {CACHE / 'measures.json'}")


if __name__ == "__main__":
    main()
