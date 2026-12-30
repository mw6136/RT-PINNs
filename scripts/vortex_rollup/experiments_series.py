"""Width, growth rate, and tip amplitudes of the five trainings and of the iLES to t = 30, with errors against N1120.

    python scripts/vortex_rollup/experiments_series.py [KEY ...]

Writes series.json and series.npz to results/figures/cache/vortex_rollup_experiments. With KEY, the folder of another
marching solver in results/growth, it only prints the errors where the solver ends (Section S5.2, cap-stage trainings).
"""
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
sys.dont_write_bytecode = True

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("RTPINN_DATA") or CODE).resolve()  # the folder that holds results/
sys.path.insert(0, str(CODE))
CACHE = ROOT / "results" / "figures" / "cache" / "vortex_rollup_experiments"

import numpy as np  # noqa: E402

import experiments_measures as M  # noqa: E402
from rtpinn.figs import common as C  # noqa: E402

RUNS = {"nl05_chain_w20": "results/growth/nl05_chain_w20",
        "nl05_chain_w20_epochs4x": "results/growth/nl05_chain_w20_epochs4x",
        "nl05_chain_w5": "results/growth/nl05_chain_w5",
        "nl05_chain_w5_causal": "results/growth/nl05_chain_w5_causal",
        "nl05_chain_iles_seeded_t15": "results/growth/nl05_chain_iles_seeded_t15"}
PINN = tuple(RUNS)
ILES = M.ILES
T_END = 30.0
TGRID = np.round(np.arange(0.0, T_END + 1e-9, 0.5), 10)
T_REPORT = tuple(np.round(np.arange(0.0, 30.0 + 1e-9, 2.5), 6))
STALL = (24.0, 27.0)
QUANT = M.QUANT


def end_errors(keys):
    """Print the errors of h, a_b, and a_s against N1120 at the last time of the marching solvers `keys`."""
    cases = M.pinn_cases({k: f"results/growth/{k}" for k in keys})
    n1120 = M.iles_cases_std(cases[keys[0]].phys)["N1120"]
    for k, c in cases.items():
        s, ref = (M.on_grid(M.series_of(z, c.t_end), [c.t_end]) for z in (c, n1120))
        print(f"{k} at t = {c.t_end:g}: "
              + ", ".join(f"{q} {100.0 * (s[q][0] / ref[q][0] - 1.0):+.2f} %" for q in ("h", "a_b", "a_s")))


def main():
    if sys.argv[1:]:
        end_errors(sys.argv[1:])
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    pinn = M.pinn_cases(RUNS)
    phys = pinn["nl05_chain_w20"].phys
    for k in PINN:
        assert pinn[k].t_end >= T_END - 1e-9, (k, pinn[k].t_end)
    tau0, lam0, U0 = C.scales(phys)
    iles = M.iles_cases_std(phys)
    cases = {**pinn, **iles}
    G = {k: M.on_grid(M.series_of(c, T_END), TGRID) for k, c in cases.items()}
    G40 = {k: M.on_grid(M.series_of(iles[k], 40.0), TGRID) for k in ILES}  # cut at 40 to show the end effect
    ref = {q: G["N1120"][q] for q in QUANT}
    assert np.all(np.isfinite(ref["h"])), "N1120 must cover [0, 30]"

    per_t = {}
    for t in T_REPORT:
        i = int(np.flatnonzero(np.isclose(TGRID, t))[0])
        row = {"t_over_tau0": t / tau0}
        for k in PINN + ILES:
            g = G[k]
            e = {q: float(g[q][i]) for q in ("h", "hdot", "a_b", "a_s", "h_V", "Theta", "theta_Y", "a4")}
            e.update({"h_over_lambda0": e["h"] / lam0, "hdot_over_U0": e["hdot"] / U0,
                      "h_err_pct": 100.0 * (e["h"] / ref["h"][i] - 1.0),
                      "a_b_err_pct": 100.0 * (e["a_b"] / ref["a_b"][i] - 1.0) if ref["a_b"][i] else None,
                      "a_s_err_pct": 100.0 * (e["a_s"] / ref["a_s"][i] - 1.0) if ref["a_s"][i] else None,
                      "hdot_minus_ref_over_U0": (e["hdot"] - ref["hdot"][i]) / U0})
            if k in ILES:
                e["hdot_cut40"] = float(G40[k]["hdot"][i])
            row[k] = e
        per_t[f"{t:g}"] = row

    # hdot on [24, 27], where the window of the derivative does not reach the end of the records at t = 30
    stall = {}
    m = (TGRID >= STALL[0] - 1e-9) & (TGRID <= STALL[1] + 1e-9)
    for k in PINN + ILES:
        hd = G[k]["hdot"][m]
        j = int(np.nanargmin(np.abs(hd)))
        stall[k] = {"min_abs_hdot_24_27": float(abs(hd[j])), "t_of_min": float(TGRID[m][j]),
                    "min_abs_hdot_over_U0": float(abs(hd[j]) / U0), "hdot_24_27": [float(v) for v in hd],
                    "stall_iles_criterion_lt_0.01": bool(abs(hd[j]) < 0.01)}
        if k in ILES:
            hd40 = G40[k]["hdot"][m]
            stall[k]["min_abs_hdot_24_27_cut40"] = float(np.nanmin(np.abs(hd40)))
    stall["t_samples"] = [float(v) for v in TGRID[m]]

    i20, i30 = int(np.flatnonzero(TGRID == 20.0)[0]), int(np.flatnonzero(TGRID == 30.0)[0])
    gv = {k: float((G[k]["h"][i30] - G[k]["h"][i20]) / 10.0) for k in PINN + ILES}
    growth_velocity = {"definition": "(h(30) - h(20)) / 10",
                       "values": gv, "values_over_U0": {k: v / U0 for k, v in gv.items()},
                       "ratio_to_N1120": {k: gv[k] / gv["N1120"] for k in PINN + ILES}}

    # errors relative to N1120 on [0, 10], [10, 20], and [20, 30]
    errs = {}
    for k in PINN + ("N280", "N560"):
        errs[k] = {}
        for q in ("h", "a_b", "a_s"):
            rel = (G[k][q] - ref[q]) / ref[q]
            errs[k][q] = {}
            for lo, hi in ((0.0, 10.0), (10.0, 20.0), (20.0, 30.0)):
                mm = (TGRID >= lo - 1e-9) & (TGRID <= hi + 1e-9) & (TGRID > 0)
                a = np.abs(rel[mm])
                jj = int(np.nanargmax(a))
                errs[k][q][f"{lo:g}-{hi:g}"] = {"mean_abs_pct": 100 * float(np.nanmean(a)),
                                                "max_abs_pct": 100 * float(a[jj]), "t_of_max": float(TGRID[mm][jj]),
                                                "mean_signed_pct": 100 * float(np.nanmean(rel[mm]))}
        hd = G[k]["hdot"]
        errs[k]["hdot"] = {f"{lo:g}-{hi:g}": float(np.nanmean(np.abs(hd[mm] - ref["hdot"][mm])) /
                                                     np.nanmean(np.abs(ref["hdot"][mm])))
                           for lo, hi in ((0.0, 10.0), (10.0, 20.0), (20.0, 30.0))
                           for mm in [(TGRID >= lo - 1e-9) & (TGRID <= hi + 1e-9)]}

    npz = {"t": TGRID, "tau0": tau0, "lambda0": lam0, "U0": U0, "solvers": np.array(PINN + ILES)}
    for k in PINN + ILES:
        for q in QUANT:
            npz[f"{k}_{q}"] = G[k][q]
    for k in ILES:
        npz[f"{k}_hdot_cut40"] = G40[k]["hdot"]
    np.savez_compressed(CACHE / "series.npz", **npz)
    out = {"sources": M.sources(cases),
           "windows": {k: C.chain_edges(pinn[k].path) for k in PINN},
           "scales": {"tau0": tau0, "lambda0": lam0, "U0": U0},
           "iles_status": {k: {"status": iles[k].status, "record_t_end": iles[k].t_end} for k in ILES},
           "definitions": {**{q: M.DEFINITIONS[q] for q in ("h", "h_V", "hdot", "a_b, a_s", "Theta", "theta_Y", "a4")},
                           "record": "from eval.npz (n = 140) or in situ (iLES), cut at t = 30 before the derivative",
                           "hdot_cut40": "hdot of the iLES records cut at t = 40",
                           "err_pct": "100 (X / X_N1120 - 1)",
                           "errors": "err_pct of h, a_b, and a_s, and mean |X - X_N1120| / mean |X_N1120| of hdot"},
           "per_t": per_t, "stall_24_27": stall, "growth_velocity_20_30": growth_velocity, "errors": errs}
    (CACHE / "series.json").write_text(json.dumps(M.finite(out), indent=1, allow_nan=False))
    for t in T_REPORT:
        r = per_t[f"{t:g}"]
        print(f"t = {t:4.1f}: " + "  ".join(f"{k} h {r[k]['h']:.4f} ({r[k]['h_err_pct']:+.2f} %) hd {r[k]['hdot']:.4f}"
                                           for k in PINN + ("N560", "N1120")), flush=True)
    print(f"[saved] {CACHE / 'series.json'}")


if __name__ == "__main__":
    main()
