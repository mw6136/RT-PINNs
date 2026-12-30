"""PDE residual of a marching solver relative to that of the frozen initial state, at random points in time bins.

    python scripts/vortex_rollup/experiments_residual.py KEY [--fine] [--causal] [--seed N] [--bins WIDTH T_END]
    python scripts/vortex_rollup/experiments_residual.py KEY --draws T0 T1

KEY is a marching solver in results/growth. The bins are 2.5 time units wide, up to t = 30 or the end of the solver. The
paper uses --bins 5 40 for nl05_chain_w20 and nl05_chain_w20_retrain_* (Table 5, Section 5.2), --seed 777 for a second
draw of the points (Section S5.2), and --draws, the mean over 12 draws, for nl05_chain_w5 (15 20) and mm_chain (10 17.5)
in Section 3.4. experiments_collect.py needs --fine for nl05_chain_w5 and --fine --causal for nl05_chain_w5_causal.
Writes residual_<KEY>[_bins<WIDTH>][_s<N>|_draws].json to results/figures/cache/vortex_rollup_experiments.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
sys.dont_write_bytecode = True

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("RTPINN_DATA") or CODE).resolve()  # the folder that holds results/
sys.path.insert(0, str(CODE))
CACHE = ROOT / "results" / "figures" / "cache" / "vortex_rollup_experiments"

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
from scipy.stats import qmc  # noqa: E402

from rtpinn import diagnostics as D  # noqa: E402
from rtpinn import losses as Lz  # noqa: E402
from rtpinn.chain import load_chain  # noqa: E402

EQW = (1.0, 1.0, 1.0, 1.0, 5.0)  # equation weights of the training loss
SEEDS = (12345, 777, *range(1, 11))  # of the 12 draws, the first one is the default


def log(msg):
    print(msg, flush=True)


def bins(model, phys, n, seed, width, start, end, batch=4096):
    """Residual loss of the model and of the frozen initial state in the whole bins [q width, (q + 1) width) between
    start and end, at n points per bin (those of rtpinn.diagnostics.quarter_losses). ratio_layer is the ratio at the
    points in the layer 0.01 < Y_h < 0.99 of the model."""
    p0 = next(model.parameters())
    dt, dev = p0.dtype, p0.device
    frozen = D.FrozenModel(phys, dtype=dt, device=dev)
    rows = []
    for q in range(math.ceil(start / width), int(end / width)):
        t_0 = time.time()
        t0, t1 = q * width, (q + 1) * width
        u = qmc.LatinHypercube(d=3, seed=np.random.default_rng([int(seed), q])).random(int(n))
        X = torch.tensor(np.stack([t0 + (t1 - t0) * u[:, 0], phys.Lx * u[:, 1], phys.Ly * u[:, 2]], 1),
                         dtype=dt, device=dev)
        L = Lf = Lw = S = Sf = 0.0
        parts_acc = {}
        for i in range(0, X.shape[0], batch):
            Xb = X[i:i + batch]
            l, pp, sq, _ = Lz.pde_loss(model, phys, Xb, True)
            L += float(l) * Xb.shape[0]
            for k, v in pp.items():
                parts_acc[k] = parts_acc.get(k, 0.0) + float(v) * Xb.shape[0]
            Lw += sum(w * float(pp[k]) for w, k in zip(EQW, Lz.EQUATIONS)) * Xb.shape[0]
            lf, _, sqf, _ = Lz.pde_loss(frozen, phys, Xb, True)
            Lf += float(lf) * Xb.shape[0]
            with torch.no_grad():
                Y = model.mass_fraction(Xb)
            layer = (Y > 0.01) & (Y < 0.99)
            S += float(sq[layer].sum())
            Sf += float(sqf[layer].sum())
        N = X.shape[0]
        L, Lf, Lw = L / N, Lf / N, Lw / N
        rows.append({"q": q, "t0": t0, "t1": t1, "loss": L, "frozen": Lf, "ratio": L / Lf if Lf > 0 else None,
                     "ratio_layer": S / Sf if Sf > 0 else float("nan"), "loss_eqw": Lw,
                     "parts": {k: v / N for k, v in parts_acc.items()}})
        log(f"  [{t0:6.3f}, {t1:6.3f}) ratio {L / Lf:.4g}, in the layer {rows[-1]['ratio_layer']:.4g}  "
            f"(L {L:.3e}, L_f {Lf:.3e}; {time.time() - t_0:.0f} s)")
    return rows


def causal_check(run_dir, model):
    """Causal weights w_i = exp(-eps sum_{j<i} L_j) of each window after training, on the last training points, with
    eps = causal_eps of config.json."""
    out = []
    for k, w in enumerate(model.windows):
        wd = Path(run_dir) / f"w{k:02d}"
        ck = torch.load(wd / "ckpt.pt", map_location="cpu", weights_only=False)
        X = ck["X_pde"]
        cfg = json.loads((wd / "config.json").read_text())
        tc = cfg["train"]
        assert tc.get("causal"), f"{wd.name} was trained without causal weights"
        t_lo, t_hi = float(w.phys.t_min), float(w.phys.t_max)
        sq_all = []
        for i in range(0, X.shape[0], 2048):
            _, r = Lz.pde_residuals(w, w.phys, X[i:i + 2048], True)
            sq_all.append(Lz.squared_residual({kk: v.detach() for kk, v in r.items()}, tc["eq_weights"]))
        sq = torch.cat(sq_all, 0)[:, 0]
        b, Lb = Lz.causal_bin_losses(X[:, 0].detach(), sq, int(tc["causal_bins"]), t_hi, t_lo)
        wts = Lz.causal_weights(Lb, float(tc["causal_eps"]))
        cnt = torch.bincount(b, minlength=int(tc["causal_bins"]))
        edges = np.linspace(t_lo, t_hi, int(tc["causal_bins"]) + 1)
        first_small = [float(edges[i]) for i in range(len(wts)) if float(wts[i]) < 1e-2]
        rows = list(csv.DictReader(open(wd / "log.csv")))
        logged = [{"epoch": int(float(r["epoch"])), "causal_min_w": float(r["causal_min_w"]),
                   "total": float(r["total"]),
                   "t0_slice_eqw": sum(wq * float(r[f"t0_{e}"]) for wq, e in zip(EQW, Lz.EQUATIONS)),
                   "pde_uniform_eqw": sum(wq * float(r[f"pde_{e}"]) for wq, e in zip(EQW, Lz.EQUATIONS))}
                  for r in rows]
        out.append({"window": k, "t_min": t_lo, "t_max": t_hi, "ckpt_epoch": int(ck["epoch"]),
                    "n_points": int(X.shape[0]),
                    "bin_edges": edges.tolist(), "bin_loss_eqw": [float(v) for v in Lb],
                    "bin_points": [int(v) for v in cnt], "weights": [float(v) for v in wts],
                    "t_first_weight_below_0.01": first_small[0] if first_small else None,
                    "share_of_window_weight_below_0.01": float(np.mean(np.asarray(wts) < 1e-2)),
                    "mean_eqw_residual_draw": float(sq.mean()), "log": logged})
        log(f"[causal] w{k:02d} [{t_lo:g}, {t_hi:g}] ckpt epoch {ck['epoch']}: weights "
            + " ".join(f"{float(v):.2g}" for v in wts) + f"; points per bin {[int(v) for v in cnt]}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("key", help="folder of a marching solver in results/growth")
    ap.add_argument("--fine", action="store_true", help="add bins of 0.3125 time units from t = 15 on")
    ap.add_argument("--causal", action="store_true", help="add the final causal weights of nl05_chain_w5_causal")
    ap.add_argument("--seed", type=int, default=SEEDS[0], help="seed of the points (default: 12345)")
    ap.add_argument("--bins", type=float, nargs=2, metavar=("WIDTH", "T_END"),
                    help="width and end of the bins in time units (default: 2.5 30)")
    ap.add_argument("--draws", type=float, nargs=2, metavar=("T0", "T1"),
                    help="mean over 12 draws of the points in the bins from T0 to T1")
    a = ap.parse_args()
    t_start = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    run = ROOT / "results" / "growth" / a.key
    model = load_chain(run)
    phys = model.cfg.physics
    log(f"[{a.key}] {model.src}; edges {model.edges}")
    width, end = a.bins or (2.5, 30.0)
    end = min(end, model.edges[-1])
    # a first window fitted to the iLES (diagnosis_fit_snapshot.py) is no solution, so its residual is left out
    start = model.edges[1] if (run / "w00" / "seed.json").exists() else 0.0
    res = {"key": a.key, "src": model.src, "edges": model.edges,
           "definition": "ratio = L_PDE / L_f at 4096 uniform points per bin (1024 per fine bin), with normalized "
                         "residuals and without causal or equation weights, L_f = PDE loss of the frozen initial "
                         "state, ratio_layer = the ratio at the points where the network has 0.01 < Y_h < 0.99, "
                         "loss_eqw = L_PDE with the equation weights 1, 1, 1, 1, 5 of the training"}
    name = a.key + (f"_bins{width:g}" if a.bins else "")
    if a.draws:
        name += "_draws"
        start, end = max(a.draws[0], start), min(a.draws[1], end)
        res["draws"] = [{"seed": s, "bins": bins(model, phys, 4096, s, width, start, end)} for s in SEEDS]
        res["mean"] = [{q: float(np.mean([r[q] for r in rows])) for q in ("t0", "t1", "ratio", "ratio_layer")}
                       for rows in zip(*(d["bins"] for d in res["draws"]))]
        for r in res["mean"]:
            log(f"[{a.key}] [{r['t0']:g}, {r['t1']:g}) mean ratio {r['ratio']:.4g}")
    else:
        name += "" if a.seed == SEEDS[0] else f"_s{a.seed}"
        res["seed"] = a.seed
        res["bins"] = bins(model, phys, 4096, a.seed, width, start, end)
        if a.fine:
            log(f"[{a.key}] fine bins")
            res["fine_bins"] = bins(model, phys, 1024, a.seed, 0.3125, max(15.0, start), end)
        if a.causal:
            res["causal"] = causal_check(run, model)
    res["wall_s"] = time.time() - t_start
    (CACHE / f"residual_{name}.json").write_text(json.dumps(res, indent=1, default=float))
    log(f"[{a.key}] done in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
