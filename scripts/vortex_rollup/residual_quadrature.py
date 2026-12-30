"""PDE loss of a solver over a fine grid, relative to that of the frozen initial state (Tables 6 and S2 of the paper).

    python scripts/vortex_rollup/residual_quadrature.py NAME [--steps N]

NAME is an inverse network in results/inverse or a marching solver in results/growth. Where the caps curl, a small share
of the points carries most of the residual of a network that holds them, and a few thousand random points can miss it.
The results go to residual_quadrature_<NAME>.json in results/figures/cache/vortex_rollup_experiments.
"""
import argparse
import json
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

import experiments_measures as M  # noqa: E402
from rtpinn import losses as Lz  # noqa: E402
from rtpinn.diagnostics import FrozenModel  # noqa: E402

BINS = ((0.0, 5.0), (5.0, 10.0), (10.0, 15.0), (15.0, 17.5), (17.5, 20.0))
NX, NY = 784, 560  # cells of the grid
LAYER = 1e-4  # all points with LAYER < Y_h < 1 - LAYER count
OUTSIDE = 16  # and one in OUTSIDE of the others
DEFINITION = ("ratio = L_PDE / L_f, with normalized residuals and L_f = PDE loss of the frozen initial state, series = "
              "ratio at the midpoints of equal time steps, share_top_0.1_percent = part of L_PDE from the 0.1 % of the "
              "points with the largest residual")


def points(phys, t, rng, dtype):
    """Points (t, x, y), one at a random place in every cell of the grid."""
    i, j = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    u = rng.random((2, NX, NY))
    x, y = (i + u[0]) * phys.Lx / NX, (j + u[1]) * phys.Ly / NY
    return torch.tensor(np.stack([np.full(x.size, t), x.ravel(), y.ravel()], 1), dtype=dtype)


def squared(model, phys, X):
    """Sum of the squared normalized residuals at every point of X."""
    return torch.cat([Lz.squared_residual(Lz.pde_residuals(model, phys, Xb, True)[1]).detach()[:, 0]
                      for Xb in X.split(2048)]).numpy()


def integrate(model, phys, q, steps):
    """L_PDE at the midpoints of the time steps of bin q, and the part from the 0.1 % of the points with the largest
    residual."""
    (t0, t1), rng = BINS[q], np.random.default_rng([0, q])
    series, layer = [], []
    for k in range(steps):
        X = points(phys, t0 + (t1 - t0) * (k + 0.5) / steps, rng, next(model.parameters()).dtype)
        with torch.no_grad():
            Y = torch.cat([model.mass_fraction(Xb)[:, 0] for Xb in X.split(16384)]).numpy()
        inside = (Y > LAYER) & (Y < 1 - LAYER)
        others = np.flatnonzero(~inside)
        others = rng.choice(others, max(1, others.size // OUTSIDE), replace=False)
        layer.append(squared(model, phys, X[np.flatnonzero(inside)]))
        share = inside.mean()
        series.append(share * layer[-1].mean() + (1 - share) * squared(model, phys, X[others]).mean())
    n = NX * NY * steps
    top = np.sort(np.concatenate(layer))[::-1][:int(1e-3 * n)]
    return np.array(series), top.sum() / (np.mean(series) * n)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", help="folder in results/inverse or results/growth")
    ap.add_argument("--steps", type=int, default=16,
                    help="time steps per bin from t = 15 on, four times those of the earlier bins (default: 16)")
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    model, phys, src = M.load_network(a.name)
    X = points(phys, 0.0, np.random.default_rng([0, 999]), torch.float64)
    Lf = float(squared(FrozenModel(phys), phys, X).mean())
    res = {"key": a.name, "src": src, "definition": DEFINITION, "L_f": Lf, "steps": a.steps, "bins": []}
    # a first window fitted to the iLES (diagnosis_fit_snapshot.py) is no solution, so its residual is left out
    start = model.edges[1] if (ROOT / "results" / "growth" / a.name / "w00" / "seed.json").exists() else 0.0
    for q, (t0, t1) in enumerate(BINS):
        if t0 < start or t1 > model.phys.t_max:
            continue
        t_start = time.time()
        series, top = integrate(model, phys, q, a.steps if t0 >= 15.0 else max(1, a.steps // 4))
        res["bins"].append({"t0": t0, "t1": t1, "ratio": float(series.mean() / Lf), "share_top_0.1_percent": float(top),
                            "series": (series / Lf).tolist()})
        (CACHE / f"residual_quadrature_{a.name}.json").write_text(json.dumps(res, indent=1))
        print(f"[{a.name}] [{t0:g}, {t1:g}) ratio {series.mean() / Lf:.4g}, share of the top 0.1 % {top:.2f} "
              f"({time.time() - t_start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
