"""Supervised fit of the network of the marching solver nl05_chain_w20 to a rolled-up iLES snapshot.

    python scripts/vortex_rollup/diagnosis_fit_snapshot.py OUT.npz [T] [EPOCHS]        (default: 20 1500)
    python scripts/vortex_rollup/diagnosis_fit_snapshot.py DIR [T] [EPOCHS] --windows 0,T,...

The fit shows whether the network can represent the vortex roll-up. The untrained network of the first window is fitted
to Y_h, u, and v at time T with the optimizer settings of that window. OUT.npz holds the fitted fields, OUT_model.pt the
weights. diagnosis_measures.py reads results/figures/cache/vortex_rollup_diag/scratch/fitcap_t20.npz.
--windows adds the pressure and the temperature to the fit and makes the network the first window of a new marching
solver DIR, as for nl05_chain_iles_seeded_t15. python -m rtpinn chain goes on from it with the settings of
nl05_chain_w20, the same edges, and EPOCHS epochs per window.
"""
import argparse
import csv
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ROOT = os.environ.get("RTPINN_DATA") or CODE  # the folder that holds results/
sys.path.insert(0, CODE)
from rtpinn.chain import parse_windows  # noqa: E402
from rtpinn.config import RunCfg  # noqa: E402
from rtpinn.model import RTNet  # noqa: E402
from rtpinn.optim import build_optimizer, build_scheduler  # noqa: E402

CONFIG = os.path.join(ROOT, "results", "growth", "nl05_chain_w20", "config.json")
ILES = os.path.join(ROOT, "results", "pyranda", "RT_2D_N560")
FIELDS = ("Y", "u", "v", "lnp", "lnT")


def fit(cfg, T, n):
    """Fit the untrained network of cfg to the first n of FIELDS in the iLES at time T. Returns the network, the grid
    x and y, its points [N, 3], and the log with the columns epoch, loss, the loss of each field, lr, and wall time."""
    ph, tc = cfg.physics, cfg.train
    dt = torch.float64
    model = RTNet(cfg.model, ph, dtype=dt, seed=tc.seed)
    opt = build_optimizer(model, tc)
    sched = build_scheduler(opt, tc)
    with np.load(os.path.join(ILES, "fields_t%07.3f.npz" % T)) as z:
        assert abs(float(z["t"]) - T) < 1e-9
        x, y = z["x"], z["y"]
        Yt, ut, vt, pt, Tt = (z[k].ravel() for k in ("Yh", "u", "v", "p", "T"))
    X, Yg = np.meshgrid(x, y, indexing="ij")
    P = torch.tensor(np.stack([np.full(X.size, T), X.ravel(), Yg.ravel()], 1), dtype=dt)
    U0 = ph.U0
    s = 2.0 * U0 ** 2 / ph.p_ref  # scale of ln p and ln T: rho_c U0^2 / p_ref with the mean density rho_c = 2
    tgt = torch.tensor(np.stack([np.clip(Yt, 0.0, 1.0), ut / U0, vt / U0, np.log(pt), np.log(Tt)], 1), dtype=dt)
    band = np.nonzero((Yt > 0.01) & (Yt < 0.99))[0]
    N, nb = X.size, 8192
    rng = np.random.default_rng(20261112)
    log = []
    t0 = time.time()
    for e in range(tc.epochs):
        # half of the points uniform over the grid, half in the iLES layer
        idx = np.concatenate([rng.integers(0, N, nb // 2), band[rng.integers(0, band.size, nb // 2)]])
        Xb, Tb = P[idx], tgt[idx]
        opt.zero_grad(set_to_none=True)
        rho, u, v, p, Y = model.primitives(Xb)
        lnT = torch.log(p / (ph.mixture(Y)[0] * rho))
        parts = [((Y[:, 0] - Tb[:, 0]) ** 2).mean(), ((u[:, 0] / U0 - Tb[:, 1]) ** 2).mean(),
                 ((v[:, 0] / U0 - Tb[:, 2]) ** 2).mean(), (((torch.log(p[:, 0]) - Tb[:, 3]) / s) ** 2).mean(),
                 (((lnT[:, 0] - Tb[:, 4]) / s) ** 2).mean()][:n]
        loss = sum(parts)
        loss.backward()
        if tc.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        opt.step()
        if sched:
            sched.step()
        if e % 50 == 0 or e == tc.epochs - 1:
            row = [e, float(loss)] + [float(q) for q in parts] + [opt.param_groups[0]["lr"], time.time() - t0]
            log.append(row)
            print("epoch %5d loss %.4e  " % tuple(row[:2]) + " ".join("%s %.3e" % q for q in zip(FIELDS, row[2:-2]))
                  + "  lr %.2e  %.0f s" % tuple(row[-2:]), flush=True)
    return model.eval(), x, y, P, log


def save_fields(out, cfg, T):
    """Fit to Y_h, u, and v, with the fitted fields on the whole grid."""
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    t0 = time.time()
    model, x, y, P, log = fit(cfg, T, 3)
    res = {k: [] for k in ("Y", "u", "v", "omega")}
    for i in range(0, len(P), 16384):
        Xi = P[i:i + 16384].clone().requires_grad_(True)
        _, u, v, _, Y = model.primitives(Xi)
        du = torch.autograd.grad(u.sum(), Xi, retain_graph=True)[0]
        dv = torch.autograd.grad(v.sum(), Xi)[0]
        res["Y"].append(Y[:, 0].detach().numpy())
        res["u"].append(u[:, 0].detach().numpy())
        res["v"].append(v[:, 0].detach().numpy())
        res["omega"].append((dv[:, 1] - du[:, 2]).detach().numpy())
    np.savez_compressed(out, t=T, x=x, y=y, epochs=cfg.train.epochs, log=np.array(log),
                        log_cols=np.array(["epoch", "loss", "Y", "u", "v", "lr", "wall_s"]),
                        **{k: np.concatenate(v).reshape(len(x), len(y)).astype(np.float32) for k, v in res.items()})
    torch.save(model.state_dict(), os.path.splitext(out)[0] + "_model.pt")
    print("saved", out, "wall %.0f s" % (time.time() - t0), flush=True)


def save_window(out, cfg, edges):
    """Fit to all five fields, saved as the first window of a new marching solver with these window edges."""
    w = os.path.join(out, "w00")
    if os.path.exists(w):
        raise SystemExit(f"{w} exists")
    cfg.name = os.path.basename(os.path.abspath(out)) + "_w00"
    cfg.physics.t_max = edges[1]
    model, _, _, _, log = fit(cfg, edges[1], 5)
    os.makedirs(w)
    torch.save(model.state_dict(), os.path.join(w, "model_final.pt"))
    cfg.save(os.path.join(w, "config.json"))
    with open(os.path.join(w, "log.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["epoch", "total", *FIELDS, "lr", "wall_s"], *log])
    summary = {"name": cfg.name, "epochs": cfg.train.epochs, "lbfgs_iters": 0, "wall_s": log[-1][-1],
               "n_params": model.n_params(), "final": {"total": log[-1][1]}}
    # seed.json marks the window as a fit (for benchmarks/nn_counts.py, experiments_residual.py, residual_quadrature.py)
    for name, d in (("w00/summary.json", summary), ("w00/seed.json", {"iles": os.path.basename(ILES), "t": edges[1]}),
                    ("chain.json", {"windows": edges})):
        with open(os.path.join(out, name), "w") as f:
            json.dump(d, f, indent=2)
    print("saved", w, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", help="OUT.npz for the fitted fields, or the folder of a new marching solver")
    ap.add_argument("t", type=float, nargs="?", help="time of the snapshot (default: 20, or the first edge after 0)")
    ap.add_argument("epochs", type=int, nargs="?", default=1500, help="default: 1500")
    ap.add_argument("--windows", type=parse_windows, help="window edges of the new marching solver, 0,T,...")
    a = ap.parse_args()
    if a.windows and a.t not in (None, a.windows[1]):
        ap.error("T must be the first edge after 0")
    cfg = RunCfg.load(CONFIG)
    cfg.physics.t_max = 20.0  # the first window
    cfg.train.epochs = a.epochs
    if a.windows:
        save_window(a.out, cfg, a.windows)
    else:
        save_fields(a.out, cfg, 20.0 if a.t is None else a.t)


if __name__ == "__main__":
    main()
