"""Supervised fit of the network of the marching solver nl05_chain_w20 to the iLES history on 0 < t <= 20.

    python scripts/vortex_rollup/diagnosis_fit_history.py OUT.npz [EPOCHS]        (default: 1500)

As diagnosis_fit_snapshot.py, but with Y_h of the video frames (every 0.5) and Y_h, u, and v of the field dumps at
t = 5, 10, 15, and 20. OUT.npz holds the fitted fields at t = 10, 15, and 20, OUT_model.pt the weights.
diagnosis_measures.py reads results/figures/cache/vortex_rollup_diag/scratch/fitcap_st.npz.
"""
import glob
import os
import re
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ROOT = os.environ.get("RTPINN_DATA") or CODE  # the folder that holds results/
sys.path.insert(0, CODE)
from rtpinn.config import RunCfg  # noqa: E402
from rtpinn.model import RTNet  # noqa: E402
from rtpinn.optim import build_optimizer, build_scheduler  # noqa: E402

CONFIG = os.path.join(ROOT, "results", "growth", "nl05_chain_w20", "config.json")
ILES = os.path.join(ROOT, "results", "pyranda", "RT_2D_N560")
T_EVAL = (10.0, 15.0, 20.0)


def main():
    out = sys.argv[1]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    E = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    cfg = RunCfg.load(CONFIG)
    cfg.physics.t_max = 20.0  # the first window
    ph, tc = cfg.physics, cfg.train
    tc.epochs = E
    dt = torch.float64
    model = RTNet(cfg.model, ph, dtype=dt, seed=tc.seed)
    opt = build_optimizer(model, tc)
    sched = build_scheduler(opt, tc)
    U0 = ph.U0
    frames, ftimes = [], []
    for f in sorted(glob.glob(os.path.join(ILES, "video", "video_t*.npz"))):
        t = float(re.search(r"video_t([0-9.]+)\.npz$", f).group(1).rstrip("."))
        if 0.0 < t <= 20.0 + 1e-9:
            with np.load(f) as z:
                frames.append(np.clip(z["Yh"].astype(np.float64), 0.0, 1.0))
                x, y = z["x"], z["y"]
            ftimes.append(t)
    dumps = []
    for t in (5.0, 10.0, 15.0, 20.0):
        with np.load(os.path.join(ILES, "fields_t%07.3f.npz" % t)) as z:
            dumps.append((t, np.clip(z["Yh"], 0.0, 1.0), z["u"] / U0, z["v"] / U0))
    nx, ny = len(x), len(y)
    N = nx * ny
    X, Yg = np.meshgrid(x, y, indexing="ij")
    XY = np.stack([X.ravel(), Yg.ravel()], 1)
    fband = [np.nonzero((F.ravel() > 0.01) & (F.ravel() < 0.99))[0] for F in frames]
    dband = [np.nonzero((d[1].ravel() > 0.01) & (d[1].ravel() < 0.99))[0] for d in dumps]
    print(f"{len(frames)} Y frames t = {ftimes[0]:g}..{ftimes[-1]:g}, {len(dumps)} u, v dumps", flush=True)
    rng = np.random.default_rng(20261113)
    nY, nD = 6144, 2048  # points per step from the video frames and from the field dumps
    log = []
    t0 = time.time()
    for e in range(E):
        # Y_h at points of the video frames, the second half of them in the iLES layer
        k = rng.integers(0, len(frames), nY)
        idx = np.where(np.arange(nY) < nY // 2, rng.integers(0, N, nY), 0)
        for j in np.unique(k[nY // 2:]):
            sel = np.nonzero(k == j)[0]
            sel = sel[sel >= nY // 2]
            idx[sel] = fband[j][rng.integers(0, fband[j].size, sel.size)]
        tY = np.array(ftimes)[k]
        Yt = np.array([frames[a].ravel()[b] for a, b in zip(k, idx)])
        # Y_h, u, and v at points of the field dumps, the second half of them in the iLES layer
        kd = rng.integers(0, len(dumps), nD)
        idd = np.where(np.arange(nD) < nD // 2, rng.integers(0, N, nD), 0)
        for j in np.unique(kd[nD // 2:]):
            sel = np.nonzero(kd == j)[0]
            sel = sel[sel >= nD // 2]
            idd[sel] = dband[j][rng.integers(0, dband[j].size, sel.size)]
        tD = np.array([dumps[a][0] for a in kd])
        D = np.array([[dumps[a][1].ravel()[b], dumps[a][2].ravel()[b], dumps[a][3].ravel()[b]]
                      for a, b in zip(kd, idd)])
        P = torch.tensor(np.concatenate([np.column_stack([tY, XY[idx]]), np.column_stack([tD, XY[idd]])], 0), dtype=dt)
        opt.zero_grad(set_to_none=True)
        _, u, v, _, Y = model.primitives(P)
        LY = ((Y[:nY, 0] - torch.tensor(Yt, dtype=dt)) ** 2).mean()
        Dt = torch.tensor(D, dtype=dt)
        LD = (((Y[nY:, 0] - Dt[:, 0]) ** 2).mean() + ((u[nY:, 0] / U0 - Dt[:, 1]) ** 2).mean()
              + ((v[nY:, 0] / U0 - Dt[:, 2]) ** 2).mean())
        loss = LY + LD
        loss.backward()
        if tc.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        opt.step()
        if sched:
            sched.step()
        if e % 50 == 0 or e == E - 1:
            row = [e, float(loss), float(LY), float(LD), opt.param_groups[0]["lr"], time.time() - t0]
            log.append(row)
            print("epoch %5d loss %.4e  Y-frames %.3e  dumps %.3e  lr %.2e  %.0f s" % tuple(row), flush=True)
    model.eval()
    res = {k: [] for k in ("Y", "u", "v", "omega")}
    for T in T_EVAL:
        Pg = torch.tensor(np.column_stack([np.full(N, T), XY]), dtype=dt)
        acc = {k: [] for k in res}
        for i in range(0, N, 16384):
            Xi = Pg[i:i + 16384].clone().requires_grad_(True)
            _, u, v, _, Y = model.primitives(Xi)
            du = torch.autograd.grad(u.sum(), Xi, retain_graph=True)[0]
            dv = torch.autograd.grad(v.sum(), Xi)[0]
            acc["Y"].append(Y[:, 0].detach().numpy())
            acc["u"].append(u[:, 0].detach().numpy())
            acc["v"].append(v[:, 0].detach().numpy())
            acc["omega"].append((dv[:, 1] - du[:, 2]).detach().numpy())
        for k in res:
            res[k].append(np.concatenate(acc[k]).reshape(nx, ny).astype(np.float32))
    np.savez_compressed(out, t=np.array(T_EVAL), x=x, y=y, epochs=E, log=np.array(log),
                        log_cols=np.array(["epoch", "loss", "Y_frames", "dumps", "lr", "wall_s"]),
                        **{k: np.stack(v) for k, v in res.items()})
    torch.save(model.state_dict(), os.path.splitext(out)[0] + "_model.pt")
    print("saved", out, "wall %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
