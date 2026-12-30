"""Fields and PDE residuals of the first window (t = 0-20) of the marching solver nl05_chain_w20 on the iLES grid.

    python scripts/vortex_rollup/diagnosis_eval.py fields OUT.npz [T1,T2,...]
    python scripts/vortex_rollup/diagnosis_eval.py resid OUT.npz

diagnosis_measures.py reads pinn_w00_fields_n560.npz, pinn_w00_fields_early_n560.npz (times 2.5,5), and
pinn_w00_resid_n560.npz from results/figures/cache/vortex_rollup_diag/scratch.
"""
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
from rtpinn import diagnostics as D  # noqa: E402
from rtpinn.chain import load_window  # noqa: E402
from rtpinn.losses import _FrozenState  # noqa: E402

W00 = os.path.join(ROOT, "results", "growth", "nl05_chain_w20", "w00")
T_FIELDS = (10.0, 12.5, 15.0, 17.5, 20.0)
T_RESID = (12.5, 15.0, 17.5)
EQS = ("mass", "species", "mom_x", "mom_y", "energy")


def grid_points(x, y, t, dtype):
    X, Yg = np.meshgrid(x, y, indexing="ij")
    return torch.tensor(np.stack([np.full(X.size, t), X.ravel(), Yg.ravel()], 1), dtype=dtype)


def fields(model, x, y, out):
    """Save u, v, Y_h, omega = v_x - u_y, and grad Y_h at T_FIELDS."""
    dt = next(model.parameters()).dtype
    res = {k: [] for k in ("u", "v", "Y", "omega", "Y_x", "Y_y")}
    for t in T_FIELDS:
        t0 = time.time()
        f = D.evaluate_fields(model, [t], x, y, batch=16384)
        for k in ("u", "v", "Y"):
            res[k].append(f[k][0].astype(np.float32))
        P = grid_points(x, y, t, dt)
        om, yx, yy = [], [], []
        for i in range(0, P.shape[0], 16384):
            Xi = P[i:i + 16384].clone().requires_grad_(True)
            _, u, v, _, Y = model.primitives(Xi)
            du = torch.autograd.grad(u.sum(), Xi, retain_graph=True)[0]
            dv = torch.autograd.grad(v.sum(), Xi, retain_graph=True)[0]
            dY = torch.autograd.grad(Y.sum(), Xi)[0]
            om.append((dv[:, 1] - du[:, 2]).detach().numpy())
            yx.append(dY[:, 1].detach().numpy())
            yy.append(dY[:, 2].detach().numpy())
        shp = (len(x), len(y))
        res["omega"].append(np.concatenate(om).reshape(shp).astype(np.float32))
        res["Y_x"].append(np.concatenate(yx).reshape(shp).astype(np.float32))
        res["Y_y"].append(np.concatenate(yy).reshape(shp).astype(np.float32))
        print(f"fields t = {t:g}: {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(out, t=np.array(T_FIELDS), x=x, y=y, **{k: np.stack(v) for k, v in res.items()})


def residuals(model, ph, x, y, out):
    """Save the normalized PDE residuals at T_RESID, of the network and of the initial state held fixed in time."""
    dt = next(model.parameters()).dtype
    s = ph.residual_scales()
    frozen = _FrozenState(ph)
    res = {k: [] for k in EQS}
    fro = {k: [] for k in EQS}
    for t in T_RESID:
        t0 = time.time()
        P = grid_points(x, y, t, dt)
        acc = {k: [] for k in EQS}
        accf = {k: [] for k in EQS}
        for i in range(0, P.shape[0], 8192):
            Xi = P[i:i + 8192].clone().requires_grad_(True)
            r = ph.residuals(Xi, model.primitives(Xi))
            for k in EQS:
                acc[k].append((r[k].detach()[:, 0] / s[k]).numpy())
            if t == T_RESID[0]:  # the fixed state has the same residuals at every t
                Xf = P[i:i + 8192].clone().requires_grad_(True)
                rf = ph.residuals(Xf, frozen.primitives(Xf))
                for k in EQS:
                    accf[k].append((rf[k].detach()[:, 0] / s[k]).numpy())
        shp = (len(x), len(y))
        for k in EQS:
            res[k].append(np.concatenate(acc[k]).reshape(shp).astype(np.float32))
            if t == T_RESID[0]:
                fro[k] = np.concatenate(accf[k]).reshape(shp).astype(np.float32)
        print(f"residuals t = {t:g}: {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(out, t=np.array(T_RESID), x=x, y=y, **{k: np.stack(v) for k, v in res.items()},
                        **{"frozen_" + k: v for k, v in fro.items()})


def main():
    global T_FIELDS
    what, out = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    if len(sys.argv) > 3:  # times of 'fields', T_FIELDS by default
        T_FIELDS = tuple(float(v) for v in sys.argv[3].split(","))
    cfg, model, src = load_window(W00)
    ph = cfg.physics
    x, y = D.grid(ph, 560)
    print(f"w00 {src}: t in [{ph.t_min:g}, {ph.t_max:g}], grid {len(x)} x {len(y)}", flush=True)
    if what == "fields":
        fields(model, x, y, out)
    elif what == "resid":
        residuals(model, ph, x, y, out)
    else:
        raise SystemExit(f"unknown {what!r}")


if __name__ == "__main__":
    main()
