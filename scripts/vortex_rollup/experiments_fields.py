"""Fields of a solver on the N560 grid (784 x 560), with measures of the vortex roll-up (Tables 6 and S2 of the paper).

    python scripts/vortex_rollup/experiments_fields.py KEY [--times T1,T2,...] [--tag TAG]

KEY is a folder in results/growth or results/inverse, or an iLES grid (N560 or N1120). The times are 0, 2.5, ..., 30 by
default, up to the end of the network. experiments_collect.py needs all of them, so other times take a TAG. The measures
go to fields_<KEY>[_TAG].json and the Y_h maps to fields_<KEY>[_TAG].npz in
results/figures/cache/vortex_rollup_experiments.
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

import diagnosis_measures as DM  # noqa: E402
import experiments_measures as M  # noqa: E402
from rtpinn import diagnostics as D  # noqa: E402

TIMES = tuple(np.round(np.arange(0.0, 30.0 + 1e-9, 2.5), 6))
N1120_VALID = 36.5  # last sample of RT_2D_N1120
CHUNK = 16384


def log(msg):
    print(msg, flush=True)


# ---- networks ----
def eval_net(model, x, y, times):
    """Y_h, u, v, omega = v_x - u_y, Y_x, and Y_y [nt, nx, ny] of a network on the grid. The points are in the outer
    loop, so that a window computes its start state only once per chunk."""
    dt = next(model.parameters()).dtype
    Xg, Yg = np.meshgrid(x, y, indexing="ij")
    xy = np.stack([Xg.ravel(), Yg.ravel()], 1)
    n = xy.shape[0]
    out = {k: np.empty((len(times), n)) for k in ("Y", "u", "v", "omega", "Y_x", "Y_y")}
    t0 = time.time()
    for i in range(0, n, CHUNK):
        pts = torch.tensor(xy[i:i + CHUNK], dtype=dt)
        for it, t in enumerate(times):
            X = torch.cat([torch.full((pts.shape[0], 1), float(t), dtype=dt), pts], 1).requires_grad_(True)
            _, u, v, _, Yh = model.primitives(X)
            du = torch.autograd.grad(u.sum(), X, retain_graph=True)[0]
            dv = torch.autograd.grad(v.sum(), X, retain_graph=True)[0]
            dY = torch.autograd.grad(Yh.sum(), X)[0]
            fields = (Yh[:, 0], u[:, 0], v[:, 0], dv[:, 1] - du[:, 2], dY[:, 1], dY[:, 2])
            for k, f in zip(out, fields):
                out[k][it, i:i + pts.shape[0]] = f.detach().double().numpy()
        if i == 0 or (i // CHUNK) % 5 == 4:
            log(f"[eval] chunk {i // CHUNK + 1}/{-(-n // CHUNK)} ({time.time() - t0:.0f} s)")
    shp = (len(times), len(x), len(y))
    return {k: v.reshape(shp) for k, v in out.items()}


# ---- measures ----
def sheet(x, y, Y, om, grad=None):
    """Vortex sheet on the spike stems, with the thickness delta_omega = int omega ds / max |omega| (median over cuts
    normal to Y_h = 1/2), and the shares of |omega| inside and outside the layer."""
    st = DM.strips(x, y, om, Y)
    rows, _, tp = DM.flank_cuts({"x": x, "y": y, "Y": Y, "omega": om}, grad)
    sm = DM.summarize_cuts(rows)
    span = [sm["delta_omega"][q] for q in ("min", "max")]
    return {"delta_omega_over_Delta": sm["delta_omega_over_Delta"], "delta_Y_over_Delta": sm["delta_Y_over_Delta"],
            "fwhm_over_Delta": sm["fwhm_over_Delta"], "gamma_median": sm["gamma"]["median"],
            "omega_pk_median": sm["omega_pk"]["median"], "n_cuts": len(rows),
            "delta_omega_over_Delta_range": [None if v is None else v / DM.DELTA for v in span],
            "abs_omega_location": st["abs_omega_location"],
            "pure_share": st["abs_omega_location"]["pure_beyond_4Delta"],
            "pure_fluid_omega_tau0": st["pure_fluid_omega_tau0"], "net_abs": st["net_abs"],
            "omega_max": st["omega_max"], "signs_alternate": st["signs_alternate"], "tips": tp}


def measures(x, y, Y, om, phys, t, grad=None):
    """{roll: folds and interface length, macro: widths and tips, sheet: vortex sheet} of one field. The sheet is
    measured at t > 0 and only for the single mode, whose bubble and spike axes diagnosis_measures.py holds."""
    m = {"roll": M.vortex_rollup_measures(x, y, Y, phys), "macro": M.macro_from_Y(x, y, Y, phys)}
    if t > 0 and phys.modes == DM.PH.modes and np.any(om != 0):
        m["sheet"] = sheet(x, y, Y, om, grad)
    return m


def errors(F, t):
    """Relative L2 errors of the fields F of a network against the iLES on N560, or None without a field dump."""
    d = DM.iles(560, t)
    if d is None or "u" not in d:
        return None
    return {q: float(np.sqrt(np.sum((F[q] - d[q]) ** 2) / np.sum(d[q] ** 2))) for q in ("Y", "u", "v", "omega")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("key", help="folder in results/growth or results/inverse, or N560 or N1120")
    ap.add_argument("--times", help="comma separated (default: 0, 2.5, ..., 30)")
    ap.add_argument("--tag", help="suffix of the file names")
    a = ap.parse_args()
    key, tag = a.key, f"_{a.tag}" if a.tag else ""
    times = [float(v) for v in a.times.split(",")] if a.times else TIMES
    CACHE.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    res = {"key": key, "grid": "N560 (784 x 560), rtdiag.grid(phys, 560)", "times": {}}
    maps = {}

    def add(t, Y, m):
        res["times"][f"{t:g}"], maps[f"{t:g}"] = m, Y.astype(np.float32)
        r, sh = m["roll"], m.get("sheet", {})
        log(f"[{key}] t = {t:g}: h {m['macro']['h']:.4f} f3 {r['f_fold3']:.4f} f5 {r['f_fold5']:.4f} "
            f"Lc_Y {r['Lc_Y']:.3f} d_om/D {sh.get('delta_omega_over_Delta')} pure {sh.get('pure_share')}")

    if key in ("N560", "N1120"):
        phys, n = DM.PH, int(key[1:])
        x, y = D.grid(phys, 560)
        folder = Path(DM.ILES[n])
        res["src"] = f"results/pyranda/{folder.name}"
        for t in times:
            if n == 1120 and t > N1120_VALID + 1e-9:
                continue
            d = DM.iles(n, t)
            if d is None or (n == 1120 and "u" not in d):
                log(f"[{key}] t = {t:g}: no dump")
                continue
            Y, om = d["Y"], d["omega"]
            if n == 560:
                assert np.allclose(d["x"], x) and np.allclose(d["y"], y)
                m = measures(x, y, Y, om, phys, t)
                video = folder / "video" / ("video_t%07.3f.npz" % t)
                if "u" in d and video.exists():  # check of the float16 video frame
                    with np.load(video) as z:
                        Yv, omv = z["Yh"].astype(float), z["omega"].astype(float)
                    m["video_check"] = {"roll": M.vortex_rollup_measures(x, y, Yv, phys),
                                        "sheet": sheet(x, y, Yv, omv) if t > 0 else None}
            else:
                native = measures(d["x"], d["y"], Y, om, phys, t)
                Y, om = M.regrid(d["x"], d["y"], Y, x, y), M.regrid(d["x"], d["y"], om, x, y)
                m = {**measures(x, y, Y, om, phys, t), "native": native}
            m["src"] = d["src"]
            add(t, Y, m)
    else:
        model, phys, res["src"] = M.load_network(key)
        x, y = D.grid(phys, 560)
        times = [t for t in times if t <= model.phys.t_max + 1e-9]
        edges = getattr(model, "edges", None)  # of a marching solver only
        if edges:
            res["edges"] = edges
        log(f"[{key}] {res['src']}; edges {edges}; t = {times}")
        F = eval_net(model, x, y, times)
        log(f"[{key}] fields done ({time.time() - t_start:.0f} s)")
        for it, t in enumerate(times):
            f = {k: v[it] for k, v in F.items()}
            m = measures(x, y, f["Y"], f["omega"], phys, t, (f["Y_x"], f["Y_y"]))
            if edges:
                m["window"] = int(np.searchsorted(np.asarray(edges[1:-1]), t, side="right"))
            if "sheet" in m and (ROOT / "results" / "inverse" / key).exists():
                m["errors"] = errors(f, t)
            add(t, f["Y"], m)
    res["wall_s"] = time.time() - t_start
    (CACHE / f"fields_{key}{tag}.json").write_text(json.dumps(M.finite(res), indent=1, allow_nan=False))
    np.savez_compressed(CACHE / f"fields_{key}{tag}.npz", x=x, y=y, t=np.array([float(k) for k in maps]),
                        Y=np.stack(list(maps.values())) if maps else np.zeros((0,)))
    log(f"[{key}] done in {time.time() - t_start:.0f} s -> {CACHE / f'fields_{key}{tag}.json'}")


if __name__ == "__main__":
    main()
