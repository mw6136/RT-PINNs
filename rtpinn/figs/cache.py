"""Evaluations of the trained networks that the figures read, kept in results/figures/cache/ or results/bayesopt/.

    python -m rtpinn.figs.cache                                     state of every cache
    python -m rtpinn.figs.cache (--all | --only NAME ...) [--redo]  fill the missing and stale caches

A cache is stale if a file of the networks is newer, or if the version or the settings differ. The functions that fill
one take redo=True to compute it again and dry=True to return only the state, 'fresh', 'stale', or 'missing'.
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__":  # numpy reads these variables when it is imported
    _thr = "2"
    for _i, _a in enumerate(sys.argv):
        if _a == "--threads" and _i + 1 < len(sys.argv):
            _thr = sys.argv[_i + 1]
        elif _a.startswith("--threads="):
            _thr = _a.split("=", 1)[1]
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_k] = _thr

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from . import arms as A  # noqa: E402
from . import common as C  # noqa: E402

CACHE_VERSION = 1  # with another number, every stored cache is stale
BO_DIR = C.RESULTS / "bayesopt" / "linear_enhanced_local_growth"  # Bayesian search over the network size
# t = 0 and the observation times of the inverse problems with a twin [solver units]
SNAPSHOT_TIMES = {"lin05_hard": [0.0, 3.0, 6.0, 9.0, 12.0], "hard": [0.0, 5.0, 10.0, 15.0, 20.0],
                  "mm_chain": [0.0, 2.5, 5.0, 7.5, 10.0]}
# trainings with the full budget in results/growth, of width x depth 128 x 8, 128 x 4, and 96 x 5
BO_RUNS = ("lin05_hardp0", "lin05_hardp0_w128d4", "lin05_hardp0_w96d5")


# ---- helpers ----
_GP = None


def growth_probe():
    """The module scripts/growth_probe.py, which loads the networks and computes the growth score."""
    global _GP
    if _GP is None:
        spec = importlib.util.spec_from_file_location("growth_probe", C.CODE / "scripts" / "growth_probe.py")
        _GP = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_GP)
    return _GP


def _rel(p):
    """Path relative to common.ROOT, if it lies there."""
    try:
        return Path(p).resolve().relative_to(C.ROOT).as_posix()
    except ValueError:
        return str(p)


def source_files(rd, extra=()):
    """Existing files that a cache of the network or chain in the folder rd depends on: the configuration, the weights,
    for a single network also the evaluation, and `extra`."""
    rd = C.run_path(rd)
    files = [rd / "config.json"]
    edges = C.chain_edges(rd)
    if edges is not None:
        files.append(rd / "chain.json")
        for k in range(len(edges) - 1):
            w = rd / f"w{k:02d}"
            files.append(w / "model_final.pt" if (w / "model_final.pt").exists() else w / "ckpt.pt")
    else:
        files.append(rd / "model_final.pt" if (rd / "model_final.pt").exists() else rd / "ckpt.pt")
        files += [rd / "eval.json", rd / "eval.npz"]
    return [f for f in files + [Path(e) for e in extra] if f.exists()]


def _status(out, sources, params=None):
    """'missing', 'stale' (older than a source, or of another version or other settings), or 'fresh'."""
    out = Path(out)
    if not out.exists():
        return "missing"
    try:
        if out.suffix == ".json":
            meta = json.loads(out.read_text())
        else:
            with np.load(out, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    except Exception:
        return "stale"
    if meta.get("version") != CACHE_VERSION:
        return "stale"
    if params and any(meta.get("params", {}).get(k) != v for k, v in params.items()):
        return "stale"
    newest = max((s.stat().st_mtime for s in sources), default=0.0)
    return "fresh" if out.stat().st_mtime >= newest else "stale"


def _write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)
    return path


def _meta(kind, params, **kw):
    """Header of a cache file. Other params make the file stale."""
    return {"version": CACHE_VERSION, "kind": kind, "params": params,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}


def _plain(o):
    return growth_probe()._plain(o)


# ---- metrics of the ablation ----
def _imposed(cfg):
    """Wall conditions that a training imposes. The hard initial condition holds u = 0 by construction and has no
    boundary loss."""
    tr, soft = cfg.train, cfg.model.ansatz == "soft"
    if tr.weighting == "fixed":
        w_bc = float(tr.w_stage1[2])
    elif tr.weighting == "two_stage":
        w_bc = min(float(tr.w_stage1[2]), float(tr.w_stage2[2]))
    else:
        w_bc = 1.0
    return {"u_wall": True, "v_wall": bool(soft and w_bc > 0 and cfg.physics.wall_bc == "noslip"),
            "Y_wall": bool(soft and w_bc > 0), "u_exact": not soft}


def common_window_metrics(rd, t_end: float = 20.0, n: int = 8192, n_bc_times: int = 41, n_pts: int = 140, redo=False,
                          dry=False, log=print):
    """Errors and growth of a solver on [0, t_end], stored in metrics_t<t_end>.json: ic and bc (errors of the initial
    and boundary conditions), imposed (wall conditions), llf (PDE loss over that of the frozen initial state), and
    growth (amplitude of the dominant mode at t_end over the nominal a_0, and over the network's a(0) as ratio_own)."""
    rd = C.run_path(rd)
    out = C.CACHE / rd.name / f"metrics_t{t_end:g}.json"
    params = {"t_end": float(t_end), "n": int(n), "n_bc_times": int(n_bc_times), "n_pts": int(n_pts)}
    st = _status(out, source_files(rd), params)
    if dry:
        return st
    if st == "fresh" and not redo:
        return json.loads(out.read_text())
    from .. import diagnostics as D
    t0 = time.time()
    d, info = C.load_eval(rd)
    cfg, model, src = growth_probe().load(rd)
    phys = cfg.physics
    x, y = D.grid(phys, n_pts)
    times = np.linspace(0.0, float(t_end), int(n_bc_times))
    bc = D.boundary_errors(model, phys, times, y, x=x)
    bc["Y_wall"] = 0.5 * (bc["Y_bottom"] + bc["Y_top"])
    llf = D.quarter_losses(model, phys, n=int(n), parts=1, t_max=float(t_end))[0]
    m, a0 = max(((int(mm[0]), abs(float(mm[1]))) for mm in phys.modes), key=lambda v: v[1])
    tt = np.asarray(d["t"], float)
    i = int(np.argmin(np.abs(tt - t_end)))
    amp = np.asarray(d["mode_amp"], float)[:, m]
    a_t = float(amp[i]) if abs(tt[i] - t_end) <= 1e-6 else float(np.interp(t_end, tt, amp))
    growth = {"mode": m, "a0": a0, "a_t": a_t, "a_own0": float(amp[0]), "ratio": a_t / a0,
              "ratio_own": a_t / float(amp[0]) if amp[0] > 0 else float("nan")}
    data = _meta("metrics", params, run=rd.name, path=_rel(rd), src=src, ic=(info or {}).get("ic_errors"),
                 bc=bc, bc_times=[0.0, float(t_end), int(n_bc_times)], imposed=_imposed(cfg), llf=llf, growth=growth,
                 ansatz=cfg.model.ansatz, wall_bc=phys.wall_bc, weighting=cfg.train.weighting,
                 dtype=cfg.train.dtype, wall_s=time.time() - t0)
    _write_json(out, data)
    log(f"[cache] {_rel(out)} ({data['wall_s']:.0f} s)")
    return data


# ---- validation of the size search ----
def save_bo_validation(redo=False, dry=False, log=print):
    """Growth score J of the trainings in BO_RUNS, stored in validation.json beside the history of the search: J at
    t = 3, 6, and 9 as in the search, and J_20min of the trial with the same size."""
    out = BO_DIR / "validation.json"
    params = {"n": 70, "times": [3.0, 6.0, 9.0], "score_times": [3.0, 6.0, 9.0]}
    sources = [f for r in BO_RUNS for f in source_files(C.RESULTS / "growth" / r)]
    st = _status(out, sources, params)
    if dry:
        return st
    if st == "fresh" and not redo:
        return json.loads(out.read_text())
    hist = json.loads((BO_DIR / "history.json").read_text())["history"] if (BO_DIR / "history.json").exists() else []
    rows = []
    for name in BO_RUNS:
        rd = C.RESULTS / "growth" / name
        cfg = C.load_config(rd)
        o = growth_probe().probe(rd, n=70, times=[3.0, 6.0, 9.0], score_times=[3.0, 6.0, 9.0], accel=False)
        s = o["score"]
        j20 = [h["value"] for h in hist if h.get("width") == cfg.model.width and h.get("depth") == cfg.model.depth
               and not h.get("failed")]
        rows.append({"run": name, "path": _rel(rd), "width": int(cfg.model.width), "depth": int(cfg.model.depth),
                     "J": float(s["score"]), "growth_rms": float(s["growth_rms"]), "drift": float(s["drift"]),
                     "J_20min": float(j20[0]) if j20 else None,
                     "src": o["src"], "modes": _plain(s["modes"])})
    data = _meta("bo_validation", params, description="Growth score J at the full training budget (t <= 12), "
                 "growth_probe on the n = 70 grid at t = 3, 6, 9 (the BO trials' score times); J_20min: the BO trial "
                 "of the same width and depth (20-minute budget, t_max = 9, scored at 3, 6, 9)",
                 argv="python scripts/growth_probe.py <run> --n 70 --times 3,6,9 --score-times 3,6,9 --threads 2",
                 runs=rows)
    _write_json(out, data)
    log(f"[cache] {_rel(out)}")
    return data


# ---- snapshots ----
_FIELD_KEYS = ("rho", "u", "v", "p", "Y")


def pinn_snapshots_at(rd, times, n_pts: int = 140, redo=False, dry=False, log=print):
    """Fields of a network or chain at the given times on the iLES grid with N_pts = n_pts, as {t_s, x, y, rho_s, u_s,
    v_s, p_s, Y_s} with fields [nt, nx, ny]. New times are added to those in snapshots_n<n_pts>.npz."""
    rd = C.run_path(rd)
    out = C.CACHE / rd.name / f"snapshots_n{int(n_pts)}.npz"
    want = [round(float(t), 6) for t in times]
    sources = source_files(rd)
    st = _status(out, sources, {"n_pts": int(n_pts)})
    if st == "fresh" and not redo:
        with np.load(out) as z:
            ts = [round(float(t), 6) for t in z["t_s"]]
            have = {t: i for i, t in enumerate(ts)}
            missing = [t for t in want if t not in have]
            if dry:
                return "fresh" if not missing else "stale"
            if not missing:
                return _snap_subset({k: z[k] for k in z.files}, have, want)
            old = {k: z[k] for k in z.files}
    else:
        if dry:
            return st
        old, missing = None, sorted(set(want))
    from .. import diagnostics as D
    t0 = time.time()
    cfg, model, src = growth_probe().load(rd)
    x, y = D.grid(cfg.physics, int(n_pts))
    f = D.evaluate_fields(model, missing, x, y)
    tnew = list(missing)
    arrs = {k + "_s": f[k].astype(np.float32) for k in _FIELD_KEYS}
    if old is not None:
        tnew = [float(t) for t in old["t_s"]] + tnew
        arrs = {k: np.concatenate([old[k], arrs[k]], 0) for k in arrs}
    order = np.argsort(tnew)
    t_s = np.asarray(tnew, float)[order]
    arrs = {k: v[order] for k, v in arrs.items()}
    meta = _meta("snapshots", {"n_pts": int(n_pts)}, run=rd.name, path=_rel(rd), src=src)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + "_tmp.npz")
    np.savez_compressed(tmp, t_s=t_s, x=x, y=y, meta=np.array(json.dumps(meta)), **arrs)
    os.replace(tmp, out)
    log(f"[cache] {_rel(out)} ({time.time() - t0:.0f} s)")
    with np.load(out) as z:
        have = {round(float(t), 6): i for i, t in enumerate(z["t_s"])}
        return _snap_subset({k: z[k] for k in z.files}, have, want)


def _snap_subset(z, have, want):
    idx = [have[t] for t in want]
    out = {"t_s": np.asarray(want, float), "x": z["x"], "y": z["y"]}
    out.update({k + "_s": z[k + "_s"][idx] for k in _FIELD_KEYS})
    return out


# ---- bubble and spike tips ----
# half height of the band searched around a tip of eval.npz [cells of the eval.npz grid]
TIPS_MARGIN = 2.0
# steps by which the band may grow before the whole columns are searched
TIPS_MAX_GROW = 12
# solvers of the growth figures (names in common.RUNS), with tips over their whole time range
TIPS_GROWTH = ("baseline", "soft", "hard", "chain")
# end of the time range of the ablation [solver units]
TIPS_ABLATION_T = 20.0


def _eval_Y(model, t, xs, ys, batch: int = 65536):
    """Y_h [nx, ny] of a network or chain at time t on the grid xs x ys."""
    import torch
    p0 = next(model.parameters())
    X, Yg = np.meshgrid(np.asarray(xs, float), np.asarray(ys, float), indexing="ij")
    pts = np.stack([np.full(X.size, float(t)), X.ravel(), Yg.ravel()], 1)
    out = np.empty(X.size)
    with torch.no_grad():
        for i in range(0, X.size, batch):
            q = model.primitives(torch.tensor(pts[i:i + batch], dtype=p0.dtype, device=p0.device))
            out[i:i + batch] = q[4].reshape(-1).double().cpu().numpy()
    return out.reshape(X.shape)


def _band_tip(model, phys, t, x_start, top, xf, yf, margin, grow: int = TIPS_MAX_GROW):
    """Highest (top=True, bubble tip) or lowest (spike tip) crossing of V_h = 1/2 over the columns yf at time t, on
    the nodes xf within +-margin of x_start. A band that misses the tip grows by margin toward it, after `grow`
    steps to the whole columns. Returns {x, y, width (V_h = 0.1 to 0.9 in the column of the tip), nodes, grown}."""
    from .. import rtdiag as R
    dx = float(xf[1] - xf[0])
    lo, hi = float(x_start) - margin, float(x_start) + margin
    k = 0
    while True:
        if k > grow:
            lo, hi = float(xf[0]), float(xf[-1])
        i0 = max(0, int(math.floor((lo - float(xf[0])) / dx + 1e-9)))
        i1 = min(xf.size - 1, int(math.ceil((hi - float(xf[0])) / dx - 1e-9)))
        xb = xf[i0:i1 + 1]
        V = R.vol_frac(_eval_Y(model, t, xb, yf), phys)
        xmax, xmin = R._contour_extremes(xb, V, 0.5)
        val = xmax if top else xmin
        found = math.isfinite(val)
        # a bubble tip lies above a band with light fluid at the upper edge, and below a band of heavy fluid only
        # (light and heavy, above and below swapped for a spike tip)
        if top:
            up = i1 < xf.size - 1 and bool(np.any(V[-1] < 0.5))
            down = i0 > 0 and not found and not up
        else:
            down = i0 > 0 and bool(np.any(V[0] > 0.5))
            up = i1 < xf.size - 1 and not found and not down
        if not (up or down) or (i0 == 0 and i1 == xf.size - 1):
            break
        hi += margin if up else 0.0
        lo -= margin if down else 0.0
        k += 1
    out = {"x": float(val), "y": math.nan, "width": math.nan, "nodes": int(xb.size), "grown": int(k)}
    if found:
        xc = R._crossings(xb, V)  # to find the column of the tip
        col = np.where(np.isfinite(xc), xc, -np.inf if top else np.inf)
        j = int(np.argmax(col.max(0)) if top else np.argmin(col.min(0)))
        out["y"] = float(yf[j])
        edge = []
        for lev in (0.1, 0.9):  # crossings on the side of the tip
            c = R._crossings(xb, V[:, j:j + 1], lev)
            if not np.isfinite(c).any():
                edge.append(math.nan)
            else:
                edge.append(float(np.nanmax(c) if top else np.nanmin(c)))
        out["width"] = abs(edge[1] - edge[0])
    return out


def _tips_valid(out, rd, ev, params):
    """({t: row}, arrays) of a tips file, or ({}, None) if it is stale or its copy of the tips in eval.npz differs."""
    if not out.exists():
        return {}, None
    try:
        with np.load(out, allow_pickle=False) as z:
            arr = {k: np.asarray(z[k]) for k in z.files}
        meta = json.loads(str(arr.pop("meta")))
    except Exception:
        return {}, None
    rd = C.run_path(rd)
    if (meta.get("version") != CACHE_VERSION or meta.get("tips_version") != C.TIPS_VERSION
            or meta.get("params") != params):
        return {}, None
    newest = max((s.stat().st_mtime for s in source_files(rd, extra=[rd / "eval.npz"])), default=0.0)
    if out.stat().st_mtime < newest:
        return {}, None
    te = np.asarray(ev["t"], float)
    have = {}
    for i, t in enumerate(np.asarray(arr["t"], float)):
        j = int(np.argmin(np.abs(te - t)))
        if (abs(te[j] - t) > 1e-9 or not np.array_equal(ev["a_b"][j], arr["a_b_eval"][i], equal_nan=True)
                or not np.array_equal(ev["a_s"][j], arr["a_s_eval"][i], equal_nan=True)):
            return {}, None
        have[round(float(t), 6)] = i
    return have, arr


# arrays of a tips file: tips, their columns, interface widths there, nodes and growth steps of the search bands, and
# the tips of eval.npz
TIP_KEYS = ("a_b", "a_s", "y_b", "y_s", "width_b", "width_s", "nodes_b", "nodes_s", "grown_b", "grown_s",
            "a_b_eval", "a_s_eval")


def save_tips(rd, t_max=None, redo=False, dry=False, log=print):
    """Tips a_b and a_s of a network or chain at the times of eval.npz up to t_max, stored in common.TIPS_FILE. They
    are measured on the grid with N_pts = common.TIPS_N because the interface of a network can be thinner than a cell
    of the grid of eval.npz. Only the times that the file lacks are evaluated."""
    from .. import rtdiag as R
    rd = C.run_path(rd)
    out = C.CACHE / rd.name / C.TIPS_FILE
    params = {"n_pts": C.TIPS_N, "margin": TIPS_MARGIN}
    with np.load(rd / "eval.npz") as z:
        ev = {k: np.asarray(z[k], float) for k in ("t", "x", "a_b", "a_s")}
    te = ev["t"]
    times = te[te <= (te[-1] if t_max is None else float(t_max)) + 1e-9]
    have, arr = _tips_valid(out, rd, ev, params)
    pending = [float(t) for t in times if round(float(t), 6) not in have]
    if dry:
        return "fresh" if not pending else ("missing" if not out.exists() else "stale")
    missing = [float(t) for t in times] if redo else pending
    if not missing:
        return
    t0 = time.time()
    cfg, model, src = growth_probe().load(rd)
    phys = cfg.physics
    xf, yf = R.grid(phys, C.TIPS_N)
    x0 = 0.5 * phys.Lx
    band = TIPS_MARGIN * float(ev["x"][1] - ev["x"][0])
    rows = {}
    for n, t in enumerate(missing):
        j = int(np.argmin(np.abs(te - t)))
        r = {"a_b_eval": ev["a_b"][j], "a_s_eval": ev["a_s"][j]}
        for tag, top, start in (("b", True, x0 + ev["a_b"][j]), ("s", False, x0 - ev["a_s"][j])):
            if not np.isfinite(start):  # no tip in eval.npz, search the whole columns
                start = x0
                tip = _band_tip(model, phys, t, start, top, xf, yf, band, grow=-1)
            else:
                tip = _band_tip(model, phys, t, start, top, xf, yf, band)
            r[f"a_{tag}"] = (tip["x"] - x0) if top else (x0 - tip["x"])
            r[f"y_{tag}"], r[f"width_{tag}"] = tip["y"], tip["width"]
            r[f"nodes_{tag}"], r[f"grown_{tag}"] = tip["nodes"], tip["grown"]
        rows[round(t, 6)] = r
        if (n + 1) % 10 == 0 or n + 1 == len(missing):
            log(f"[cache] tips {rd.name}: {n + 1}/{len(missing)} times ({time.time() - t0:.0f} s)")
    keep = {t: {k: arr[k][i] for k in TIP_KEYS} for t, i in have.items()} if arr is not None else {}
    keep.update(rows)  # new rows replace old ones at the same times
    ts = sorted(keep)
    data = {"t": np.asarray(ts, float), **{k: np.asarray([keep[t][k] for t in ts]) for k in TIP_KEYS}}
    meta = _meta("tips", params, tips_version=C.TIPS_VERSION, run=rd.name, path=_rel(rd), src=src,
                 wall_s=time.time() - t0,
                 definition="highest / lowest V_h = 1/2 crossing over all columns of the pyranda grid of n_pts, linear "
                            "between the nodes of a column (rtdiag._contour_extremes), minus / from L_x/2; searched "
                            "in a band of +-margin cells of the eval.npz grid around its stored tip")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + "_tmp.npz")
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **data)
    os.replace(tmp, out)
    log(f"[cache] {_rel(out)}")


# ---- fit to the twin ----
def soft_truth_fit(arm, n_pts: int = 140, redo=False, dry=False, log=print):
    """Fit of an arm to its twin at times between the observations and at the last one (inverse.truth_fit),
    from the report of the arm or else stored in inverse/<folder>/truth_fit.json. rows holds {t, Y_err, amp,
    amp_twin}, with Y_err the rms error of Y_h over the standard deviation of the twin."""
    rp = arm.report_path()
    try:
        rep = json.loads(rp.read_text())
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        if dry:
            return "missing"
        raise RuntimeError(f"{arm.id}: inverse_report.json is missing or not complete yet")
    if rep.get("truth_fit"):
        return "fresh" if dry else rep["truth_fit"]
    out = C.CACHE / "inverse" / arm.folder / "truth_fit.json"
    truth_dir = C.RESULTS / "growth" / arm.truth
    sources = [rp, arm.path() / "inverse_final.pt"] + source_files(truth_dir)
    params = {"n_pts": int(n_pts)}
    st = _status(out, [s for s in sources if s.exists()], params)
    if dry:
        return st
    if st == "fresh" and not redo:
        return json.loads(out.read_text())
    from ..inverse import load_inverse, truth_fit
    t0 = time.time()
    cfg, icfg, model, _ = load_inverse(arm.path(), "cpu")
    tpath = Path(icfg.truth_path)
    tpath = tpath if tpath.is_absolute() else C.ROOT / tpath
    tcfg, tmodel, tsrc = growth_probe().load(tpath)
    tmodel = tmodel.to(next(model.parameters()).dtype)
    fit = truth_fit(model, cfg.physics, tmodel, tcfg.physics, icfg, int(n_pts))
    data = _meta("truth_fit", params, source="figs.cache.soft_truth_fit", arm=arm.id, folder=arm.folder, **fit,
                 truth=_rel(tpath), truth_src=tsrc, wall_s=time.time() - t0)
    _write_json(out, data)
    log(f"[cache] {_rel(out)} ({data['wall_s']:.0f} s)")
    return data


def soft_arms():
    """Finished arms with a soft initial condition, whose reports may lack the fit."""
    return [a for a in A.ARMS if a.map == "soft" and a.report_path().exists()]


# ---- jobs ----
def _agg(states):
    """State of a job that fills several files."""
    states = list(states)
    if not states:
        return "n/a"
    if "missing" in states:
        return "missing"
    return "fresh" if all(s == "fresh" for s in states) else "stale"


def _tips_job(runs, t_max=None):
    """Job that measures the tips of several solvers up to t_max (default: all times)."""
    def job(redo=False, dry=False, log=print):
        if dry:
            return _agg(save_tips(rd, t_max=t_max, dry=True) for rd in runs)
        return [save_tips(rd, t_max=t_max, redo=redo, log=log) for rd in runs]
    return job


# name: job(redo=False, dry=False, log=print)
JOBS = {
    "metrics_t20": lambda redo=False, dry=False, log=print: (
        _agg(common_window_metrics(rd, 20.0, dry=True) for _, rd in C.ABLATION) if dry
        else [common_window_metrics(rd, 20.0, redo=redo, log=log) for _, rd in C.ABLATION]),
    "bo_validation": save_bo_validation,
    "snapshots_lin05": lambda redo=False, dry=False, log=print: pinn_snapshots_at(
        "lin05_hard", SNAPSHOT_TIMES["lin05_hard"], 140, redo=redo, dry=dry, log=log),
    "snapshots_nl05": lambda redo=False, dry=False, log=print: pinn_snapshots_at(
        "hard", SNAPSHOT_TIMES["hard"], 140, redo=redo, dry=dry, log=log),
    "snapshots_mm": lambda redo=False, dry=False, log=print: pinn_snapshots_at(
        "mm_chain", SNAPSHOT_TIMES["mm_chain"], 140, redo=redo, dry=dry, log=log),
    "tips_growth": _tips_job(TIPS_GROWTH),
    "tips_ablation": _tips_job(tuple(rd for _, rd in C.ABLATION), t_max=TIPS_ABLATION_T),
    "truth_fit_soft": lambda redo=False, dry=False, log=print: (
        _agg(soft_truth_fit(a, dry=True) for a in soft_arms()) if dry
        else [soft_truth_fit(a, redo=redo, log=log) for a in soft_arms()]),
}


def status():
    """State of every cache, {name: 'fresh', 'stale', 'missing', 'n/a' (nothing to evaluate), or an error}."""
    out = {}
    for n in JOBS:
        try:
            out[n] = JOBS[n](dry=True)
        except Exception as exc:  # one broken folder must not hide the others
            out[n] = f"error: {exc!r}"
    return out


def ensure(names, redo=False, log=print):
    """Fill the named caches that are not fresh, or all of them with redo. Missing data are named, any other failure is
    logged with its traceback, and neither stops the others. Returns {name: 'ok', 'fresh', 'failed', or 'unknown'}."""
    res = {}
    for n in names:
        if n not in JOBS:
            res[n] = "unknown"
            log(f"[cache] unknown cache {n!r} skipped (known: {', '.join(JOBS)})")
            continue
        try:
            if not redo and JOBS[n](dry=True) == "fresh":
                res[n] = "fresh"
                continue
            t0 = time.time()
            JOBS[n](redo=redo, log=log)
            res[n] = "ok"
            log(f"[cache] {n}: done in {time.time() - t0:.0f} s")
        except FileNotFoundError as exc:
            res[n] = "failed"
            log(f"[cache] {n} failed: {exc}")
        except Exception:
            res[n] = "failed"
            log(f"[cache] {n} failed:\n{traceback.format_exc()}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rtpinn.figs.cache", description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--all", action="store_true", help="fill every cache")
    g.add_argument("--only", nargs="+", metavar="NAME", help=f"caches to fill: {', '.join(JOBS)}")
    ap.add_argument("--threads", type=int, default=2, help="torch threads (default 2)")
    ap.add_argument("--redo", action="store_true", help="recompute even when up to date")
    a = ap.parse_args(argv)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(a.threads)
    import torch
    torch.set_num_threads(a.threads)
    os.chdir(C.ROOT)
    if not (a.all or a.only):
        for n, s in status().items():
            print(f"{n:16s} {s}")
        return 0
    bad = [n for n in (a.only or []) if n not in JOBS]
    if bad:
        print(f"unknown cache(s) {', '.join(bad)}; known: {', '.join(JOBS)}")
        return 2
    res = ensure(list(JOBS) if a.all else a.only, redo=a.redo)
    print("\n".join(f"{n:16s} {s}" for n, s in res.items()))
    return 1 if any(s == "failed" for s in res.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
