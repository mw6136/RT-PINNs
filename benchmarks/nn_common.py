"""Shared helpers of the neural-solver cost benchmark (benchmarks/nn_*.py).

Trainings of one cost class cost the same per epoch. A class id names the settings that differ from the reference REF,
the chain window, and the thread count. Examples are fwd_ref_k1_t3 (window 1, 3 threads) and fwd_p4096_t3 (window 0,
n_pde = 4096, 3 threads).
"""
from __future__ import annotations

import copy
import hashlib
import math
import sys
from dataclasses import asdict

from bench_common import BENCH as BENCH_DIR, CODE, MACHINE, ROOT, read_json, rel  # noqa: F401  (used as NC.*)

RES = ROOT / "results"
BENCH = BENCH_DIR / "nn"
sys.path.insert(0, str(CODE))  # for the imports of rtpinn

# signature of the reference class fwd_ref, a window of nl05_chain_w20
REF = {"width": 128, "depth": 8, "act": "tanh", "ff": 64, "pm": 8, "iface": "ic", "ansatz": "hard", "dtype": "float64",
       "opt": "soap10", "n_pde": 6144, "n_ic": 2048, "n_bc": 1024, "t0": 2048, "sampler": "rad", "R": 40, "pool": 4,
       "band": "net", "band_frac": 0.25, "band_pool": 4, "weighting": "plain", "causal": 0, "rad_causal": False,
       "viscous": False, "lbfgs": False}


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---- configurations ----
def _deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def full_cfg_dict(saved: dict) -> dict:
    """A saved config.json as a dict, with the dataclass default for every key that the file lacks."""
    from rtpinn.config import RunCfg
    return _deep_update(RunCfg().to_dict(), saved)


def run_cfg(saved: dict):
    """RunCfg of a saved config.json, completed with the defaults."""
    from rtpinn.config import RunCfg
    return RunCfg.from_dict(full_cfg_dict(saved))


def full_icfg(saved: dict) -> dict:
    """A saved inverse_config.json completed with the defaults of InverseCfg. Unknown keys are dropped."""
    from rtpinn.inverse import InverseCfg
    d = asdict(InverseCfg())
    d.update({k: v for k, v in (saved or {}).items() if k in d})
    return d


def flat(d: dict, pre: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, pre + k + "."))
        else:
            out[pre + k] = v
    return out


# ---- cost signature and class id ----
def n_data_points(icfg: dict, n_obs=None) -> int:
    """Number of points at which the data term of the inverse problem evaluates the network in every step."""
    T = len(icfg.get("obs_times") or [])
    kind = icfg.get("data_type", "field")
    if kind in ("field", "contour"):
        return int(n_obs) if n_obs else int(icfg.get("n_data", 2048)) * T
    if kind == "profile":
        return int(icfg.get("n_profile", 128)) * int(icfg.get("ny_quad", 32)) * T
    return int(icfg.get("nx_quad", 256)) * int(icfg.get("ny_quad", 32)) * T


def signature(cfg: dict, icfg: dict | None = None, n_obs=None) -> dict:
    """Settings that fix the cost of an epoch, from a completed configuration (icfg for the inverse problem). Epochs,
    learning rates, time window, output scaling, and equation weights are left out, as they hardly change it."""
    m, t, ph = cfg["model"], cfg["train"], cfg["physics"]
    hard = m.get("ansatz", "soft") == "hard_ic"
    frac = float(t.get("pde_band_frac", 0.0))
    band = ("net" if t.get("pde_band", "ic") == "net" else "ic") if frac > 0 else "none"
    s = {"width": int(m["width"]), "depth": int(m["depth"]), "act": m.get("activation", "tanh"),
         "ff": int(m["fourier_features"]) if m.get("fourier") else 0,
         "pm": int(m["periodic_modes"]) if m.get("periodic_y") else 0,
         "iface": m.get("iface_features", "none") + (f"{int(m['psi_width'])}x{int(m['psi_depth'])}"
                                                      if m.get("iface_features") == "psi" else ""),
         "ansatz": "hard" if hard else "soft", "dtype": t["dtype"],
         "opt": "adam" if t["optimizer"] == "adam" else f"soap{int(t.get('soap_precond_freq', 10))}",
         "n_pde": int(t["n_pde"]), "n_ic": int(t["n_ic"]), "n_bc": int(t["n_bc"]),
         "t0": min(int(t.get("pde_t0_points", 1024)), int(t["n_ic"])) if float(t.get("pde_t0_weight", 0.0)) > 0 else 0,
         "sampler": t["sampler"], "R": int(t.get("resample_every", 0)),
         "pool": int(t.get("rad_pool", 4)) if t["sampler"] == "rad" else None,
         "band": band, "band_frac": frac if band != "none" else 0.0,
         "band_pool": int(t.get("pde_band_pool", 4)) if band == "net" else None,
         "weighting": f"gn{int(t.get('gradnorm_every', 100))}" if t.get("weighting") == "gradnorm" else "plain",
         "causal": int(t.get("causal_bins", 32)) if t.get("causal") else 0,
         "rad_causal": bool(t.get("rad_causal", False)) and t["sampler"] == "rad",
         "viscous": bool(ph.get("viscous", False)), "lbfgs": int(t.get("lbfgs_iters", 0)) > 0}
    if icfg is not None:
        s["inverse"] = {"data": icfg.get("data_type", "field"), "n_eval": n_data_points(icfg, n_obs),
                        "p0": [int(icfg.get("p0_nx", 4097)), int(icfg.get("p0_nq", 256))] if hard else None}
    return s


def _g(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def family_id(sig: dict, threads: int) -> str:
    """Class id without the index of the chain window."""
    tok = []
    r = REF
    if (sig["width"], sig["depth"]) != (r["width"], r["depth"]):
        tok.append(f"w{sig['width']}d{sig['depth']}")
    if sig["act"] != r["act"]:
        tok.append({"adaptive_tanh": "atanh"}.get(sig["act"], sig["act"]))
    if sig["ff"] != r["ff"]:
        tok.append(f"ff{sig['ff']}")
    if sig["pm"] != r["pm"]:
        tok.append(f"pm{sig['pm']}")
    if sig["iface"] != r["iface"]:
        tok.append(f"if{sig['iface']}")
    if sig["ansatz"] != r["ansatz"]:
        tok.append(sig["ansatz"])
    if sig["dtype"] != r["dtype"]:
        tok.append({"float32": "f32", "float64": "f64"}.get(sig["dtype"], sig["dtype"]))
    if sig["opt"] != r["opt"]:
        tok.append(sig["opt"])
    for k, p in (("n_pde", "p"), ("n_ic", "ic"), ("n_bc", "bc"), ("t0", "t0s")):
        if sig[k] != r[k]:
            tok.append(f"{p}{sig[k]}")
    if sig["sampler"] != r["sampler"]:
        tok.append(sig["sampler"])
    if sig["R"] != r["R"]:
        tok.append(f"R{sig['R']}")
    if sig["pool"] is not None and sig["pool"] != r["pool"]:
        tok.append(f"pool{sig['pool']}")
    if (sig["band"], sig["band_frac"]) != (r["band"], r["band_frac"]):
        tok.append(f"band{sig['band']}{_g(sig['band_frac']) if sig['band'] != 'none' else ''}")
    if sig["band_pool"] is not None and sig["band_pool"] != r["band_pool"]:
        tok.append(f"bp{sig['band_pool']}")
    if sig["weighting"] != r["weighting"]:
        tok.append(sig["weighting"])
    if sig["causal"]:
        tok.append(f"caus{sig['causal']}")
    if sig["rad_causal"]:
        tok.append("rcaus")
    if sig["viscous"]:
        tok.append("visc")
    if sig["lbfgs"]:
        tok.append("lbfgs")
    inv = sig.get("inverse")
    if inv:
        head = f"inv_{inv['data']}{inv['n_eval']}"
        if inv["p0"] and inv["p0"] != [4097, 256]:
            tok.append(f"p0t{inv['p0'][0]}x{inv['p0'][1]}")
    else:
        head = "fwd"
    return "_".join([head] + (tok or (["ref"] if head == "fwd" else [])) + [f"t{int(threads)}"])


def class_id(sig: dict, threads: int, k: int = 0) -> str:
    """Class id: family_id with the chain window k >= 1 inserted before the thread count."""
    fam = family_id(sig, threads)
    if not k:
        return fam
    head, thr = fam.rsplit("_", 1)
    return f"{head}_k{int(k)}_{thr}"


# ---- schedule of a training ----
def schedule_counts(cfg: dict, epochs: int, lbfgs: int = 0) -> dict:
    """Event counts of a training with `epochs` epochs and `lbfgs` L-BFGS iterations, as in the fit loops of Trainer and
    InverseTrainer: point draws by kind, checkpoints, log rows, and gradnorm updates."""
    from rtpinn.train import horizon_t_hi
    rc = run_cfg(cfg)
    tc, ph = rc.train, rc.physics
    E, nl = epochs, lbfgs
    R = int(tc.resample_every)
    warm = int(tc.pde_band_warm)
    net_on = tc.pde_band == "net" and float(tc.pde_band_frac) > 0
    follows = (lambda e: net_on and e >= warm)
    t_hi = (lambda e: horizon_t_hi(tc, ph.t_max, e))
    # draws by kind: epoch 0, LHS, and RAD without or with the 'net' band
    n = {"draw0": 1, "draw_lhs": 0, "draw_rad_ic": 0, "draw_rad_net": 0}

    def kind(e):
        if tc.sampler == "lhs":
            return "draw_lhs"
        return "draw_rad_net" if follows(e) else "draw_rad_ic"

    def redraw(e):
        return e > 0 and ((t_hi(e) != t_hi(e - 1)) or (follows(e) and not follows(e - 1)) or (R and e % R == 0))

    for e in range(1, E):
        if redraw(e):
            n[kind(e)] += 1
    if nl and redraw(E):  # Trainer._lbfgs draws for epoch E
        n[kind(E)] += 1
    # L-BFGS saves and logs after every 50 iterations
    ck = int(tc.ckpt_every) if tc.ckpt_every else 0
    n["ckpt"] = (E // ck if ck else 0) + 1 + (math.ceil(nl / 50) if nl else 0)
    lg = int(tc.log_every)
    n["log"] = len({e for e in range(0, E, lg)} | ({E - 1} if E else set())) + (math.ceil(nl / 50) if nl else 0)
    n["gradnorm"] = len(range(0, E, int(tc.gradnorm_every))) if tc.weighting == "gradnorm" else 0
    n["epochs"], n["lbfgs_iters"] = E, nl
    return n


def config_diff_full(saved: dict, cfg) -> list:
    """Dotted keys in which cfg differs from the saved configuration (rtpinn.train.config_diff, none ignored)."""
    from rtpinn.train import config_diff
    return config_diff(saved, cfg, ignore=())
