"""Growth of the initial modes of trained or still training networks against linear theory, with the mass drift.

    python scripts/growth_probe.py RUN_DIR [RUN_DIR ...] [--times 3,6,9,12] [--resid] [--column] [--json FILE]
    python scripts/growth_probe.py RUN_DIR [RUN_DIR ...] --resid --parts 6 --t-resid 15 --n-resid 4096

G = ln(a(t*) / a(0)) / ln cosh(gamma t*) is 1 for linear theory and 0 for a frozen interface, with t* the last probe
time where k a0 cosh(gamma t*) <= 1. J is the rms of ln((a / a(0)) / cosh(gamma t)) plus a weighted mass drift, so 0 at
best (rtpinn.evaluate.growth_terms). The second command gives the residual of the multi-mode networks in Table 5 of the
paper, as the mean and the range over the parts. The single hard-IC network of Tables 5 and 6 takes --resid --n-resid
4096, and the networks of Table S5 take --resid --parts 1 --t-resid 20.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rtpinn import diagnostics as D          # noqa: E402
from rtpinn import evaluate as E             # noqa: E402
from rtpinn.chain import is_chain, load_chain, load_window  # noqa: E402


def load(run_dir):
    """(cfg, model, source of the weights) of a run or chain folder, from the final weights or the last checkpoint."""
    if is_chain(run_dir):
        model = load_chain(run_dir)
        return model.cfg, model, model.src
    return load_window(run_dir)


def column(model, phys, times, n=140):
    """Column diagnostics of the network on the evaluation grid of size n, one value per time.
    deficit is the wall pressure difference over the weight, minus 1, dx_cm the rise of the center of mass, and u_m the
    mass-weighted mean u. ds_h and ds_l are the changes of ln p - gamma ln rho in the pure fluids (0 if adiabatic)."""
    x, y = D.grid(phys, n)
    f = D.evaluate_fields(model, times, x, y)
    gh, gl = phys.cp_h / phys.cv_h, phys.cp_l / phys.cv_l
    out = {k: [] for k in ("deficit", "x_cm", "u_m", "s_h", "s_l")}
    for i in range(len(times)):
        rho, u, p, Y = (f[k][i] for k in ("rho", "u", "p", "Y"))
        rbar = rho.mean(1)
        M = np.trapezoid(rbar, x)
        weight = abs(phys.gx) * M
        W = float(np.mean(p[0] - p[-1]))
        out["deficit"].append(W / weight - 1.0)
        out["x_cm"].append(float(np.trapezoid(rbar * x, x) / M))
        out["u_m"].append(float(np.trapezoid((rho * u).mean(1), x) / M))
        for key, mask, gam in (("s_h", Y > 0.99, gh), ("s_l", Y < 0.01, gl)):
            s = np.log(p) - gam * np.log(rho)
            wts = np.where(mask, rho, 0.0)
            out[key].append(float((wts * s).sum() / wts.sum()) if wts.sum() > 0 else float("nan"))
    out = {k: np.array(v) for k, v in out.items()}
    for old, new in (("x_cm", "dx_cm"), ("s_h", "ds_h"), ("s_l", "ds_l")):
        v = out.pop(old)
        out[new] = v - v[0]
    return out


def probe(run_dir, n=70, nt=6, times=None, resid=False, n_resid=8192, parts=4, t_resid=None, score_times=None,
          accel=True, col=False):
    cfg, model, src = load(run_dir)
    phys = cfg.physics
    times = np.linspace(0.0, phys.t_max, nt) if times is None else np.asarray(times, float)
    extra = np.asarray([] if score_times is None else score_times, float)
    times = np.unique(np.concatenate([[0.0], times, extra]))     # sorted; t = 0 is the reference
    rec = E.growth_records(model, phys, times, n)
    amp = rec["amp"]
    out = {"run": Path(run_dir).name, "path": str(run_dir), "src": src, "t": times, "h": rec["h"], "modes": {}}
    for m, a0 in E.initial_modes(phys):
        g = E.growth_rate(phys, m)
        k = 2 * math.pi * m / phys.Ly
        ratio = amp[:, m] / amp[0, m]
        theory = np.cosh(g * times)
        lin = [i for i in range(1, len(times)) if k * a0 * theory[i] <= 1.0]
        i_star = lin[-1] if lin else 1
        G = math.log(max(ratio[i_star], 1e-12)) / math.log(theory[i_star])
        out["modes"][m] = {"gamma": g, "ratio": ratio, "theory": theory, "G": G, "t_star": times[i_star]}
    out["mass_drift"] = rec["M"] / rec["M"][0] - 1.0
    out["Mh_drift"] = rec["Mh"] / rec["Mh"][0] - 1.0
    if accel:
        out["ut0"] = D.initial_acceleration(model, phys)
    if resid:
        out["resid"] = D.quarter_losses(model, phys, n=n_resid, parts=parts, t_max=t_resid)
    if col:
        out["column"] = column(model, phys, times)
    out["score"] = E.growth_terms(phys, times, amp, rec["M"], rec["Mh"], score_times=score_times)[1]
    return out


def report(o):
    t = o["t"]
    print(f"== {o['run']} ({o['src']})")
    print("   t        " + " ".join(f"{v:7.1f}" for v in t))
    print("   h        " + " ".join(f"{v:7.3f}" for v in o["h"]))
    for m, d in o["modes"].items():
        print(f"   a{m}/a0    " + " ".join(f"{v:7.3f}" for v in d["ratio"]))
        print(f"   cosh{m}    " + " ".join(f"{v:7.2f}" for v in d["theory"]) +
              f"   G = {d['G']:+.2f} at t = {d['t_star']:g}")
    print("   M drift% " + " ".join(f"{100 * v:+7.3f}" for v in o["mass_drift"]))
    print("   Mh drift%" + " ".join(f"{100 * v:+7.3f}" for v in o["Mh_drift"]))
    if "ut0" in o:
        a = o["ut0"]
        ref = "(1 - rho_bar/rho) g" if a["ic_pressure"] == "mean" else "exact start"
        for i, (name, d) in enumerate(a["points"].items()):
            sign = "sign ok" if d["sign_ok"] else ("zero" if d["u_t"] == 0 else "opposite sign")
            print(("   u_t(0)   " if i == 0 else " " * 12) + f"{name:6s} y = {d['y']:.3f}: {d['u_t']:+.2e}   "
                  f"{ref} {d['a_ic']:+.2e}   balanced {d['a_bal']:+.2e}   {sign}")
        print(f"   c_a      {a['c_a']:+.3f}   (u_t(0) on the balanced acceleration in |x - eta0| < "
              f"{a['band_width']:g} Delta; 1 = linear theory, 0 = frozen)")
    if o.get("column"):
        c = o["column"]
        print("   W/wt-1 % " + " ".join(f"{100 * v:+7.2f}" for v in c["deficit"]))
        print("   dx_cm    " + " ".join(f"{v:+7.3f}" for v in c["dx_cm"]))
        print("   u_m e3   " + " ".join(f"{1e3 * v:+7.2f}" for v in c["u_m"]))
        print("   ds_heavy " + " ".join(f"{v:+7.3f}" for v in c["ds_h"]))
        print("   ds_light " + " ".join(f"{v:+7.3f}" for v in c["ds_l"]))
    if o.get("resid"):
        rows = o["resid"]
        mean = sum(r["loss"] for r in rows) / sum(r["frozen"] for r in rows)
        print("   L/L_f    " + "   ".join(f"[{r['t0']:g}, {r['t1']:g}) {r['ratio']:.3g}" for r in rows) +
              f"   mean {mean:.3g}")
    s = o["score"]
    print(f"   J        {s['score']:.3f} = rms ln(r/cosh) {s['growth_rms']:.3f} over t = "
          + ", ".join(f"{v:g}" for v in s["times"]) + f" + {s['drift_weight']:g} x max drift {s['drift']:.2e}")


def _floats(text):
    return None if not text else [float(v) for v in str(text).split(",") if v.strip()]


def _plain(o):
    """Copy of o for JSON, with plain lists and numbers in place of numpy arrays and scalars."""
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(o.tolist())
    if isinstance(o, np.generic):
        return o.item()
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--n", type=int, default=70, help="grid size N (nx = 7N/5)")
    ap.add_argument("--nt", type=int, default=6, help="probe times from 0 to t_max")
    ap.add_argument("--times", help="probe times, comma separated (replaces --nt; t = 0 is added)")
    ap.add_argument("--score-times", help="times of the score J, comma separated (default: every probe time > 0)")
    ap.add_argument("--resid", action="store_true",
                    help="PDE loss over that of the frozen initial state, in equal parts of the time")
    ap.add_argument("--n-resid", type=int, default=8192, help="uniform points per part for --resid")
    ap.add_argument("--parts", type=int, default=4, help="number of parts for --resid")
    ap.add_argument("--t-resid", type=float, help="end of the last part for --resid (default t_max)")
    ap.add_argument("--json", help="write every number to this JSON file")
    ap.add_argument("--threads", type=int, default=1, help="torch threads")
    ap.add_argument("--column", action="store_true",
                    help="column (k = 0) diagnostics: wall pressure, center of mass, mean u, and pure-fluid entropy")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    times, score_times = _floats(a.times), _floats(a.score_times)
    results = []
    for r in a.runs:
        try:
            o = probe(r, a.n, a.nt, times=times, resid=a.resid, n_resid=a.n_resid, parts=a.parts, t_resid=a.t_resid,
                      score_times=score_times, col=a.column)
            report(o)
            results.append(o)
        except Exception as exc:  # one broken folder must not hide the others
            print(f"== {Path(r).name}: {exc!r}")
            results.append({"run": Path(r).name, "path": str(r), "error": repr(exc)})
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"argv": sys.argv[1:] if argv is None else list(argv), "runs": _plain(results)}, f, indent=1)
    return results


if __name__ == "__main__":
    main()
