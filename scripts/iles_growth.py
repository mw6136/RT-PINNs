"""Growth of the mixing layer in the iLES, on every grid and in the control simulation with the smaller time step.

    python scripts/iles_growth.py

It prints the times, mixing fraction, and width of Table S1 of the supplement, and the main numbers of the section on
the growth under grid refinement and at late times, from the curves of supp/growth_full. t is in units of tau_0, and
h_ref is the self-similar reference. The control is the single-mode simulation on N = 280 in results/pyranda/control
that continues at the CFL number 0.5 from t = 2.03.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rtpinn.figs import common as C  # noqa: E402
from rtpinn.reference import load_pyranda  # noqa: E402

CONTROL = C.PYRANDA_ROOT / "control" / "RT_2D_cfl0.5_N280"


def at(s, key, t):
    """Value at the output closest to t [solver units]."""
    return s[key][np.argmin(np.abs(s["t"] - t))]


def peak(s, key, lo, hi, find=np.nanargmax):
    """Largest value (or the smallest, with nanargmin) for lo <= t <= hi [solver units], and the time in tau_0."""
    sel = (s["t"] >= lo) & (s["t"] <= hi)
    i = find(s[key][sel])
    return f"{s[key][sel][i]:.3f} ({s['T'][sel][i]:.2f})"


def mean_alpha(s, hi):
    """Mean alpha from t = 60 to hi [solver units]."""
    return np.nanmean(s["alpha"][(s["t"] >= 60.0) & (s["t"] <= hi)])


def t_end(c):
    return json.loads((Path(c.path) / "perf.json").read_text())["t_end"]


def table(title, cols, rows):
    """Print a table with one line per (label, function of case and series) and one column per simulation."""
    print(f"\n{title:38s}" + "".join(f"{name:>15s}" for name in cols))
    for label, f in rows:
        print(f"{label:38s}" + "".join(f"{f(c, s):>15s}" for c, s in cols.values()))


def main():
    for title, run in (("single mode", "chain"), ("multi-mode interface", "mm_chain")):
        phys = C.load_config(C.RUNS[run]).physics
        tau0 = C.time_scale(phys)
        case = "single" if run == "chain" else "mm"
        cases = C.require_iles(phys, case)
        cols = {c.name.split("_")[-1]: (c, C.comp_series(c.d, phys)) for c in cases}
        if run == "chain" and CONTROL.exists():
            c = C.Case("control", load_pyranda(CONTROL, phys), "k", "iles", path=CONTROL, phys=phys)
            cols["control"] = c, C.comp_series(c.d, phys)
        table(title, cols, [
            ("t_end", lambda c, s: f"{t_end(c) / tau0:.2f}"),
            ("t_Theta", lambda c, s: f"{C.transition_time(c).t / tau0:.2f}"),
            ("t_peak", lambda c, s: f"{C.transition_time(c).top / tau0:.2f}"),
            ("mixing fraction at t = 1.69", lambda c, s: f"{at(s, 'theta', 30):.2f}"),
            ("h / lambda_0 at t = 2.26", lambda c, s: f"{at(s, 'h_n', 40):.2f}")])
        if run != "chain":
            continue
        ref = C.transition_time(cases)
        for _, s in cols.values():
            s["ratio"] = s["h"] / C.quadratic_from(s["t"], ref, phys)
        N280 = cols["N280"][1]
        table("growth of the single mode", cols, [
            *((f"h / h(N280) at t = {t / tau0:.2f}", lambda c, s, t=t: f"{at(s, 'h', t) / at(N280, 'h', t):.3f}")
              for t in (20.0, 30.0, 40.0, 64.0, 71.5)),
            ("largest dh/dt [U_0] (at t)", lambda c, s: peak(s, "hdot_n", 0, 30)),
            ("first maximum of alpha (at t)", lambda c, s: peak(s, "alpha", 2, 20)),
            ("bubble Froude number at t = 1.13", lambda c, s: f"{at(s, 'Fr_b', 20):.3f}"),
            ("stall, least dh/dt [U_0] (at t)", lambda c, s: peak(s, "hdot_n", 15, 35, np.nanargmin)),
            ("least bubble Froude number (at t)", lambda c, s: peak(s, "Fr_b", 20, 40, np.nanargmin)),
            ("second maximum of alpha (at t)", lambda c, s: peak(s, "alpha", 28, 40)),
            ("bubble Froude number at t = 2.26", lambda c, s: f"{at(s, 'Fr_b', 40):.3f}"),
            ("mixing fraction at t = 2.03", lambda c, s: f"{at(s, 'theta', 36):.3f}"),
            ("mixing fraction at the end", lambda c, s: f"{s['theta'][-1]:.3f}"),
            ("h / h_ref at t = 1.69", lambda c, s: f"{at(s, 'ratio', 30):.3f}"),
            ("h / h_ref at t = 2.26", lambda c, s: f"{at(s, 'ratio', 40):.3f}"),
            ("h / h_ref at the end", lambda c, s: f"{s['ratio'][-1]:.3f}"),
            ("mean alpha, 3.39 <= t <= 4.03", lambda c, s: f"{mean_alpha(s, 71.5):.3f}"),
            ("mean alpha, 3.39 <= t to the end", lambda c, s: f"{mean_alpha(s, np.inf):.3f}")])


if __name__ == "__main__":
    main()
