"""Reference data: the run folders of the implicit large eddy simulations (iLES) with pyranda.

iles/pyranda_rt_deck.py writes one folder RT_2D_...N<N> per grid with timeseries.npz (the diagnostics of rtdiag),
fields_t<t>.npz (rho, u, v, p, Yh, T on [nx, ny]), and meta.json (grid and constants).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import rtdiag as R

GRIDS = (140, 280, 560, 1120)
_IC_WARNED = set()


def find_pyranda(root, case="single", ic_pressure="mean"):
    """{N: run folders} of the iLES on each grid, for one interface case and initial pressure ('mean' or 'consistent').
    The standard folder RT_2D_[<case>_][column_]N<N> comes before the variants tagged d<n>_ (thickness 2 Lx / n) or
    cfl<x>_."""
    found = {}
    tag = ("" if case == "single" else f"{case}_") + ("column_" if ic_pressure == "consistent" else "")
    to_rt = {"column": "consistent", "mean": "mean"}
    for N in GRIDS:
        cands = [Path(root) / f"RT_2D_{tag}N{N}"]
        cands += sorted(Path(root).glob(f"RT_2D_{tag}d*_N{N}")) + sorted(Path(root).glob(f"RT_2D_{tag}cfl*_N{N}"))
        for p in cands:
            if not (p / "timeseries.npz").exists():
                continue
            meta = p / "meta.json"
            if meta.exists():
                try:
                    m = json.loads(meta.read_text())
                except (OSError, ValueError):
                    m = {}
                ic = to_rt.get(m.get("ic_pressure", "column"))
                if ic != ic_pressure:
                    if str(p) not in _IC_WARNED:
                        _IC_WARNED.add(str(p))
                        print(f"[reference] {p} used ic_pressure {m.get('ic_pressure', 'column')!r}, not "
                              f"{ic_pressure!r}: skipped")
                    continue
            found.setdefault(N, []).append(p)
    return found


def load_pyranda(run_dir, c=None, win_time: float = 5.0, fit=(50.0, 100.0)):
    """Time series of an iLES run folder: those of rtdiag.series_from_arrays, with x, y, and meta (meta.json)."""
    run_dir = Path(run_dir)
    c = R.consts() if c is None else c
    z = np.load(run_dir / "timeseries.npz")
    t = z["t"]
    S = {k: z[k] for k in R.SCALAR_KEYS}
    P = {k: z["prof_" + k] for k in R.PROFILE_KEYS}
    out = R.series_from_arrays(t, S, P, z["eta_c"], c, win_time=win_time, fit=fit)
    out.update(x=z["x"], y=z["y"])
    meta = run_dir / "meta.json"
    if meta.exists():
        out["meta"] = json.loads(meta.read_text())
    return out
