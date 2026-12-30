"""Cost figure: cost, peak memory, and storage of the iLES and of the marching solver against the grid.

The costs and the memory come from cost_table_matched.csv and cost_table.json in results/bench, both written by
benchmarks/cost_table.py, and the storage from the sizes of the iLES field dumps and of the network weights. A filled
marker is a clean timing or one that repeats within REPEAT_TOL_PCT, an open marker any other quality.
"""
from __future__ import annotations

import csv
import json
import math
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import offset_copy

from . import common as C

BENCH = C.RESULTS / "bench"
MATCHED_CSV = "cost_table_matched.csv"
TABLE_JSON = "cost_table.json"
HORIZON = 15.0  # end of the compared time span [time units], within the validated window of both cases
CASES = ("single", "mm")
CASE_WORDS = {"single": "single mode", "mm": "multi-mode"}
MARKERS = {"single": C.GROUP_MARKERS["single"], "mm": C.GROUP_MARKERS["pinn_mm"]}
ILES_MARKER = C.GROUP_MARKERS["iles"]
ILES_COLOR = C.ILES_COLORS[1120]
NN_COLOR = C.FWD_COLORS["chain"]
EVAL_LS = (0, (6, 3))  # evaluation alone, the totals are solid
LEVEL_LS = C.LS["no_growth"]
LEVEL_TEXT = "equal cost"
SIZE = (C.WIDTH_DOUBLE, 5.6)  # [in]
MS = 5.0  # marker size [pt]
TRI_SCALE = 1.15  # triangles look smaller than squares and circles of the same size
DODGE_PT = 4.0  # sideways shift that keeps the markers of a grid apart, top row [pt]
ROW2_DODGE_PT = 7.0  # the same for the bottom row [pt]
LINE_MERGE_DEC = 0.02  # lines closer than this would look like one [decades]
X_PAD = 1.3  # factor of the x range beyond the smallest and largest grid
LEGEND_NCOL = 6  # columns of the legend if one row fits, else 3
Q_ORDER = ("clean", "repeatable", "flagged", "missing")  # from best to worst
FILLED = ("clean", "repeatable")  # qualities with filled markers
REPEAT_TOL_PCT = 5.0  # a flagged timing with deviations up to this counts as repeatable [%]
# deviation in a flag such as 'not steady: last third +4.5 % against the first'
_REPEAT_FLAG = re.compile(r"not steady: last third\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*%")
_FLOAT_COLS = ("horizon", "npts", "iles_core_h_allin", "nn_eval_snapshots", "nn_eval_threads", "nn_eval_core_h",
               "nn_core_h_allin", "nn_over_iles_allin")
# columns of the matched table that the figure needs
REQUIRED = ("case", "horizon", "npts", "iles_run", "iles_core_h_allin", "iles_quality", "nn_chain", "nn_windows",
            "nn_train_quality", "nn_eval_core_h", "nn_eval_quality", "nn_eval_snapshots", "nn_eval_threads",
            "nn_core_h_allin", "nn_over_iles_allin")
GB, MB = 1e9, 1e6  # [bytes]
MIB = 2.0 ** 20  # [bytes], unit of the memory in the tables
DUMP_GLOB = "fields_t*.npz"  # field dumps of an iLES
NET_FILE = "model_final.pt"  # weights of a chain window
MEM_LABEL = "Peak memory [GB]"


# ---- tables ----
def _num(v):
    """Float of a table cell, NaN if it is empty or not a number."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def worst(*qualities):
    """The worst of the qualities, where an unknown one counts as missing."""
    rank = [Q_ORDER.index(q) if q in Q_ORDER else len(Q_ORDER) - 1 for q in (str(q or "missing") for q in qualities)]
    return Q_ORDER[max(rank)] if rank else "missing"


def read_matched():
    """Rows of the matched table as dicts, the columns of _FLOAT_COLS as floats (NaN for an empty cell)."""
    p = BENCH / MATCHED_CSV
    if not p.exists():
        raise C.NeedsData(f"results/bench/{p.name} (benchmarks/cost_table.py)")
    with p.open(encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
        gone = [k for k in REQUIRED if k not in (rd.fieldnames or [])]
    if gone:
        raise C.NeedsData(f"the column(s) {', '.join(gone)} of {p.name}")
    out = []
    for r in rows:
        d = dict(r)
        for k in _FLOAT_COLS:
            if k in d:
                d[k] = _num(d[k])
        out.append(d)
    return out


def repeat_deviation(why):
    """Largest deviation [%] in the reasons of a flag, None without a reason or with one of another kind."""
    clauses = [c.strip() for w in (why or []) for c in str(w).split(";") if c.strip()]
    devs = []
    for c in clauses:
        m = _REPEAT_FLAG.search(c)
        if m is None:
            return None
        devs.append(abs(float(m.group(1))))
    return max(devs) if devs else None


def timing_sources(table, row):
    """{'iles': [...], 'train': [...]}: (quality, reasons) of the timings behind a row of the matched table."""
    out = {"iles": [], "train": []}
    run = row.get("iles_run") or ""
    if run:
        _, bid = iles_memory(table, run)
        b = ((table.get("iles") or {}).get("benchmarks") or {}).get(bid)
        if bid and b is not None:
            out["iles"].append((b.get("quality"), b.get("quality_why") or []))
    chain, wins = row.get("nn_chain") or "", windows_of(row.get("nn_windows"))
    if chain and wins:
        _, per, _ = nn_memory(table, chain, wins)
        classes = (table.get("nn") or {}).get("classes") or {}
        for w in wins:
            cls = per.get(w, ("", math.nan))[0]
            c = classes.get(cls)
            if cls and c is not None:
                out["train"].append((c.get("quality"), c.get("quality_why") or []))
    return out


def repeatable(sources, n_expected=None):
    """True if all timings are known (n_expected of them) and clean, or flagged for a deviation within the tolerance."""
    if not sources or (n_expected is not None and len(sources) != n_expected):
        return False
    for q, why in sources:
        if q == "clean":
            continue
        d = repeat_deviation(why) if q == "flagged" else None
        if d is None or d > REPEAT_TOL_PCT:
            return False
    return True


def case_series(rows, case, table):
    """{name: values over the grids} of one case at the horizon, None without such rows.

    Costs in core-hours: the iLES, the evaluation, and the total of the marching solver, and the ratio of the totals.
    A name with _q holds the qualities, the worst of the timings behind each value."""
    sel = sorted((r for r in rows if r.get("case") == case and abs(r.get("horizon", math.nan) - HORIZON) < 1e-9),
                 key=lambda r: r["npts"])
    if not sel:
        return None
    col = lambda k: np.array([r.get(k, math.nan) for r in sel], float)  # noqa: E731
    s = {"npts": col("npts"), "iles_allin": col("iles_core_h_allin"), "nn_eval": col("nn_eval_core_h"),
         "nn_eval_threads": col("nn_eval_threads"), "nn_eval_snapshots": col("nn_eval_snapshots"),
         "nn_allin": col("nn_core_h_allin"), "ratio": col("nn_over_iles_allin"),
         "windows": [r.get("nn_windows", "") or "" for r in sel],
         "iles_run": [r.get("iles_run", "") or "" for r in sel],
         "nn_chain": [r.get("nn_chain", "") or "" for r in sel]}
    s["iles_q"] = [worst(r.get("iles_quality")) for r in sel]
    s["nn_train_q"] = [worst(r.get("nn_train_quality")) for r in sel]
    s["nn_eval_q"] = [worst(r.get("nn_eval_quality")) for r in sel]
    for i, r in enumerate(sel):
        src = timing_sources(table, r)
        n_win = len(windows_of(r.get("nn_windows")))
        for key, part, n_exp in (("iles_q", "iles", None), ("nn_train_q", "train", n_win)):
            if s[key][i] == "flagged" and repeatable(src[part], n_exp):
                s[key][i] = "repeatable"
    s["nn_allin_q"] = [worst(a, b) for a, b in zip(s["nn_train_q"], s["nn_eval_q"])]
    s["ratio_q"] = [worst(a, b, c) for a, b, c in zip(s["iles_q"], s["nn_train_q"], s["nn_eval_q"])]
    return s


def on_grids(s, grids):
    """case_series s on the grids (sorted N_pts), with NaN and the quality 'missing' for a grid that s lacks."""
    pos = {float(n): i for i, n in enumerate(s["npts"])}
    at = [pos.get(float(g)) for g in grids]
    out = dict(s, npts=np.asarray(grids, float))
    for k, v in s.items():
        if k == "npts":
            continue
        if isinstance(v, np.ndarray):
            out[k] = np.array([v[i] if i is not None else math.nan for i in at], float)
        elif isinstance(v, list):
            out[k] = [v[i] if i is not None else ("missing" if k.endswith("_q") else "") for i in at]
    return out


def load_cost(table):
    """{case: case_series} of CASES, all on the union of the grids."""
    rows = read_matched()
    cases = {}
    for c in CASES:
        s = case_series(rows, c, table)
        if s is None:
            raise C.NeedsData(f"rows of case '{c}' at t_h = {HORIZON:g} in {MATCHED_CSV}")
        cases[c] = s
    grids = np.unique(np.concatenate([s["npts"] for s in cases.values()]))
    grids = grids[np.isfinite(grids)]
    return {c: on_grids(s, grids) for c, s in cases.items()}


# ---- memory and storage ----
def read_table():
    """cost_table.json as a dict."""
    p = BENCH / TABLE_JSON
    if not p.exists():
        raise C.NeedsData(f"results/bench/{p.name} (benchmarks/cost_table.py)")
    return json.loads(p.read_text(encoding="utf-8"))


def windows_of(spec):
    """['w00', 'w01', 'w02'] of the cell 'w00-w02' of the matched table, [] if it is empty or of another form."""
    m = re.fullmatch(r"\s*w(\d+)\s*(?:-\s*w(\d+)\s*)?", str(spec or ""))
    if m is None:
        return []
    a = int(m.group(1))
    b = int(m.group(2)) if m.group(2) is not None else a
    return [f"w{k:02d}" for k in range(a, b + 1)]


def iles_memory(table, run):
    """(peak memory [MiB], benchmark id) of an iLES: the sum of the peaks of the ranks, NaN if not measured."""
    ib = (table or {}).get("iles") or {}
    row = next((r for r in ib.get("rows") or [] if r.get("kind") == "run" and r.get("run") == run), None)
    bid = (row or {}).get("bench_or_class") or ""
    b = (ib.get("benchmarks") or {}).get(bid) or {}
    per = [_num(v) for v in (b.get("mem_peak_mb_per_rank") or [])]
    if not per or not all(np.isfinite(per)):
        return math.nan, bid
    return float(sum(per)), bid


def nn_memory(table, chain, windows):
    """(peak memory [MiB], {window: (class, MiB)}, windows without a value) of the training of a chain.

    The windows train one after the other, so the largest value counts, NaN if none was measured."""
    nb = (table or {}).get("nn") or {}
    rows = [r for r in nb.get("rows") or [] if r.get("kind") == "window" and r.get("run") == chain]
    per, gone = {}, []
    for w in windows:
        row = next((r for r in rows if r.get("part") == w), None)
        cls = (row or {}).get("bench_or_class") or ""
        v = _num(((((nb.get("classes") or {}).get(cls) or {}).get("components")) or {}).get("peak_working_set_MB"))
        per[w] = (cls, v)
        if not np.isfinite(v):
            gone.append(w)
    vals = [v for _, v in per.values() if np.isfinite(v)]
    return (max(vals) if vals else math.nan), per, gone


def eval_memory(table, chain, threads, cache):
    """Peak memory [MiB] of the inference benchmark of a chain with this number of threads, NaN if not recorded.

    It records one peak over all grids, an upper bound for each of them. cache holds the files read so far."""
    try:
        th = int(round(float(threads)))
    except (TypeError, ValueError):
        return math.nan
    files = sorted({str(r.get("file")) for r in table.get("inference") or []
                    if r.get("file") and _num(r.get("threads")) == th})
    peaks = []
    for f in files:
        if f not in cache:
            try:
                cache[f] = json.loads((C.ROOT / f).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cache[f] = None
        raw = cache[f]
        if not raw:
            continue
        nets = raw.get("networks") or {}
        if not any(str((v or {}).get("source", "")).rstrip("/") == str(chain).rstrip("/") for v in nets.values()):
            continue
        v = _num((raw.get("memory") or {}).get("peak_working_set_MB"))
        if np.isfinite(v):
            peaks.append(v)
    return max(peaks) if peaks else math.nan


def dump_bytes(run):
    """Bytes of the largest field dump of an iLES up to the horizon, NaN without one.

    A simulation continued in a second folder is named 'A + B', and the first folder with dumps counts."""
    for name in (n.strip() for n in str(run or "").split("+")):
        if not name:
            continue
        sizes = []
        for f in sorted((C.PYRANDA_ROOT / name).glob(DUMP_GLOB)):
            if C._dump_time(f) <= HORIZON + 1e-9:
                sizes.append(f.stat().st_size)
        if sizes:
            return float(max(sizes))
    return math.nan


def net_bytes(chain, windows):
    """Bytes of the network weights of the windows of a chain, NaN if a file is missing."""
    total = 0
    for w in windows:
        p = C.ROOT / str(chain) / w / NET_FILE
        if not p.is_file():
            return math.nan
        total += p.stat().st_size
    return float(total)


def load_resources(cases, table):
    """{'npts', 'cases': {case: ...}, 'iles': ...}: peak memory [GB] and storage to the horizon [MB] on the grids.

    A case holds nn_mem and nn_store of the marching solver, and 'iles' holds mem and store of the iLES, one series for
    both interfaces. The qualities have the same names with _q."""
    grids = np.asarray(next(iter(cases.values()))["npts"], float)
    n = len(grids)
    out = {"npts": grids, "cases": {}}
    infer_cache, eval_cache, nn_cache = {}, {}, {}
    for case, s in cases.items():
        c = {k: np.full(n, math.nan) for k in ("iles_mem", "iles_store", "nn_mem", "nn_store")}
        c["nn_mem_q"] = ["missing"] * n
        for i in range(n):
            run, chain, wins = s["iles_run"][i], s["nn_chain"][i], windows_of(s["windows"][i])
            if run:
                c["iles_mem"][i] = iles_memory(table, run)[0] * MIB / GB
                k = s["nn_eval_snapshots"][i]
                c["iles_store"][i] = k * dump_bytes(run) / MB if np.isfinite(k) and k > 0 else math.nan
            if chain and wins:
                key = (chain, tuple(wins))
                if key not in nn_cache:
                    nn_cache[key] = (nn_memory(table, chain, wins), net_bytes(chain, wins))
                (train, _, gone), nb = nn_cache[key]
                ekey = (chain, s["nn_eval_threads"][i])
                if ekey not in eval_cache:
                    eval_cache[ekey] = eval_memory(table, chain, s["nn_eval_threads"][i], infer_cache)
                bound = eval_cache[ekey]
                known = [v for v in (train, bound) if np.isfinite(v)]
                if known:
                    c["nn_mem"][i] = max(known) * MIB / GB
                    # the training must set the peak: the evaluation has only an upper bound
                    settled = np.isfinite(train) and not gone and np.isfinite(bound) and bound <= train
                    c["nn_mem_q"][i] = "clean" if settled else "flagged"
                c["nn_store"][i] = nb / MB
        c["nn_store_q"] = ["clean" if np.isfinite(v) else "missing" for v in c["nn_store"]]
        out["cases"][case] = c
    il = {"mem": np.full(n, math.nan), "store": np.full(n, math.nan)}
    for key, val in (("mem", "iles_mem"), ("store", "iles_store")):
        for i in range(n):
            for c in out["cases"].values():
                if np.isfinite(c[val][i]):
                    il[key][i] = c[val][i]
                    break
    il["mem_q"] = ["clean" if np.isfinite(v) else "missing" for v in il["mem"]]
    il["store_q"] = ["clean" if np.isfinite(v) else "missing" for v in il["store"]]
    out["iles"] = il
    if not np.isfinite(il["mem"]).any():
        raise C.NeedsData(f"the peak memory of the iLES (iles.benchmarks of {TABLE_JSON})")
    if not np.isfinite(il["store"]).any():
        raise C.NeedsData(f"the iLES field dumps ({DUMP_GLOB} in results/pyranda)")
    for what, key in ((f"the peak memory of the marching windows (nn.classes of {TABLE_JSON})", "nn_mem"),
                      (f"the network weights ({NET_FILE}) of the marching windows", "nn_store")):
        if not any(np.isfinite(c[key]).any() for c in out["cases"].values()):
            raise C.NeedsData(what)
    return out


# ---- drawing ----
def _runs(flags):
    """[(i0, i1, flag)] of the consecutive segments i0..i1 with equal flags."""
    out, i0 = [], 0
    for i in range(1, len(flags) + 1):
        if i == len(flags) or flags[i] != flags[i0]:
            out.append((i0, i - 1, flags[i0]))
            i0 = i
    return out


def draw_series(ax, x, y, qualities, color, marker, ls="-", dodge_pt: float = 0.0, zorder: float = 3.0,
                line: bool = True):
    """One series: a line with a gap at missing values, and a marker per value, open unless the quality is in FILLED.

    dodge_pt shifts the series sideways by that many points, and line=False draws the markers only."""
    fig = ax.figure
    x, y = np.asarray(x, float), np.asarray(y, float)
    clean = np.array([q in FILLED for q in qualities], bool)
    ok = np.isfinite(x) & np.isfinite(y) & (y > 0)
    tr = offset_copy(ax.transData, fig=fig, x=dodge_pt, y=0.0, units="points") if dodge_pt else ax.transData
    idx = np.flatnonzero(ok)
    if idx.size >= 2 and line:
        # a segment joins neighboring grids only, so a missing value leaves a gap
        seg = [b == a + 1 for a, b in zip(idx[:-1], idx[1:])]
        for s0, s1, joined in _runs(seg):
            if joined:
                pts = idx[s0:s1 + 2]
                ax.plot(x[pts], y[pts], color=color, ls=ls, lw=C.LW["data"], zorder=zorder, transform=tr)
    ms = MS * (TRI_SCALE if marker == "^" else 1.0)
    for cl in (True, False):
        m = ok & (clean == cl)
        if m.any():
            kw = dict(ls="none", marker=marker, color=color, mec=color, zorder=zorder + 0.2, transform=tr)
            kw.update(dict(mfc=color, ms=ms) if cl else dict(mfc="white", mew=C.OPEN_MEW, ms=C.open_ms(ms)))
            ax.plot(x[m], y[m], **kw)


def _grid_axis(ax, grids):
    """Log x axis with a labeled tick at each grid."""
    g = sorted(float(v) for v in grids if np.isfinite(v))
    ax.set_xscale("log")
    ax.set_xlim(g[0] / X_PAD, g[-1] * X_PAD)
    ax.xaxis.set_major_locator(mpl.ticker.FixedLocator(g))
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel(r"Grid $N_\mathrm{pts}$ [-]")


def handles():
    """Legend entries: the solvers by color, the parts of the cost by line style, and the cases by marker."""
    return [C.sample("iLES", color=ILES_COLOR, marker=ILES_MARKER, ms=MS * TRI_SCALE),
            C.sample(C.SOLVER_LABELS["chain"], color=NN_COLOR),
            C.sample("train+evaluation"), C.sample("evaluation", ls=EVAL_LS),
            C.sample(CASE_WORDS["single"], ls="none", marker=MARKERS["single"], ms=MS),
            C.sample(CASE_WORDS["mm"], ls="none", marker=MARKERS["mm"], ms=MS)]


def _legend_ncol(fig, hs):
    """LEGEND_NCOL if the legend then fits into one row on the canvas, else 3."""
    leg = fig.legend(handles=hs, ncol=min(LEGEND_NCOL, len(hs)), loc="upper center")
    fig.canvas.draw()
    w = leg.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    leg.remove()
    pad = 2.0 * C.GRID_PADS["pad"] * mpl.rcParams["font.size"] / 72.0
    return min(LEGEND_NCOL, len(hs)) if w <= fig.get_size_inches()[0] - pad else 3


def merges(y, ref):
    """True if the values y lie within LINE_MERGE_DEC decades of ref on every grid that has both."""
    y, ref = np.asarray(y, float), np.asarray(ref, float)
    both = np.isfinite(y) & np.isfinite(ref) & (y > 0) & (ref > 0)
    return bool(both.any()) and bool(np.all(np.abs(np.log10(y[both] / ref[both])) <= LINE_MERGE_DEC))


def _in_view_ticks(ax):
    """Drop the major ticks of a log y axis beyond the limits."""
    lo, hi = sorted(ax.get_ylim())
    locs = [float(v) for v in ax.yaxis.get_major_locator()() if lo * (1 - 1e-9) <= v <= hi * (1 + 1e-9)]
    ax.yaxis.set_major_locator(mpl.ticker.FixedLocator(locs))


def draw_resources(ax_mem, ax_sto, res):
    """Peak memory and storage against the grid: one series of the iLES for both interfaces, one per marching solver.

    A series on top of the one drawn before it (merges) shows its markers only."""
    g = res["npts"]
    il = res["iles"]
    draw_series(ax_mem, g, il["mem"], il["mem_q"], ILES_COLOR, ILES_MARKER, "-", dodge_pt=-ROW2_DODGE_PT, zorder=3.4)
    draw_series(ax_sto, g, il["store"], il["store_q"], ILES_COLOR, ILES_MARKER, "-", dodge_pt=-ROW2_DODGE_PT,
                zorder=3.4)
    dodge = {"mm": 0.0, "single": ROW2_DODGE_PT}
    for ax, key in ((ax_mem, "nn_mem"), (ax_sto, "nn_store")):
        lines = []  # series drawn with a line so far
        for case in CASES:
            c = res["cases"][case]
            own = not any(merges(c[key], prev) for prev in lines)
            if own:
                lines.append(c[key])
            draw_series(ax, g, c[key], c[f"{key}_q"], NN_COLOR, MARKERS[case], "-", dodge_pt=dodge[case], zorder=3.0,
                        line=own)
    for ax in (ax_mem, ax_sto):
        _grid_axis(ax, g)
    mems = [il["mem"]] + [res["cases"][c]["nn_mem"] for c in CASES]
    stores = [il["store"]] + [res["cases"][c]["nn_store"] for c in CASES]
    C.set_log_lim(ax_mem, mems, quarter=False)
    C.set_log_lim(ax_sto, stores, quarter=False)
    for ax in (ax_mem, ax_sto):
        _in_view_ticks(ax)
    ax_mem.set_ylabel(MEM_LABEL)
    ax_sto.set_ylabel(rf"Storage to $t/\tau_0 = {HORIZON / C.TAU0_DEFAULT:.2f}$ [MB]")


def _stretch_row(fig, row, left, right):
    """Spread the two panels of the bottom row from the left edge of left to the right edge of right.

    Two passes, because the tick labels may change with the width."""
    k = fig.dpi / 72.0
    wp = float(fig._rt_pads["w_pad"]) * float(mpl.rcParams["font.size"]) * k
    W = fig.bbox.width
    for _ in range(2):
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        x0, x1 = left.bbox.x0, right.bbox.x1
        a, b = row
        gap = max(0.0, a.get_tightbbox(r).x1 - a.bbox.x1) + max(0.0, b.bbox.x0 - b.get_tightbbox(r).x0) + wp
        w = 0.5 * (x1 - x0 - gap)
        for ax, xa in ((a, x0), (b, x0 + w + gap)):
            p = ax.get_position()
            ax.set_position([xa / W, p.y0, w / W, p.height])
            ax.set_in_layout(True)  # set_position takes the panel out of the layout
    fig.canvas.draw()


def draw_cost(cases, res):
    """The figure of load_cost and load_resources: the costs and their ratio (top), memory and storage (bottom)."""
    C.use_style()
    fig, grid = plt.subplots(2, 3, figsize=SIZE)
    ax_s, ax_m, ax_r = grid[0]
    ax_mem, ax_sto, ax_none = grid[1]
    ax_none.set_visible(False)
    axs = [ax_s, ax_m, ax_r]
    ax_m.sharey(ax_s)
    for ax, case in ((ax_s, "single"), (ax_m, "mm")):
        s = cases[case]
        draw_series(ax, s["npts"], s["iles_allin"], s["iles_q"], ILES_COLOR, ILES_MARKER, "-", dodge_pt=-DODGE_PT,
                    zorder=2.6)
        draw_series(ax, s["npts"], s["nn_allin"], s["nn_allin_q"], NN_COLOR, MARKERS[case], "-", dodge_pt=DODGE_PT,
                    zorder=3.0)
        draw_series(ax, s["npts"], s["nn_eval"], s["nn_eval_q"], NN_COLOR, MARKERS[case], EVAL_LS, dodge_pt=DODGE_PT,
                    zorder=2.8)
        C.panel_title(ax, CASE_WORDS[case])
    for case, dodge in zip(CASES, (DODGE_PT, -DODGE_PT)):
        s = cases[case]
        draw_series(ax_r, s["npts"], s["ratio"], s["ratio_q"], NN_COLOR, MARKERS[case], "-", dodge_pt=dodge,
                    zorder=3.0)
    grids = np.unique(np.concatenate([cases[c]["npts"] for c in CASES]))
    for ax in axs:
        _grid_axis(ax, grids)
    costs = [cases[c][k] for c in CASES for k in ("iles_allin", "nn_allin", "nn_eval")]
    C.set_log_lim(ax_s, costs)
    ax_m.tick_params(labelleft=False)
    ratios = [cases[c]["ratio"] for c in CASES]
    C.set_log_lim(ax_r, ratios + [[1.0]])
    for ax in (ax_s, ax_r):  # ax_m shares the ticks of ax_s
        _in_view_ticks(ax)
    ax_s.set_ylabel(rf"Cost to $t/\tau_0 = {HORIZON / C.TAU0_DEFAULT:.2f}$ [core-hr]")
    ax_r.set_ylabel("Cost ratio [-]")
    ax_r.axhline(1.0, color=C.ref_color(ax_r), ls=LEVEL_LS, lw=C.LW["ref"], gid="ref", zorder=1.5)
    draw_resources(ax_mem, ax_sto, res)
    hs = handles()
    C.finish_grid(fig, axs + [ax_mem, ax_sto], handles=hs, ncol=_legend_ncol(fig, hs), gaps="rows")
    C.label_level(ax_r, 1.0, LEVEL_TEXT)
    C.relayout(fig)
    _stretch_row(fig, (ax_mem, ax_sto), ax_s, ax_r)
    return fig


def fig_cost(ctx):
    """Cost to the horizon, peak memory, and storage of both solvers against the grid, and the ratio of the costs."""
    table = read_table()
    cases = load_cost(table)
    return draw_cost(cases, load_resources(cases, table))


FIGURES = {"supp/cost": fig_cost}
