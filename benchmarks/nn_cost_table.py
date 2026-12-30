"""Cost of every neural-solver training, from the timings of the cost class and the event counts of the training.

    python benchmarks/nn_cost_table.py [--out results/bench/nn/cost_table.json]

Reads the counts of nn_counts.py, the plan of nn_plan.py, and the timings of nn_bench.py. Also writes the costs to
cost_table.csv and the seconds per snapshot of the evaluation to inference_table.csv.
"""
from __future__ import annotations

import argparse
import statistics as st
from pathlib import Path

import nn_common as NC
from bench_common import check_others, judge, load, read_json, rel, rnd, write_csv, write_json

COMP = ("step_s", "post_draw_excess_s", "post_net_draw_excess_s", "draw0_s", "draw_lhs_s", "draw_rad_ic_s",
        "draw_rad_net_s", "ckpt_s", "log_s", "gn_s", "setup_s", "final_s", "lbfgs_s_per_iter")
SOLVER_PARTS = ("steps", "redraws", "draw0", "gradnorm", "lbfgs", "bo_timing")  # parts of the optimization alone
COLUMNS = ("path", "role", "status", "class", "basis", "quality", "threads", "epochs", "lbfgs_iters", "step_s",
           "s_per_epoch_allin", "wall_h", "core_h")
INFERENCE_COLUMNS = ("net", "t", "window", "N", "points", "threads", "mode", "s_per_snapshot", "points_per_s",
                     "quality", "file")


# ---- timings ----
def read_repeat(path: Path):
    """Contents of a bench.json, with the name, the drift, and the failed checks of the repeat."""
    r = read_json(path)
    others, plan = max(r["fit"]["load"]["other_cores"], r["probe_load"]["other_cores"]), r["plan_entry"]
    failed = check_others(others)
    if r["epochs"] < plan["epochs"] or r["threads"] != plan["threads"]:
        failed.append("fewer epochs or other threads than planned")
    return {**r, "name": path.parent.name, "drift": r["summary"]["step_drift_first_last_third"], "failed": failed}


def _med(values):
    v = [x for x in values if x is not None]
    return st.median(v) if v else None


def class_components(reps):
    """Timings of one class in s, medians over the repeats. The step of a repeat is the mean over the steady epochs,
    which holds the SOAP preconditioner updates at their frequency."""
    S = [r["summary"] for r in reps]

    def draw(kind):
        return _med([d["wall_s"] for r in reps for d in r["draws"] if d["kind"] == kind and d["phase"] == "fit"]
                    + [p["wall_s"] for r in reps for p in r["probe_draws"] if p["kind"] == kind])

    def net_draw(key):  # mean of the probes with the benchmark network and with the final one of the training
        v = [[p[key] for p in r["probe_draws"] if p["kind"] == "draw_rad_net" and p[key] is not None] for r in reps]
        return _med(st.fmean(x) for x in v if x)

    return {"step_s": _med(s["step_s"]["mean"] for s in S),
            "post_draw_excess_s": _med(s["post_draw_step_excess_s"] for s in S),
            "post_net_draw_excess_s": net_draw("excess_s"),
            "draw0_s": draw("draw0"), "draw_lhs_s": draw("draw_lhs"), "draw_rad_ic_s": draw("draw_rad_ic"),
            "draw_rad_net_s": net_draw("wall_s"),
            "ckpt_s": _med(s["wall_s"] for r in reps for s in r["checkpoints"]["samples"]),
            "log_s": _med(x["wall_s"] for r in reps for x in r["logs"]),
            "gn_s": _med((s["gradnorm_update_s"] or {}).get("median") for s in S),
            "setup_s": _med(r["build"]["setup_s"] for r in reps), "final_s": _med(r["fit"]["final_s"] for r in reps),
            "lbfgs_s_per_iter": _med(x["s_per_iter"] for r in reps for x in r["lbfgs"] if x["iters"]),
            "cpu_per_wall": _med(s["cpu_per_wall"] for s in S),
            "peak_working_set_MB": max(r["memory"]["after_fit"]["peak_working_set_MB"] for r in reps)}


def derive(family, k, timed):
    """(timings, basis) of chain window k from two or more timed windows k >= 1 of the family ({k: timings}). Linear in
    k between two of them, and outside their range on the least-squares line, since the last two alone can run against
    the trend."""
    ks = sorted(timed)
    inside = ks[0] < k < ks[-1]
    if inside:
        ks = [max(j for j in ks if j < k), min(j for j in ks if j > k)]
        basis = f"derived: linear in k between measured windows {ks[0]} and {ks[1]} of {family}"
    else:
        basis = (f"derived: extrapolated in k along the least-squares line through measured windows "
                 f"{', '.join(map(str, ks))} of {family}")
    out = {}
    for n in COMP:
        p = [(j, timed[j][n]) for j in ks if timed[j][n] is not None]
        if len(p) < 2:
            out[n] = p[0][1] if p else None
        elif inside:
            (j0, a), (j1, b) = p
            out[n] = a + (k - j0) / (j1 - j0) * (b - a)
        else:
            mj, mv = st.fmean([j for j, _ in p]), st.fmean([v for _, v in p])
            out[n] = mv + sum((j - mj) * (v - mv) for j, v in p) / sum((j - mj) ** 2 for j, _ in p) * (k - mj)
    return out, basis


def timings(base: Path, counts, plan):
    """{class id: basis, quality, reasons, repeats, and components} of the cost classes. A class without a timing has no
    components, unless it is a chain window that can be derived from the timed windows of the family."""
    planned = {b["id"]: b["repeats"] for b in plan["benchmarks"]}
    out, families = {}, {}
    for cid, c in counts["classes"].items():
        reps = [read_repeat(f) for f in sorted((base / cid).glob("rep[0-9]/bench.json"))]
        out[cid] = {"basis": "not timed", "quality": None, "quality_why": [], "repeats": [], "components": None}
        if reps:
            used, quality, why = judge(reps, planned.get(cid, 1))
            out[cid] = {"basis": "measured", "quality": quality, "quality_why": why,
                        "repeats": [{"name": r["name"], "step_s": rnd(r["summary"]["step_s"]["mean"]),
                                     "drift": rnd(r["drift"], 5), "failed": r["failed"]} for r in reps],
                        "components": class_components(used)}
            if c["window"]:
                families.setdefault(c["family"], {})[c["window"]] = out[cid]["components"]
    for cid, c in counts["classes"].items():
        timed = families.get(c["family"], {})
        if out[cid]["components"] is None and c["window"] and len(timed) >= 2:
            comp, basis = derive(c["family"], c["window"], timed)
            out[cid].update(basis=basis, quality="flagged", quality_why=["this window was not timed"], components=comp)
    return out


def inference_rows(base: Path):
    """One row per network, time, grid, thread count, and mode of the timings in base/inference."""
    rows = []
    for f in sorted((base / "inference").glob("infer_t*.json")):
        d = read_json(f)
        others = d["load"]["other_cores"]
        _, quality, why = judge([{"name": f.stem, "drift": None, "failed": check_others(others)}], 1)
        rows += [{"net": r["net"], "t": r["t"], "window": r["window"], "N": r["N"], "points": r["points"],
                  "threads": d["threads"], "mode": mode, "s_per_snapshot": r[mode]["s_per_snapshot"],
                  "points_per_s": r[mode]["points_per_s"], "quality": quality, "other_cores": others,
                  "why": "; ".join(why), "file": rel(f)}
                 for r in d["rows"] for mode in ("cold", "warm", "single") if mode in r]
    return rows


# ---- cost of a training ----
def entry_cost(e, comp):
    """(solver, total, parts): wall times in s of one training. A redraw counts with the excess of the step after it,
    and a trial of the Bayesian optimization with the epochs that set the length."""
    s, g = e["schedule"], {n: comp[n] or 0.0 for n in COMP}
    # without a timing of the 'net' band, the draw with the 'ic' band stands in
    net = g["draw_rad_ic_s"] if comp["draw_rad_net_s"] is None else g["draw_rad_net_s"]
    net_excess = g["post_draw_excess_s"] if comp["post_net_draw_excess_s"] is None else g["post_net_draw_excess_s"]
    parts = {"steps": s["epochs"] * g["step_s"],
             "redraws": (s["draw_lhs"] * g["draw_lhs_s"] + s["draw_rad_ic"] * g["draw_rad_ic_s"]
                         + s["draw_rad_net"] * net + (s["draw_lhs"] + s["draw_rad_ic"]) * g["post_draw_excess_s"]
                         + s["draw_rad_net"] * net_excess),
             "draw0": g["draw0_s"], "checkpoints": s["ckpt"] * g["ckpt_s"], "logs": s["log"] * g["log_s"],
             "gradnorm": s["gradnorm"] * g["gn_s"], "setup_final": g["setup_s"] + g["final_s"],
             "lbfgs": s["lbfgs_iters"] * g["lbfgs_s_per_iter"],
             "bo_timing": e.get("bo_timing_epochs", 0) * g["step_s"]}
    return sum(v for k, v in parts.items() if k in SOLVER_PARTS), sum(parts.values()), parts


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--bench-base", type=Path, default=NC.BENCH, help="folder of the timings (default results/bench/nn)")
    p.add_argument("--counts", default=NC.BENCH / "production_counts.json")
    p.add_argument("--plan", default=NC.BENCH / "plan.json")
    p.add_argument("--out", type=Path, default=NC.BENCH / "cost_table.json")
    a = p.parse_args()
    counts = load(a.counts, "nn_counts.py")
    T = timings(a.bench_base, counts, load(a.plan, "nn_plan.py"))
    if not any(t["components"] for t in T.values()):
        raise SystemExit(f"no timings in {a.bench_base}: make those of {a.plan} first")
    rows = []
    for e in counts["entries"]:
        if e["status"] == "copy":
            continue
        t, E = T[e["class"]], e["schedule"]["epochs"]
        row = {**{k: e[k] for k in ("path", "role", "status", "class", "threads")}, "basis": t["basis"],
               "quality": t["quality"], "epochs": E, "lbfgs_iters": e["schedule"]["lbfgs_iters"]}
        if t["components"]:
            _, total, parts = entry_cost(e, t["components"])
            row.update(step_s=t["components"]["step_s"], s_per_epoch_allin=total / E, wall_h=total / 3600.0,
                       core_h=total * e["threads"] / 3600.0, parts_s=parts)
        rows.append(row)
    inference = inference_rows(a.bench_base)
    write_json(a.out, classes=T, entries=rows, inference=inference)
    write_csv(a.out.with_suffix(".csv"), COLUMNS, rows)
    write_csv(a.out.with_name("inference_table.csv"), INFERENCE_COLUMNS, inference)
    kinds = [t["basis"].split(":")[0] for t in T.values()]
    print(f"cost classes: {', '.join('%d %s' % (kinds.count(k), k) for k in ('measured', 'derived', 'not timed'))}")
    print(f"written {a.out}, {a.out.with_suffix('.csv').name}, and inference_table.csv")


if __name__ == "__main__":
    main()
