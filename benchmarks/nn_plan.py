"""Write the benchmark plan of the neural solver with the cost classes to time, their sources, epochs, and repeats.

    python benchmarks/nn_plan.py [--out results/bench/nn/plan.json]

Reads production_counts.json of nn_counts.py. Every entry of the plan holds the command of a repeat.
"""
from __future__ import annotations

import argparse
import statistics as st

import nn_common as NC
from bench_common import load, read_json, write_json

W = 4  # warm-up epochs, the default of nn_bench.py --warmup
WARMUP_S = 120  # seconds, until the clocks have settled at their sustained level
TIMED_OVER_LOGGED = 2.7 / (21251.0 / 6000.0)  # expected s per epoch of a timing over the logged one of a training
ROLE_ORDER = ("forward_chain", "inverse_iles", "twin", "inverse_twin_arm", "chain_experiment", "single", "study",
              "bo_trial", "inverse_other")
CMD = "OMP_NUM_THREADS={t} python benchmarks/nn_bench.py {sub}"
INFER_RATE = 1.0e5  # assumed points per second and network pass at 1 thread, for the expected minutes


def priority(roles):
    """Rank of a class, set by the most important role among the trainings: 1 is timed first, 3 last."""
    if {"forward_chain", "inverse_iles"} & set(roles):
        return 1
    return 2 if {"chain_experiment", "twin", "inverse_twin_arm"} & set(roles) else 3


def make_entry(cid, cls, entries, alt_entries, prio, reps):
    """Plan entry of one class: source folders, epochs, repeats, expected minutes, and the command of a repeat."""
    k, thr, sig = cls["window"], cls["threads"], cls["signature"]
    logged = st.median(e["logged_s"] / e["schedule"]["epochs"] for e in entries if e["status"] == "finished")
    s_ep = logged * TIMED_OVER_LOGGED
    R = int(sig["R"]) or 40
    gn = sig["weighting"].startswith("gn")
    # two redraw periods after the warm-up, and one gradnorm update
    e_min = 2 * R + W + 1
    if gn:
        e_min = max(e_min, int(sig["weighting"][2:]) + W + 1)
    # rough cost of a redraw and of the setup, for the expected minutes
    rad = sig["sampler"] == "rad"
    draw = (3.0 * s_ep * (1.0 + 0.5 * k)) if rad else 0.2 * s_ep
    if sig.get("inverse"):
        draw *= 1.2
    setup = 15.0 + (45.0 if sig.get("inverse") else 0.0) + 3.0 * k

    def minutes(E):
        n_draw = E // R + 2
        return (setup + E * s_ep + n_draw * draw + 1.0) / 60.0
    E = 3 * R if (3 * R >= e_min and minutes(3 * R) <= 6.0) else e_min
    srcs = []
    for e in sorted(entries, key=lambda e: (ROLE_ORDER.index(e["role"]), e["path"])) + alt_entries:
        item = {"source": e["chain"] or e["path"], "window": e["window"], "production_threads": e["threads"]}
        if e["status"] != "copy" and item not in srcs:
            srcs.append(item)
    kind_run = "inverse" if sig.get("inverse") else ("chain_window" if k else "single")
    extra = {"train.lbfgs_iters": 50} if sig["lbfgs"] else {}
    m = minutes(E) + (50 * 2.0 * s_ep / 60.0 if extra else 0.0)
    ent = {"id": cid, "kind": "train", "kind_run": kind_run, "priority": prio, "threads": thr, "epochs": E,
           "repeats": reps, "source": srcs[0]["source"], "window": k or srcs[0]["window"], "sources": srcs,
           "extra_overrides": extra, "expected_s_per_epoch": round(s_ep, 3),
           "expected_minutes_per_repeat": round(m, 1), "expected_minutes": round(m * reps, 1),
           "runs_covered": [e["path"] for e in entries],
           "command": CMD.format(t=thr, sub=f"train --class {cid} --rep 1 --warmup-s {WARMUP_S}")}
    if extra:
        ent["note"] = ("L-BFGS class: the stage is cut to one chunk of 50 iterations (train.lbfgs_iters = 50, an intended "
                       "difference of this class) to time an iteration; production ran " +
                       ", ".join(str(e["schedule"]["lbfgs_iters"]) for e in entries) + " iterations")
    return ent


def build(counts):
    classes, by_class, fams = counts["classes"], {}, {}
    for e in counts["entries"]:
        by_class.setdefault(e["class"], []).append(e)
    for cid, c in classes.items():
        if cid != "fit_seed_t1":
            fams.setdefault(c["family"], {})[c["window"]] = cid
    plan, derived = [], []
    for fam, ks in sorted(fams.items()):
        kk = sorted(ks)
        forward = any("forward_chain" in classes[cid]["roles"] for cid in ks.values())
        # all windows of a forward chain are timed, of other chains only 0, 1, and the deepest (the rest: linear in k)
        chain = kk != [0]
        if chain and not forward:
            measure = sorted({kk[0], min(1, kk[-1]), kk[-1]} & set(kk))
        else:
            measure = kk
        # two repeats at priority 1: windows 0 and 1, the deepest of the family, and the deepest of each forward chain
        deep_fc = {}
        for k in kk:
            for e in by_class[ks[k]]:
                if e["role"] == "forward_chain":
                    deep_fc[e["chain"]] = max(deep_fc.get(e["chain"], 0), k)
        two = {kk[0], min(1, kk[-1]), kk[-1]} | set(deep_fc.values())
        for k in kk:
            cid = ks[k]
            c = classes[cid]
            prio = priority(c["roles"])
            if k not in measure:
                lo = max(m for m in measure if m < k)
                hi = min(m for m in measure if m > k)
                derived.append({"id": cid, "family": fam, "window": k, "priority": prio,
                                "rule": f"linear in k between measured windows {lo} and {hi} of {fam}",
                                "runs_covered": [e["path"] for e in by_class[cid]]})
                continue
            if prio == 1:
                reps = 2 if (k in two or not chain) else 1
            else:
                reps = 1
            # the benchmark sets the thread count, so a training at another thread count can also be the source
            alt = [e for fam2, ks2 in fams.items() if fam2 != fam and fam2.rsplit("_", 1)[0] == fam.rsplit("_", 1)[0]
                   and k in ks2 for e in by_class[ks2[k]]]
            plan.append({**make_entry(cid, c, by_class[cid], alt, prio, reps), "family": fam})
    plan.sort(key=lambda b: (b["priority"], b["id"]))
    # inference
    nets = [{"id": "nl05_chain_w5", "type": "chain", "source": "results/growth/nl05_chain_w5", "times": [2.5, 27.5],
             "note": "single-mode forward chain, 6 windows of 5 time units: t = 2.5 in window 0 and t = 27.5 in "
                     "window 5 (recursion over 5 earlier windows when cold). The cost table interpolates windows 1-4 "
                     "linearly in k between the two"},
            {"id": "nl05_chain_w20", "type": "chain", "source": "results/growth/nl05_chain_w20", "times": [10.0, 90.0],
             "note": "single-mode forward chain, 5 windows of 20 time units: t = 10 in window 0, t = 90 in window 4 "
                     "(recursion over 4 earlier windows when cold)"},
            {"id": "mm_chain", "type": "chain", "source": "results/growth/mm_chain", "times": [2.5, 27.5],
             "note": "multi-mode forward chain, 6 windows of 5 time units: window 0 and window 5"},
            {"id": "inv_iles_N560", "type": "inverse",
             "source": "results/inverse/inv_field_n0_s0_local_pyranda-RT_2D_N560_hard_ti-linear_reg0", "times": [10.0],
             "note": "inverse network trained on the iLES N560 fields (hard map with the recovered interface)"}]
    Ns = [140, 280, 560, 1120]
    # no 'warm' repeats at N = 1120: the 27 batches exceed the 8 point sets that a chain window caches
    reps = {"140": {"cold": 3, "warm": 2, "single": 5}, "280": {"cold": 3, "warm": 2, "single": 5},
            "560": {"cold": 2, "warm": 2, "single": 3}, "1120": {"cold": 2, "warm": 0, "single": 2},
            "default": {"cold": 2, "warm": 0, "single": 2}}
    speed = {1: 1.0, 2: 1.8, 4: 2.8}  # against 1 thread, for the expected minutes
    infer_entries = []
    for t in (1, 2, 4):
        sec = 0.0
        for net in nets:
            edges = (read_json(NC.ROOT / net["source"] / "chain.json") or {}).get("windows", [0.0, 1e9])
            for tt in net["times"]:
                k = 0 if net["type"] != "chain" else sum(1 for e in edges[1:-1] if e <= tt)
                for N in Ns:
                    pts = (7 * N // 5) * N
                    r = reps[str(N)]
                    if net["type"] == "chain":
                        n_eval = r["cold"] * (k + 1) + r["warm"]
                    else:
                        n_eval = r["single"]
                    sec += n_eval * pts / (INFER_RATE * speed[t])
            sec += 20.0
        infer_entries.append({"id": f"infer_t{t}", "kind": "infer", "priority": 1, "threads": t, "repeats": 1,
                              "expected_minutes_per_repeat": round(sec / 60.0, 1), "expected_minutes": round(sec / 60.0, 1),
                              "command": CMD.format(t=t, sub=f"infer --threads {t}"),
                              "what": "evaluate_fields of the primitive fields at one time on D.grid(phys, N), "
                                      "N = 140, 280, 560, 1120, for each network and time of 'inference'"})
    plan = plan + infer_entries
    tot = {}
    for b in plan:
        tot[b["priority"]] = tot.get(b["priority"], 0.0) + b["expected_minutes"]
    return {"rules": {"warmup_epochs": W, "E": "3R if under ~6 min, else 2R+W+1 (gradnorm: >= gradnorm_every+W+1)"},
            "expected_minutes_by_priority": {str(k): round(v, 1) for k, v in sorted(tot.items())},
            "expected_minutes_cumulative": {str(p): round(sum(v for k, v in tot.items() if k <= p), 1)
                                            for p in sorted(tot)},
            "benchmarks": plan, "derived": derived,
            "inference": {"networks": nets, "N": Ns, "repeats": reps}}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--counts", default=str(NC.BENCH / "production_counts.json"))
    p.add_argument("--out", default=str(NC.BENCH / "plan.json"))
    a = p.parse_args()
    out = build(load(a.counts, "nn_counts.py"))
    write_json(a.out, **out)
    n_tr = sum(1 for b in out["benchmarks"] if b["kind"] == "train")
    print(f"{n_tr} training benchmarks, {len(out['derived'])} derived classes, "
          f"{sum(1 for b in out['benchmarks'] if b['kind'] == 'infer')} inference timings -> {a.out}")
    print("expected minutes by priority:", out["expected_minutes_by_priority"], "cumulative:",
          out["expected_minutes_cumulative"])
    for b in out["benchmarks"]:
        if b["kind"] == "train":
            print(f"  P{b['priority']} {b['id']:58s} E{b['epochs']:4d} x{b['repeats']} t{b['threads']} "
                  f"{b['expected_minutes_per_repeat']:5.1f} min  src {b['source']}"
                  f"{'' if not b['window'] else ' w' + str(b['window'])}")


if __name__ == "__main__":
    main()
