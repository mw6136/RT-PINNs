"""List the epochs, threads, schedule, logged time, and cost class of every finished neural-solver training in results/.

    python benchmarks/nn_counts.py [--out results/bench/nn/production_counts.json]

An entry is a single training, an inverse problem, a trial of the Bayesian optimization, or one window of a chain.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import nn_common as NC
from bench_common import write_json

# every window of these chains is timed: single mode with windows of 5 and of 20 time units, and multi-mode
FORWARD_CHAINS = ("nl05_chain_w5", "nl05_chain_w20", "mm_chain")
TWINS = ("lin05_hardp0", "nl05_hardp0_unif_t20")  # forward networks that serve as the truth of inverse problems


def _arms():
    """Folders of the inverse arms, parsed from rtpinn/figs/arms.py without importing the figure code."""
    src = (NC.CODE / "rtpinn" / "figs" / "arms.py").read_text(encoding="utf-8")
    return set(re.findall(r'_arm\("\w+",\s*"([^"]+)"', src))


def _entry(d: Path, group: str, role: str, chain=None, window=None):
    """Record of the training in folder d, or None if it has not finished."""
    inverse = group == "inverse"
    rep = NC.read_json(d / ("inverse_report.json" if inverse else "summary.json"))
    if rep is None:
        print(f"left out, not finished: {NC.rel(d)}")
        return None
    saved = NC.read_json(d / "config.json")
    cfg = NC.full_cfg_dict(saved)
    icfg = NC.full_icfg(NC.read_json(d / "inverse_config.json")) if inverse else None
    sig, thr = NC.signature(cfg, icfg, rep.get("n_obs")), int(cfg["train"].get("threads") or 0)
    lbfgs = 0 if inverse else int(rep.get("lbfgs_iters") or 0)
    rec = {"path": NC.rel(d), "group": group, "role": role, "chain": chain, "window": window, "threads": thr,
           "status": "finished", "family": NC.family_id(sig, thr), "class": NC.class_id(sig, thr, window or 0),
           "signature": sig, "schedule": NC.schedule_counts(saved, int(rep["epochs"]), lbfgs),
           "logged_s": rep["wall_s"]}
    fs = NC.read_json(d / "fit_schedule.json")
    if fs:
        rec["bo_timing_epochs"] = int(fs.get("timed_epochs", 10)) + 2  # plus the 2 warm-up epochs of fit_schedule
    return rec


def chain_entries(d: Path, role: str, seen: dict):
    """Records of the windows of chain d. `seen` maps the hash of the outputs of a window to the path."""
    out = []
    for wd in sorted(d.glob("w[0-9][0-9]")):
        rec = _entry(wd, "growth", role, NC.rel(d), int(wd.name[1:]))
        if rec is None:
            continue
        out.append(rec)
        if (wd / "seed.json").exists():  # fitted by regression to iLES fields with 1 thread, not to the equations
            rec.update({"role": "fit_seed", "threads": 1, "family": "fit_seed_t1", "class": "fit_seed_t1"})
            continue
        # a byte copy of a window of another chain is counted once, at the original
        h = NC.sha256_file(wd / "summary.json") + NC.sha256_file(wd / "log.csv")
        if seen.setdefault(h, rec["path"]) != rec["path"]:
            rec.update(status="copy", copy_of=seen[h])
    return out


def collect():
    """Records of all trainings in results/growth, runs, inverse, and bayesopt."""
    def folders(parent):
        return sorted(p for p in (NC.RES / parent).iterdir() if (p / "config.json").exists())
    entries, seen, arms = [], {}, _arms()
    growth = folders("growth")
    # oldest first, so that the original of a copied window comes before the copy
    for d in sorted((p for p in growth if (p / "chain.json").exists()),
                    key=lambda p: ((p / "config.json").stat().st_mtime, p.name)):
        entries += chain_entries(d, "forward_chain" if d.name in FORWARD_CHAINS else "chain_experiment", seen)
    entries += [_entry(d, "growth", "twin" if d.name in TWINS else "single") for d in growth
                if not (d / "chain.json").exists()]
    entries += [_entry(d, "runs", "study") for d in folders("runs")]
    # the folder name decides first, since arms.py lists the inverse problems with iLES truth as well
    entries += [_entry(d, "inverse", "inverse_iles" if "pyranda-" in d.name else
                       "inverse_twin_arm" if d.name in arms else "inverse_other") for d in folders("inverse")]
    for search in sorted((NC.RES / "bayesopt").glob("*/runs")):
        entries += [_entry(d, "bayesopt", "bo_trial") for d in folders(search)]
    return [e for e in entries if e]


def classes_of(entries):
    """{class id: family, window, threads, signature, and the roles of the trainings}"""
    out = {}
    for e in entries:
        c = out.setdefault(e["class"], {"family": e["family"], "window": e["window"] or 0, "threads": e["threads"],
                                        "signature": e["signature"], "roles": []})
        c["roles"] = sorted({*c["roles"], e["role"]})
    return dict(sorted(out.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=str(NC.BENCH / "production_counts.json"))
    a = p.parse_args()
    entries = collect()
    classes = classes_of(entries)
    write_json(a.out, classes=classes, entries=entries)
    print(f"{len(entries)} trainings and windows ({sum(e['status'] == 'copy' for e in entries)} of them copies), "
          f"{len(classes)} cost classes\nwritten {a.out}")


if __name__ == "__main__":
    main()
