"""Time the training of a cost class (train) or the evaluation of the trained networks (infer), as listed in plan.json.

    OMP_NUM_THREADS=T python benchmarks/nn_bench.py train --class ID --rep K --warmup-s 120
    OMP_NUM_THREADS=T python benchmarks/nn_bench.py infer --threads T
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn_common as NC  # noqa: E402

ALLOWED = {"train.epochs", "name", "train.threads", "out_root"}  # keys that may differ from the production training


# ---- machine state ----
def _busy(ct):
    # on Windows, `system` already holds the interrupt and DPC time
    return ct.user + ct.system


class LoadMeter:
    """CPU cores used by all other processes over an interval: busy time of the system minus that of this process."""

    def __init__(self):
        import psutil
        self.ps = psutil
        self.p = psutil.Process()

    def start(self):
        self.t0, self.s0 = time.perf_counter(), _busy(self.ps.cpu_times())
        c = self.p.cpu_times()
        self.c0 = c.user + c.system
        return self

    def stop(self):
        dt = time.perf_counter() - self.t0
        busy = _busy(self.ps.cpu_times()) - self.s0
        c = self.p.cpu_times()
        own = c.user + c.system - self.c0
        return {"wall_s": dt, "system_busy_cores": busy / dt if dt > 0 else None, "own_cores": own / dt if dt > 0 else None,
                "other_cores": (busy - own) / dt if dt > 0 else None}


def machine_info():
    import torch
    info = {"machine": NC.MACHINE, "platform": platform.platform(), "python": sys.version.split()[0],
            "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"), "logical_cpus": os.cpu_count()}
    try:
        import psutil
        b = psutil.sensors_battery()
        info["power_plugged"] = None if b is None else bool(b.power_plugged)
        f = psutil.cpu_freq()
        info["cpu_freq_mhz"] = None if f is None else {"current": f.current, "max": f.max}
    except Exception:                       # noqa: BLE001
        pass
    return info


def peak_mem():
    try:
        import psutil
        m = psutil.Process().memory_info()
        return {"peak_working_set_MB": getattr(m, "peak_wset", 0) / 2 ** 20, "working_set_MB": m.rss / 2 ** 20,
                "private_MB": getattr(m, "private", 0) / 2 ** 20}
    except Exception:                       # noqa: BLE001
        return {}


def _rmtree(p: Path, tries: int = 10):
    """shutil.rmtree with retries, as a sync client or a search indexer may hold a fresh folder for a moment."""
    for i in range(tries):
        try:
            shutil.rmtree(p)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(2.0)


# ---- plan ----
def load_plan(path):
    plan = NC.read_json(path)
    if plan is None:
        raise SystemExit(f"no plan at {path}: run benchmarks/nn_plan.py first")
    return plan, {b["id"]: b for b in plan["benchmarks"]}


# ---- recorder ----
class Recorder:
    """Times the parts of every epoch through wrappers around the methods of one trainer, which trains unchanged."""

    def __init__(self, tr, progress_every=10):
        import rtpinn.sampling as S
        self.tr = tr
        self.ep, self.draws, self.saves, self.logs, self.gn, self.icres, self.lbfgs = {}, [], [], [], [], [], []
        self.cur, self.loop_end = None, None
        self.counters = {"net_band_points": 0, "level_band_points": 0}
        self.progress_every = progress_every
        tc = tr.cfg.train
        self.net_on = tc.pde_band == "net" and float(tc.pde_band_frac) > 0
        R = self
        o_points, o_draw, o_save, o_log = tr._points_for_epoch, tr._draw_pde, tr.save, tr._log

        def points(epoch):
            e = int(epoch)
            first = e not in R.ep and R.loop_end is None
            if first:
                R.ep[e] = {"t0": time.perf_counter(), "c0": time.process_time()}
                if R.progress_every and e % R.progress_every == 0:
                    print(f"  epoch {e}", flush=True)
            R.cur = e if first else None  # epoch of the draws made inside this call
            X = o_points(epoch)
            if first:
                R.ep[e]["t_pts"] = time.perf_counter()
            R.cur = None
            return X

        def draw(epoch):
            t0, c0 = time.perf_counter(), time.process_time()
            nb0, lb0 = R.counters["net_band_points"], R.counters["level_band_points"]
            X = o_draw(epoch)
            R.draws.append({"in_epoch": R.cur, "draw_epoch": int(epoch), "kind": R.kind(int(epoch)),
                            "wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                            "net_band_points": R.counters["net_band_points"] - nb0,
                            "level_band_points": R.counters["level_band_points"] - lb0, "phase": R.phase()})
            return X

        def save(name="ckpt.pt"):
            t0 = time.perf_counter()
            out = o_save(name)
            p = tr.run_dir / name
            R.saves.append({"epoch_counter": int(tr.epoch), "name": name, "t": t0, "wall_s": time.perf_counter() - t0,
                            "bytes": p.stat().st_size if p.exists() else None, "phase": R.phase()})
            return out

        def log(epoch, *a, **k):
            t0 = time.perf_counter()
            out = o_log(epoch, *a, **k)
            R.logs.append({"epoch": int(epoch), "t": t0, "wall_s": time.perf_counter() - t0})
            if R.loop_end is None and int(epoch) == int(tr.cfg.train.epochs) - 1:
                R.loop_end = time.perf_counter()
            return out

        tr._points_for_epoch, tr._draw_pde, tr.save, tr._log = points, draw, save, log
        # the optimizer step ends the step time (the LR scheduler stays unwrapped, as checkpoints pickle its attributes)
        o_step = tr.opt.step

        def step(*a, **k):
            out = o_step(*a, **k)
            e = int(tr.epoch)
            if e in R.ep and "t_step" not in R.ep[e]:
                R.ep[e]["t_step"] = time.perf_counter()
            return out
        step._wrapped_by_lr_sched = True  # avoids the scheduler's warning about an overridden step
        tr.opt.step = step
        o_upd = tr.weights.update

        def upd(model, losses):
            t0 = time.perf_counter()
            out = o_upd(model, losses)
            R.gn.append({"epoch": int(tr.epoch), "wall_s": time.perf_counter() - t0})
            return out
        tr.weights.update = upd
        o_lbfgs = tr._lbfgs

        def lbfgs(max_wall_s):
            t0, n0 = time.perf_counter(), int(tr.lbfgs_done)
            out = o_lbfgs(max_wall_s)
            t1 = time.perf_counter()
            io = sum(x["wall_s"] for x in R.saves + R.logs if t0 <= x["t"] <= t1)
            R.lbfgs.append({"wall_s": t1 - t0, "save_log_s": io, "iters": int(tr.lbfgs_done) - n0,
                            "s_per_iter": (t1 - t0 - io) / max(1, int(tr.lbfgs_done) - n0)})
            return out
        tr._lbfgs = lbfgs
        if hasattr(tr, "_resample_ic"):
            o_ric = tr._resample_ic

            def ric(epoch):
                t0 = time.perf_counter()
                out = o_ric(epoch)
                R.icres.append({"epoch": int(epoch), "wall_s": time.perf_counter() - t0})
                return out
            tr._resample_ic = ric
        # count the points of the band searches, which the trainer calls through rtpinn.sampling
        o_netband, o_levelband = S.net_band, S.level_band

        def net_band(phys, Yfn, X, *a, **k):
            def Yc(P):
                R.counters["net_band_points"] += int(P.shape[0])
                return Yfn(P)
            return o_netband(phys, Yc, X, *a, **k)

        def level_band(phys, psi_fn, *a, **k):
            def pc(P):
                R.counters["level_band_points"] += int(P.shape[0])
                return psi_fn(P)
            return o_levelband(phys, pc, *a, **k)
        S.net_band, S.level_band = net_band, level_band

    def phase(self):
        return "fit" if self.loop_end is None else "after"

    def kind(self, epoch):
        tc = self.tr.cfg.train
        if epoch == 0:
            return "draw0"
        if tc.sampler == "lhs":
            return "draw_lhs"
        net = self.net_on and epoch >= int(tc.pde_band_warm)
        return "draw_rad_net" if net else "draw_rad_ic"

    def epochs_table(self, E):
        """One row per epoch: wall time in s to the start of the next epoch (span) and of the parts, and CPU time."""
        rows = []
        keys = sorted(k for k in self.ep if k < E)
        for e in keys:
            r = self.ep[e]
            nxt = self.ep.get(e + 1)
            t_end = nxt["t0"] if nxt else (self.loop_end or r.get("t_step"))
            c_end = nxt["c0"] if nxt else None
            dr = [d for d in self.draws if d["in_epoch"] == e]
            rows.append({"epoch": e, "span_s": (t_end - r["t0"]) if t_end else None,
                         "step_s": (r["t_step"] - r["t_pts"]) if "t_step" in r and "t_pts" in r else None,
                         "draw_s": sum(d["wall_s"] for d in dr), "draw_kind": dr[0]["kind"] if dr else None,
                         "log_s": sum(x["wall_s"] for x in self.logs if x["epoch"] == e),
                         "ckpt_s": sum(s["wall_s"] for s in self.saves if s["epoch_counter"] == e + 1 and s["phase"] == "fit"
                                       and e + 1 < E),
                         "gn_s": sum(g["wall_s"] for g in self.gn if g["epoch"] == e),
                         "cpu_s": (c_end - r["c0"]) if c_end is not None else None})
        return rows


def _stats(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    s = sorted(v)
    q = lambda f: s[min(len(s) - 1, max(0, int(round(f * (len(s) - 1)))))]
    return {"n": len(v), "median": st.median(v), "mean": st.fmean(v), "min": s[0], "max": s[-1], "p10": q(0.1),
            "p90": q(0.9), "stdev": st.pstdev(v) if len(v) > 1 else 0.0}


def warmup_by_time(R, E, warm, warm_s, t_fit0):
    """(warm-up epochs, rule): at least `warm` epochs, and those that start in the first warm_s seconds of the fit,
    until the clocks have settled. The time rule leaves at least max(10, E / 3) epochs in the statistics."""
    w = int(warm)
    why = "%d epochs" % w
    if warm_s and warm_s > 0 and t_fit0 is not None:
        late = [e for e in sorted(R.ep) if e < E and R.ep[e]["t0"] - t_fit0 >= warm_s]
        wt = late[0] if late else E
        cap = max(w, E - max(10, E // 3))
        if wt > cap:
            why = "%d epochs (the %.0f-s warm-up would leave fewer than %d steady epochs: capped)" % (cap, warm_s,
                                                                                                 E - cap)
            wt = cap
        elif wt > w:
            why = "%d epochs (the first %.0f s of the fit)" % (wt, warm_s)
        w = max(w, wt)
    return w, why


def drift(v):
    """(mean of the last third - mean of the first third) / mean of a series in time, None for fewer than 6 values."""
    v = [x for x in v if x is not None]
    if len(v) < 6:
        return None
    n = len(v) // 3
    m = st.fmean(v)
    return (st.fmean(v[-n:]) - st.fmean(v[:n])) / m if m else None


def summarize(rows, R, warm, freeze, warm_why):
    """Statistics in s of the steady epochs, those after the warm-up and after the epochs with frozen IC parameters."""
    steady = [r for r in rows if r["epoch"] >= max(warm, freeze)]
    post = [r for r in steady if r["draw_s"] > 0]
    plain = [r for r in steady if r["draw_s"] == 0 and r["gn_s"] == 0]
    s_plain = _stats([r["step_s"] for r in plain])
    out = {"warmup_epochs": warm, "warmup_rule": warm_why, "steady_epochs": len(steady),
           "step_drift_first_last_third": drift([r["step_s"] for r in plain]),
           "step_s": s_plain,
           "step_all_steady_s": _stats([r["step_s"] for r in steady]),
           "span_s": _stats([r["span_s"] for r in steady]),
           "post_draw_step_s": _stats([r["step_s"] for r in post]),
           "post_draw_step_excess_s": (st.fmean([r["step_s"] for r in post]) - s_plain["mean"]) if post and s_plain else None,
           "gradnorm_update_s": _stats([g["wall_s"] for g in R.gn if g["epoch"] >= warm]) or _stats([g["wall_s"] for g in R.gn]),
           "cpu_per_wall": (sum(r["cpu_s"] for r in steady if r["cpu_s"] is not None)
                            / max(1e-9, sum(r["span_s"] for r in steady if r["cpu_s"] is not None and r["span_s"]))),
           "log_s": _stats([x["wall_s"] for x in R.logs]),
           "warmup_steps_s": [r["step_s"] for r in rows if r["epoch"] < warm]}
    kinds = {}
    for d in R.draws:
        if d["phase"] == "fit":
            kinds.setdefault(d["kind"], []).append(d["wall_s"])
    out["draws_in_fit"] = {k: _stats(v) for k, v in kinds.items()}
    return out


# ---- benchmark trainer ----
def _finished_window(d: Path) -> bool:
    s = NC.read_json(d / "summary.json")
    c = NC.read_json(d / "config.json")
    if not (s and c and (d / "model_final.pt").exists()):
        return False
    if (d / "done.json").exists():
        return True
    return int(s.get("epochs", -1)) >= int(c["train"]["epochs"]) and int(s.get("lbfgs_iters", 0)) >= int(
        c["train"].get("lbfgs_iters", 0))


def source_ready(entry, source):
    """(ok, reason): whether `source` holds the files for a repeat, and for window k the finished windows before."""
    src = NC.ROOT / source
    k = int(entry.get("window") or 0)
    if entry["kind_run"] == "inverse":
        ic = NC.read_json(src / "inverse_config.json")
        if not ((src / "config.json").exists() and ic):
            return False, "config.json / inverse_config.json missing"
        tp = NC.ROOT / ic.get("truth_path", "")
        return (tp.exists(), "ready" if tp.exists() else f"truth {ic.get('truth_path')} missing")
    if k == 0:
        p = (src / "w00" / "config.json") if (src / "chain.json").exists() else (src / "config.json")
        return p.exists(), "ready" if p.exists() else f"{NC.rel(p)} missing"
    for j in range(k):
        if not _finished_window(src / f"w{j:02d}"):
            return False, f"window w{j:02d} not finished"
    p = src / f"w{k:02d}" / "config.json"
    return p.exists(), "ready" if p.exists() else f"{NC.rel(p)} missing (window not started)"


def _bench_cfg(saved, E, threads, name, out_root, extra):
    from rtpinn.config import override
    cfg = NC.run_cfg(saved)
    cfg = override(cfg, **{"train.epochs": int(E), "train.threads": int(threads), **(extra or {})})
    cfg.name, cfg.out_root = name, out_root
    return cfg


def _check_diff(saved, cfg, extra):
    diff = NC.config_diff_full(saved, cfg)
    allowed = ALLOWED | set(extra or {})
    bad = [k for k in diff if k not in allowed]
    fs, fc = NC.flat(NC.full_cfg_dict(saved)), NC.flat(cfg.to_dict())
    rec = {"keys": diff, "values": {k: [fs.get(k), fc.get(k)] for k in diff}, "allowed": sorted(allowed),
           "only_intended": not bad}
    if bad:
        raise RuntimeError(f"benchmark config differs from production in unintended keys {bad}")
    return rec


def build(entry, rep_dir: Path, E, threads, extra):
    """(trainer, info, path of the final production weights) for one repeat. A chain window k >= 1 starts from byte
    copies of the windows before it, whose hash must equal the one stored by the production training."""
    import torch
    from rtpinn.chain import load_window, state_hash, warm_start
    from rtpinn.train import Trainer, check_options
    src = NC.ROOT / entry["source"]
    k = int(entry.get("window") or 0)
    name = f"bench_{entry['id']}_{rep_dir.name}"
    out_root = NC.rel(rep_dir.parent)
    info = {"source": entry["source"], "window": entry.get("window"), "kind": entry["kind_run"]}
    t0 = time.perf_counter()
    if entry["kind_run"] == "inverse":
        from rtpinn.inverse import InverseCfg, InverseTrainer
        saved = NC.read_json(src / "config.json")
        isaved = NC.read_json(src / "inverse_config.json")
        icfg = InverseCfg(**NC.full_icfg(isaved))
        pre = _bench_cfg(saved, E, threads, name, out_root, extra)
        if icfg.learn_delta:
            # the saved delta already holds delta_init_factor, which InverseTrainer applies again
            pre.physics.delta = float(saved["physics"]["delta"]) / float(icfg.delta_init_factor)
        run_dir = rep_dir / "run"
        tr = InverseTrainer(pre, icfg, run_dir=run_dir, device="cpu", verbose=False)
        info["config_diff"] = _check_diff(saved, tr.cfg, extra)
        info["n_obs"] = int(tr.obs.values.numel())
        info["warnings"] = check_options(tr.cfg)
        final = src / "inverse_final.pt"
    elif k == 0:
        cfg_path = (src / "w00" / "config.json") if (src / "chain.json").exists() else (src / "config.json")
        saved = NC.read_json(cfg_path)
        cfg = _bench_cfg(saved, E, threads, name, out_root, extra)
        info["config_diff"] = _check_diff(saved, cfg, extra)
        info["warnings"] = check_options(cfg)
        run_dir = rep_dir / "run"
        tr = Trainer(cfg, run_dir=run_dir, device="cpu", verbose=False)
        final = cfg_path.parent / "model_final.pt"
    else:
        chain = rep_dir / "chain"
        if chain.exists():
            _rmtree(chain)
        chain.mkdir(parents=True)
        copies = []
        tc0 = time.perf_counter()
        for j in range(k):
            s, d = src / f"w{j:02d}", chain / f"w{j:02d}"
            if not _finished_window(s):
                raise RuntimeError(f"source window {NC.rel(s)} is not finished: cannot build window {k}")
            d.mkdir()
            for f in sorted(p for p in s.iterdir() if p.is_file()):
                shutil.copyfile(f, d / f.name)
                h1, h2 = NC.sha256_file(f), NC.sha256_file(d / f.name)
                if h1 != h2:
                    raise RuntimeError(f"copy of {NC.rel(f)} differs (sha256)")
                copies.append({"file": NC.rel(f), "sha256": h1, "bytes": f.stat().st_size})
        info["copied"] = copies
        info["copy_s"] = time.perf_counter() - tc0
        t0 = time.perf_counter()
        prev = None
        for j in range(k):
            _, prev, how = load_window(chain / f"w{j:02d}", start=prev, device="cpu")
            if how != "final":
                raise RuntimeError(f"copied window w{j:02d} has no final weights ({how})")
        h = state_hash(prev)
        prod_start = NC.read_json(src / f"w{k:02d}" / "start.json")
        info["start_sha256"] = h
        info["start_matches_production"] = (prod_start or {}).get("sha256") == h if prod_start else None
        if prod_start and prod_start.get("sha256") != h:
            raise RuntimeError("the copied windows do not reproduce the production start (start.json sha256)")
        cfg_path = src / f"w{k:02d}" / "config.json"
        saved = NC.read_json(cfg_path)
        if saved is None:
            raise RuntimeError(f"{NC.rel(cfg_path)} does not exist yet (window not started in production)")
        cfg = _bench_cfg(saved, E, threads, name, out_root, extra)
        info["config_diff"] = _check_diff(saved, cfg, extra)
        info["warnings"] = check_options(cfg)
        run_dir = chain / f"w{k:02d}"
        tr = Trainer(cfg, run_dir=run_dir, device="cpu", verbose=False, start=prev)
        try:
            warm_start(tr.model, prev, cfg.model.out_init)
            info["init"] = "warm_start from the previous window (as train_chain)"
        except ValueError as e:
            info["init"] = (f"own seeded init scaled by out_init (warm_start refused: {e}); the production training "
                            "used a custom widened warm start, the cost per epoch is the same")
        (run_dir / "start.json").write_text(json.dumps({"start": f"w{k - 1:02d}", "sha256": h}, indent=2))
        final = cfg_path.parent / "model_final.pt"
    info["setup_s"] = time.perf_counter() - t0
    info["final_weights"] = NC.rel(final) if final.exists() else None
    info["torch_threads"] = torch.get_num_threads()
    info["n_params"] = tr.model.n_params()
    info["run_dir"] = NC.rel(tr.run_dir)
    return tr, info, final


def _probe_step(tr, X):
    """Wall time in s of a forward and backward pass of the losses on the points X, without an optimizer update."""
    if getattr(tr, "hard", False) and hasattr(getattr(tr, "iface", None), "begin_step"):
        tr.iface.begin_step()  # hard map: the p0 table of this step, as in InverseTrainer.fit
    t0 = time.perf_counter()
    Ls, _ = tr.losses(X)
    sum(Ls).backward()
    s = time.perf_counter() - t0
    tr.opt.zero_grad(set_to_none=True)
    if hasattr(tr, "opt_ic"):
        tr.opt_ic.zero_grad(set_to_none=True)
    return s


def probe_draws(tr, R, final: Path, E, inverse: bool):
    """Time the next point draw after the fit (with a 'net' band, the first one that uses it), with the network of the
    benchmark and with the final production network. Two passes on the new points follow each draw. Their difference is
    the excess of the step after a redraw, when a chain window has no start states cached at these points."""
    import torch
    tc = tr.cfg.train
    Rr = int(tc.resample_every) or 40
    lo = max(E, int(tc.pde_band_warm)) if R.net_on else E
    e = int(math.ceil(lo / Rr) * Rr)
    out = []

    def one(label):
        nb0, lb0 = R.counters["net_band_points"], R.counters["level_band_points"]
        t0, c0 = time.perf_counter(), time.process_time()
        X = tr._draw_pde(e)  # also recorded in R.draws, as phase 'after'
        rec = {"network": label, "draw_epoch": e, "kind": R.kind(e), "wall_s": time.perf_counter() - t0,
               "cpu_s": time.process_time() - c0, "net_band_points": R.counters["net_band_points"] - nb0,
               "level_band_points": R.counters["level_band_points"] - lb0,
               "step_after_s": None, "step_again_s": None, "excess_s": None, "step_error": None}
        try:
            rec["step_after_s"] = _probe_step(tr, X)
            rec["step_again_s"] = _probe_step(tr, X)
            rec["excess_s"] = rec["step_after_s"] - rec["step_again_s"]
        except Exception as ex:                # noqa: BLE001  (the excess stays unmeasured)
            rec["step_error"] = repr(ex)[:300]
        out.append(rec)
    one("benchmark network after E epochs")
    if final is not None and final.exists():
        st_ = torch.load(final, map_location="cpu", weights_only=True)
        if inverse:
            tr.model.load_state_dict(st_["model"])
            tr.iface.load_state_dict(st_["iface"])
        else:
            tr.model.load_state_dict(st_)
        one(f"production final network ({NC.rel(final)})")
    return out


def cmd_train(a):
    """Train one class for a few epochs and write the timings to <class>/rep<K>/bench.json. The configuration is that of
    the production training, except for epochs, name, threads, output folder, and the overrides of the plan entry."""
    import torch  # noqa: F401  (loaded before the first memory reading)
    os.chdir(NC.ROOT)
    plan, by_id = load_plan(a.plan)
    if a.cls not in by_id:
        raise SystemExit(f"class {a.cls!r} is not in {a.plan}")
    entry = dict(by_id[a.cls])
    if entry.get("kind") != "train":
        raise SystemExit(f"{a.cls} is not a training benchmark")
    srcs = entry.get("sources") or [{"source": entry["source"]}]
    if a.source:
        pick = [s for s in srcs if s["source"] == a.source]
        if not pick:
            raise SystemExit(f"--source {a.source} is not a source of {a.cls}: {[s['source'] for s in srcs]}")
    else:
        # the primary source of the plan, else the next one whose files exist
        pick = [s for s in srcs if s["source"] == entry["source"]] + [s for s in srcs if s["source"] != entry["source"]]
    chosen = None
    for s in pick:
        ok, why = source_ready(entry, s["source"])
        if ok:
            chosen = s["source"]
            break
        print(f"[nn_bench] source {s['source']} not usable: {why}", flush=True)
    if chosen is None:
        raise SystemExit(f"{a.cls}: no usable source")
    entry["source"] = chosen
    E = int(a.epochs or entry["epochs"])
    threads = int(a.threads or entry["threads"])
    extra = entry.get("extra_overrides") or {}
    base = Path(a.out_base) if a.out_base else NC.BENCH
    rep_dir = base / entry["id"] / f"rep{a.rep}"
    if (rep_dir / "bench.json").exists() and not a.force:
        print(f"{NC.rel(rep_dir)}/bench.json exists: skipping (--force to repeat)")
        return 0
    if rep_dir.exists():
        _rmtree(rep_dir)
    rep_dir.mkdir(parents=True)
    mem0 = peak_mem()
    print(f"[nn_bench] {entry['id']} rep {a.rep}: {E} epochs at {threads} threads from {entry['source']}"
          f"{'' if not entry.get('window') else ' window ' + str(entry['window'])}", flush=True)
    tr, info, final = build(entry, rep_dir, E, threads, extra)
    sig = NC.signature(tr.cfg.to_dict(), NC.full_icfg(NC.read_json(NC.ROOT / entry["source"] / "inverse_config.json"))
                       if entry["kind_run"] == "inverse" else None, info.get("n_obs"))
    # the trained configuration must belong to the planned class
    cid = NC.class_id(sig, int(entry["threads"]), int(entry.get("window") or 0))
    info["class_check"] = {"computed": cid, "planned": entry["id"], "equal": cid == entry["id"]}
    if cid != entry["id"]:
        raise RuntimeError(f"the trained configuration is class {cid}, not {entry['id']}")
    R = Recorder(tr, progress_every=10)
    lm = LoadMeter().start()
    t0, c0 = time.perf_counter(), time.process_time()
    tr.fit(resume=False)
    fit_wall, fit_cpu = time.perf_counter() - t0, time.process_time() - c0
    load = lm.stop()
    mem_fit = peak_mem()
    rows = R.epochs_table(E)
    freeze = int(round(float(tr.icfg.freeze_frac) * E)) if entry["kind_run"] == "inverse" else 0
    warm, warm_why = warmup_by_time(R, E, int(a.warmup), float(a.warmup_s or 0.0), t0)
    summ = summarize(rows, R, warm, freeze, warm_why)
    t_last_end = R.loop_end or (R.ep[max(R.ep)]["t_step"] if R.ep else t0)
    final_s = (t0 + fit_wall) - t_last_end
    # two more samples of the checkpoint time
    for i in range(2):
        tr.save(f"bench_ckpt{i}.pt")
    ck = [s for s in R.saves]
    lm2 = LoadMeter().start()
    probes = probe_draws(tr, R, final if a.probe_final else None, E, entry["kind_run"] == "inverse")
    load_probe = lm2.stop()
    res = {"id": entry["id"], "rep": int(a.rep), "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "epochs": E, "threads": threads, "plan_entry": entry, "build": info, "machine": machine_info(),
           "fit": {"wall_s": fit_wall, "cpu_s": fit_cpu, "trainer_wall_s": tr.wall, "final_s": final_s,
                   "load": load, "epochs_done": int(tr.epoch)},
           "summary": summ,
           "checkpoints": {"samples": ck, "wall_s": _stats([s["wall_s"] for s in ck]),
                           "bytes": max((s["bytes"] or 0) for s in ck) if ck else None},
           "draws": R.draws, "probe_draws": probes, "probe_load": load_probe, "lbfgs": R.lbfgs,
           "gradnorm_updates": R.gn, "ic_resamples": R.icres, "logs": R.logs,
           "memory": {"at_start": mem0, "after_fit": mem_fit, "at_end": peak_mem()},
           "epochs_table": rows}
    (rep_dir / "bench.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    if not a.keep:
        for p in list(rep_dir.rglob("*.pt")) + list(rep_dir.rglob("*.pt.tmp")):
            p.unlink()
        if (rep_dir / "chain").exists():
            for j in range(int(entry.get("window") or 0)):
                try:
                    _rmtree(rep_dir / "chain" / f"w{j:02d}")
                except OSError:
                    pass
    s = summ["step_s"] or {}
    print(f"[nn_bench] {entry['id']} rep {a.rep}: step median {s.get('median', float('nan')):.3f} s, mean "
          f"{s.get('mean', float('nan')):.3f} s over {s.get('n', 0)} epochs; draws {[round(d['wall_s'], 2) for d in R.draws]}"
          f"; fit {fit_wall:.1f} s; other processes {load['other_cores']:.2f} cores; peak "
          f"{mem_fit.get('peak_working_set_MB', 0):.0f} MB -> {NC.rel(rep_dir)}/bench.json", flush=True)
    return 0


# ---- inference ----
def load_net(net):
    """(model, physics, info) of an inference network of type 'chain' or 'inverse'."""
    p = NC.ROOT / net["source"]
    if net["type"] == "chain":
        from rtpinn.chain import load_chain
        m = load_chain(p, "cpu")
        return m, m.cfg.physics, {"windows": len(m.windows), "edges": m.edges, "src": m.src,
                                  "n_params_per_window": m.windows[-1].n_params()}  # the earlier ones are frozen
    from rtpinn.inverse import load_inverse
    cfg, icfg, m, iface = load_inverse(p, "cpu")
    return m, cfg.physics, {"n_params": m.n_params(), "theta": "IC source (set_ic) from inverse_final.pt"}


def _clear(model):
    for w in getattr(model, "windows", []):
        w.clear_start_cache()


def cmd_infer(a):
    """Time evaluate_fields for every network, time, and grid of the plan. 'cold' first clears the start states that the
    chain windows cache (a single snapshot), and 'warm' keeps them (a later snapshot on the same grid)."""
    import torch
    from rtpinn import diagnostics as D
    os.chdir(NC.ROOT)
    torch.set_num_threads(int(a.threads))
    plan, _ = load_plan(a.plan)
    nets = plan["inference"]["networks"]
    Ns = [int(v) for v in (a.N or ",".join(str(n) for n in plan["inference"]["N"])).split(",")]
    reps = plan["inference"]["repeats"]
    if a.only:
        nets = [n for n in nets if n["id"] in a.only]
    out_path = Path(a.out) if a.out else NC.BENCH / "inference" / f"infer_t{a.threads}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = {"threads": int(a.threads), "written": None, "machine": machine_info(), "N": Ns, "rows": [], "networks": {}}
    lm = LoadMeter().start()
    for net in nets:
        t0 = time.perf_counter()
        model, phys, info = load_net(net)
        info["load_s"] = time.perf_counter() - t0
        res["networks"][net["id"]] = {**net, **info}
        chain = net["type"] == "chain"
        x0, y0 = D.grid(phys, 140)
        D.evaluate_fields(model, [net["times"][0]], x0, y0)  # warm-up of the library and the allocator
        for t in net["times"]:
            for N in Ns:
                x, y = D.grid(phys, N)
                npts = len(x) * len(y)
                r = reps.get(str(N), reps["default"])
                modes = (["cold"] * r["cold"] + ["warm"] * r["warm"]) if chain else ["single"] * r["single"]
                times, cpus = {"cold": [], "warm": [], "single": []}, {"cold": [], "warm": [], "single": []}
                # an untimed call pays the allocations of this batch size and the first use of the window
                tw = time.perf_counter()
                D.evaluate_fields(model, [t], x, y)
                warm_up_s = time.perf_counter() - tw
                for mode in modes:
                    if mode == "cold":
                        _clear(model)
                    c0, w0 = time.process_time(), time.perf_counter()
                    D.evaluate_fields(model, [t], x, y)
                    times[mode].append(time.perf_counter() - w0)
                    cpus[mode].append(time.process_time() - c0)
                row = {"net": net["id"], "t": t, "N": N, "nx": len(x), "ny": len(y), "points": npts,
                       "window": int(model.window_index(torch.tensor([float(t)], dtype=torch.float64)).item())
                       if chain else 0, "warm_up_s": warm_up_s}
                for mode in ("cold", "warm", "single"):
                    if times[mode]:
                        med = st.median(times[mode])
                        row[mode] = {"s_per_snapshot": med, "all_s": times[mode], "points_per_s": npts / med,
                                     "cpu_per_wall": sum(cpus[mode]) / max(1e-9, sum(times[mode]))}
                res["rows"].append(row)
                best = row.get("cold") or row.get("single")
                print(f"  {net['id']:12s} t={t:6.2f} N={N:5d} {npts:8d} pts: {best['s_per_snapshot']:8.3f} s/snapshot "
                      f"({best['points_per_s']:.3g} pts/s)" + (f", warm {row['warm']['s_per_snapshot']:.3f} s"
                                                                if 'warm' in row else ""), flush=True)
        _clear(model)
        del model
    res["load"] = lm.stop()
    res["memory"] = peak_mem()
    res["written"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[nn_bench] inference at {a.threads} threads -> {NC.rel(out_path)} (other processes "
          f"{res['load']['other_cores']:.2f} cores)", flush=True)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="nn_bench.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="time one repeat of one cost class")
    t.add_argument("--plan", default=str(NC.BENCH / "plan.json"))
    t.add_argument("--class", dest="cls", required=True, help="class id of the plan")
    t.add_argument("--rep", type=int, default=1, help="number of the repeat")
    t.add_argument("--epochs", type=int, help="epochs of the fit (default: the plan's)")
    t.add_argument("--threads", type=int, help="thread count (default: the plan's, that of the production training)")
    t.add_argument("--out-base", help="parent of <class>/rep<K> (default results/bench/nn)")
    t.add_argument("--source", help="one of the plan entry's sources instead of its primary one")
    t.add_argument("--warmup", type=int, default=4, help="epochs left out of the step statistics")
    t.add_argument("--warmup-s", type=float, default=0.0,
                   help="also leave out the epochs of the first WARMUP_S seconds of the fit, until the clocks have "
                        "settled (the recorded benchmarks use 120)")
    t.add_argument("--no-probe-final", dest="probe_final", action="store_false",
                   help="skip the probe draw with the final network of the production training")
    t.add_argument("--keep", action="store_true", help="keep the copied windows and checkpoints")
    t.add_argument("--force", action="store_true", help="repeat even if bench.json exists")
    t.set_defaults(func=cmd_train)
    i = sub.add_parser("infer", help="time the evaluation of the trained networks")
    i.add_argument("--plan", default=str(NC.BENCH / "plan.json"))
    i.add_argument("--threads", type=int, required=True)
    i.add_argument("--N", help="grid sizes, comma separated (default: the plan's)")
    i.add_argument("--only", nargs="*", help="network ids of the plan")
    i.add_argument("--out", help="output file (default results/bench/nn/inference/infer_t<T>.json)")
    i.set_defaults(func=cmd_infer)
    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
