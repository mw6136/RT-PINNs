"""Time marching: a chain of windows, one network per window, each started from the end state of the one before.

DIR/chain.json holds the window edges, DIR/w00, w01, ... the windows, and summary.json, log.csv, and eval.npz the whole
chain. The hard map (model.py) makes the state continuous at every window edge for any network.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from unittest import mock

import torch

from .config import RunCfg, override
from .model import RTNet
from .train import Trainer, _dtype, check_options, config_diff, resolve_device

LATER = {"model.scalar_phi_power": 1.0}  # defaults of windows k >= 1 (2 would force Y_t = T_t = p_t = 0 at t_k)
_NO_COPY = ("lo", "hi")  # input normalization, different in every window
# a folder that holds one of these but no chain.json is not a chain, and train_chain refuses it
_RUN_FILES = ("config.json", "ckpt.pt", "model_final.pt", "summary.json", "log.csv", "eval.npz", "eval.json", "w00")


def window_name(k: int) -> str:
    return f"w{int(k):02d}"


def parse_windows(text) -> list:
    """Window edges from a string such as '0,20,40' or from a sequence."""
    vals = text.split(",") if isinstance(text, str) else list(text)
    return check_windows([float(v) for v in vals if str(v).strip() != ""])


def check_windows(edges) -> list:
    """The edges as floats, after checking that 0 = t_0 < t_1 < ... < t_K."""
    e = [float(v) for v in edges]
    if len(e) < 2 or not all(math.isfinite(v) for v in e) or e[0] != 0.0 or any(b <= a for a, b in zip(e[:-1], e[1:])):
        raise ValueError(f"chain windows must be finite edges 0 = t_0 < t_1 < ... < t_K, not {list(edges)!r}")
    return e


def chain_config(base: RunCfg, edges) -> RunCfg:
    """The base configuration over the whole chain, from t_min = 0 to t_max = t_K."""
    cfg = copy.deepcopy(base)
    cfg.physics.t_min, cfg.physics.t_max = 0.0, float(check_windows(edges)[-1])
    return cfg


def window_configs(base: RunCfg, edges, epochs=None, later=None) -> list:
    """Configurations of the windows [t_k, t_{k+1}], with train.epochs = epochs if given. Windows k >= 1 also take LATER
    and then the overrides `later` (dotted keys)."""
    edges = check_windows(edges)
    if float(base.physics.t_min) != 0.0:
        raise ValueError("the base configuration of a chain starts at physics.t_min = 0")
    fixed = sorted(k for k in (later or {}) if k in ("physics.t_min", "physics.t_max"))
    if fixed:
        raise ValueError(f"{', '.join(fixed)} of the windows are set by the window edges")
    out = []
    for k in range(len(edges) - 1):
        c = copy.deepcopy(base)
        if epochs is not None:
            c.train.epochs = int(epochs)
        if k:
            c = override(c, **{**LATER, **(later or {})})
        c.physics.t_min, c.physics.t_max = float(edges[k]), float(edges[k + 1])
        c.name = f"{base.name}_{window_name(k)}"
        out.append(c)
    return out


def state_hash(model) -> str:
    """SHA-256 of a model's state_dict (names and values), which identifies the weights of a window."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _embedding(mcfg) -> dict:
    """Settings of the fixed embedding buffers that warm_start copies (Fourier matrix and y wavenumbers)."""
    e = {"fourier": bool(mcfg.fourier), "periodic_y": bool(mcfg.periodic_y)}
    if e["fourier"]:
        e.update(fourier_features=int(mcfg.fourier_features), fourier_scales=[float(v) for v in mcfg.fourier_scales])
    if e["periodic_y"]:
        e["periodic_modes"] = int(mcfg.periodic_modes)
    return e


def check_follow(model, prev):
    """Raise ValueError if warm_start cannot copy prev into model (other parameters or another embedding)."""
    src_p, own_p = dict(prev.named_parameters()), dict(model.named_parameters())
    if set(own_p) != set(src_p) or any(own_p[k].shape != src_p[k].shape for k in own_p):
        raise ValueError("warm start: the windows' networks differ (the network settings, e.g. model.width, depth, or "
                         "iface_features, must be the same in every window)")
    a, b = _embedding(model.cfg), _embedding(prev.cfg)
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    if diff:
        raise ValueError(f"warm start: the windows' embeddings differ (model.{', model.'.join(diff)}): the warm start "
                         "copies the Fourier matrix and the y wavenumbers, so they must be the same in every window")


def check_chain(cfgs):
    """Raise ValueError, before any training, if a window cannot follow the one before it (another dtype, physics,
    network, or embedding)."""
    prev = None
    for k, c in enumerate(cfgs):
        m = RTNet(c.model, c.physics, dtype=_dtype(c.train.dtype), seed=c.train.seed)
        if prev is not None:
            try:
                m.set_start(prev)
                check_follow(m, prev)
            except ValueError as e:
                raise ValueError(f"chain window {window_name(k)} cannot follow {window_name(k - 1)}: {e}") from None
            m.set_start(None)
        prev = m


def warm_start(model, prev, out_init: float = 0.0):
    """Copy the parameters and embedding buffers of the previous window, and scale the output layers by out_init. With
    out_init = 0, the network starts from the previous end state held fixed in time."""
    check_follow(model, prev)
    src_p, src_b = dict(prev.named_parameters()), dict(prev.named_buffers())
    own_p, own_b = dict(model.named_parameters()), dict(model.named_buffers())
    k_out = float(out_init)
    with torch.no_grad():
        for name, p in own_p.items():
            p.copy_(src_p[name])
            if k_out != 1.0 and name.split(".")[0] in ("out", "psi_out"):
                p.mul_(k_out)
        for name, b in own_b.items():
            if name not in _NO_COPY and name in src_b and src_b[name].shape == b.shape:
                b.copy_(src_b[name])
    model.clear_start_cache()


def load_window(run_dir, start=None, device="cpu"):
    """(cfg, model, src) of a window from model_final.pt, else from ckpt.pt, with src naming the source. A window with
    t_min > 0 needs `start`, the network of the previous window."""
    run_dir = Path(run_dir)
    cfg = RunCfg.load(run_dir / "config.json")
    dev = resolve_device(device)
    model = RTNet(cfg.model, cfg.physics, dtype=_dtype(cfg.train.dtype), seed=cfg.train.seed)
    final = run_dir / "model_final.pt"
    if final.exists():
        state, src = torch.load(final, map_location=dev, weights_only=True), "final"
    else:
        ck = torch.load(run_dir / "ckpt.pt", map_location=dev, weights_only=False)
        state, src = ck["model"], f"ckpt epoch {ck.get('epoch')}"
    model.load_state_dict(state)
    model = model.to(dev).eval()
    if float(cfg.physics.t_min) > 0:
        if start is None:
            raise ValueError(f"{run_dir}: window with t_min = {cfg.physics.t_min:g} needs its start (load_chain)")
        model.set_start(start)
    return cfg, model, src


def _finished(run_dir, cfg) -> bool:
    """True if the window reached the full epochs and L-BFGS iterations, or the chain went on from it (done.json)."""
    p = Path(run_dir) / "summary.json"
    if not (p.exists() and (Path(run_dir) / "model_final.pt").exists()):
        return False
    if (Path(run_dir) / "done.json").exists():
        return True
    s = json.loads(p.read_text())
    return s.get("epochs", -1) >= cfg.train.epochs and s.get("lbfgs_iters", 0) >= cfg.train.lbfgs_iters


def _check_start(run_dir, k, prev):
    """Record the hash of window k-1 in start.json, or raise if window k was trained from another state."""
    run_dir = Path(run_dir)
    rec, h = run_dir / "start.json", state_hash(prev)
    if rec.exists():
        old = json.loads(rec.read_text())
        if old.get("sha256") != h:
            raise RuntimeError(f"{run_dir} was trained from another state of {window_name(k - 1)} (its final weights "
                               "changed since): delete this window and the later ones to train them again from the "
                               "current one")
        return
    if (run_dir / "ckpt.pt").exists() or (run_dir / "model_final.pt").exists():
        raise RuntimeError(f"{run_dir} holds a trained network but no start.json: not a window of this chain")
    run_dir.mkdir(parents=True, exist_ok=True)
    rec.write_text(json.dumps({"start": window_name(k - 1), "sha256": h}, indent=2))


def train_chain(base: RunCfg, edges, out_dir, epochs=None, later=None, device="auto", max_wall_per_window=None,
                verbose=True, stop_epoch=None) -> dict:
    """Train the windows `edges` of `base` in out_dir, skipping finished ones and resuming an unfinished one. A window
    stopped by max_wall_per_window [s] counts as done, and the next one starts from its state. stop_epoch = (k, e)
    interrupts window k at epoch e. Returns {'complete', 'windows' (folders), 'stopped'}."""
    edges = check_windows(edges)
    out = Path(out_dir)
    cfgs = window_configs(base, edges, epochs, later)
    for c in cfgs:
        check_options(c)
    check_chain(cfgs)
    path = out / "chain.json"
    if path.exists():
        old = json.loads(path.read_text())
        if [float(v) for v in old.get("windows", [])] != edges:
            raise ValueError(f"{out} holds the chain {old.get('windows')}, not {edges}: use another --out")
    elif any((out / f).exists() for f in _RUN_FILES):
        # such as a single training of the same name, whose files would be overwritten
        raise ValueError(f"{out} holds a training that is not a chain (no chain.json): use another --out")
    # windows trained before must have the same configuration, checked before anything is written
    strict = os.environ.get("RTPINN_STRICT_RESUME", "1") == "1"
    for k, cfg in enumerate(cfgs):
        saved = out / window_name(k) / "config.json"
        diff = config_diff(json.loads(saved.read_text()), cfg) if saved.exists() else []
        if diff:
            msg = f"{saved.parent} was trained with another configuration ({', '.join(diff)})"
            if strict:
                raise RuntimeError(msg + ": use another --out (or set RTPINN_STRICT_RESUME=0 to resume anyway)")
            print("WARNING " + msg, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"windows": edges, "epochs_per_window": [c.train.epochs for c in cfgs], "later": {**LATER, **(later or {})},
            "name": base.name}
    path.write_text(json.dumps(meta, indent=2))
    whole = chain_config(base, edges)
    whole.train.epochs = sum(int(c.train.epochs) for c in cfgs)  # epochs of DIR/log.csv
    whole.save(out / "config.json")
    if verbose and float(base.physics.t_max) != edges[-1]:
        print(f"[chain] the windows end at t = {edges[-1]:g} (physics.t_max = {float(base.physics.t_max):g} is not used)",
              flush=True)
    prev, dirs = None, []
    for k, cfg in enumerate(cfgs):
        wd = out / window_name(k)
        dirs.append(wd)
        if k:
            _check_start(wd, k, prev)
        if _finished(wd, cfg):
            if verbose:
                short = " (stopped before its end, done.json)" if (wd / "done.json").exists() else ""
                print(f"[chain] {wd.name} [{edges[k]:g}, {edges[k + 1]:g}]: finished{short}, skipping", flush=True)
        else:
            if verbose:
                print(f"[chain] {wd.name} [{edges[k]:g}, {edges[k + 1]:g}]: training", flush=True)
            tr = Trainer(cfg, run_dir=wd, device=device, verbose=verbose, start=prev)
            if prev is not None and not (wd / "ckpt.pt").exists():
                warm_start(tr.model, prev, cfg.model.out_init)
            se = int(stop_epoch[1]) if stop_epoch is not None and int(stop_epoch[0]) == k else None
            tr.fit(resume=True, max_wall_s=max_wall_per_window, stop_epoch=se)
            if se is not None and tr.epoch < cfg.train.epochs:
                return {"complete": False, "windows": dirs, "stopped": (k, tr.epoch)}
            if tr.epoch < cfg.train.epochs or tr.lbfgs_done < cfg.train.lbfgs_iters:
                # the next window starts from this early state, so this one must not be trained further
                (wd / "done.json").write_text(json.dumps({"epochs": tr.epoch, "lbfgs_iters": tr.lbfgs_done,
                                                          "of_epochs": int(cfg.train.epochs),
                                                          "of_lbfgs_iters": int(cfg.train.lbfgs_iters),
                                                          "max_wall_per_window": max_wall_per_window}, indent=2))
                if verbose:
                    print(f"[chain] {wd.name}: stopped at epoch {tr.epoch} of {cfg.train.epochs} (L-BFGS "
                          f"{tr.lbfgs_done} of {cfg.train.lbfgs_iters}) by its wall budget or an L-BFGS stop; it counts "
                          "as done (done.json) and the next window starts from this state", flush=True)
            del tr
        _, prev, _ = load_window(wd, start=prev, device=device)
    write_chain_records(out, edges, cfgs)
    return {"complete": True, "windows": dirs, "stopped": None}


def write_chain_records(out, edges, cfgs):
    """Write DIR/summary.json and DIR/log.csv from those of the windows, with the epoch counted over the chain."""
    out = Path(out)
    per, rows, fields, off = [], [], ["epoch"], 0
    for k, c in enumerate(cfgs):
        wd = out / window_name(k)
        s = json.loads((wd / "summary.json").read_text()) if (wd / "summary.json").exists() else {}
        per.append({"window": k, "t_min": edges[k], "t_max": edges[k + 1], **s})
        if (wd / "log.csv").exists():
            with open(wd / "log.csv", newline="") as f:
                for r in csv.DictReader(f):
                    r["epoch"] = str(int(float(r["epoch"])) + off)
                    r["window"] = str(k)
                    rows.append(r)
                    fields += [h for h in r if h not in fields]
        off += int(s.get("epochs", c.train.epochs)) + int(s.get("lbfgs_iters", 0))
    with open(out / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    last = per[-1] if per else {}
    summ = {"name": cfgs[0].name.rsplit("_", 1)[0] if cfgs else "", "windows": edges,
            "epochs": sum(int(p.get("epochs", 0)) for p in per), "lbfgs_iters": sum(int(p.get("lbfgs_iters", 0)) for p in per),
            "wall_s": sum(float(p.get("wall_s", 0.0)) for p in per), "n_params": last.get("n_params"),
            "final": last.get("final"), "per_window": per}
    with open(out / "summary.json", "w") as f:
        json.dump(summ, f, indent=2)
    return summ


class ChainModel(torch.nn.Module):
    """The windows of a chain as one model, which sends each row of X to the window of its time, t_k <= t < t_{k+1}.
    Times before 0 go to the first window, and times from t_K on to the last."""

    def __init__(self, windows, edges, cfg, src=""):
        super().__init__()
        self.windows = torch.nn.ModuleList(windows)
        self.edges = [float(e) for e in edges]
        if len(self.edges) != len(windows) + 1:
            raise ValueError("ChainModel: one more edge than windows")
        self.cfg, self.phys, self.src = cfg, cfg.physics, src

    def window_index(self, t):
        """Index of the window of each time t [N]."""
        b = torch.tensor(self.edges[1:-1], dtype=t.dtype, device=t.device)
        return torch.searchsorted(b, t.detach().contiguous(), right=True)

    def _dispatch(self, fn, X):
        if len(self.windows) == 1:
            return fn(self.windows[0], X)
        k = self.window_index(X[:, 0])
        ks = torch.unique(k).tolist()
        if len(ks) == 1:
            return fn(self.windows[ks[0]], X)
        idxs, outs = [], []
        for j in ks:
            idx = torch.nonzero(k == j).reshape(-1)
            outs.append(fn(self.windows[j], X[idx]))
            idxs.append(idx)
        inv = torch.argsort(torch.cat(idxs))
        if isinstance(outs[0], tuple):
            return tuple(torch.cat([o[i] for o in outs], 0)[inv] for i in range(len(outs[0])))
        return torch.cat(outs, 0)[inv]

    def primitives(self, X):
        return self._dispatch(lambda m, Xi: m.primitives(Xi), X)

    def mass_fraction(self, X):
        return self._dispatch(lambda m, Xi: m.mass_fraction(Xi), X)

    def n_params(self):
        """Number of parameters of all windows."""
        return sum(p.numel() for p in self.parameters())


def load_chain(chain_dir, device="cpu") -> ChainModel:
    """The trained windows of a chain folder as one ChainModel. The chain ends with a window still in training (its
    latest checkpoint) or, with a warning, before a window trained from another state of its predecessor."""
    d = Path(chain_dir)
    meta = json.loads((d / "chain.json").read_text())
    edges = check_windows(meta["windows"])
    windows, srcs, prev = [], [], None
    for k in range(len(edges) - 1):
        wd = d / window_name(k)
        if not ((wd / "model_final.pt").exists() or (wd / "ckpt.pt").exists()):
            break
        if prev is not None:
            rec = wd / "start.json"
            if not rec.exists() or json.loads(rec.read_text()).get("sha256") != state_hash(prev):
                print(f"WARNING {wd}: not trained from the current {window_name(k - 1)}; the chain ends at "
                      f"t = {edges[k]:g}", flush=True)
                break
        _, m, src = load_window(wd, start=prev, device=device)
        windows.append(m)
        srcs.append(f"{wd.name} {src}")
        prev = m
        if src != "final":
            break
    if not windows:
        raise FileNotFoundError(f"{d}: no trained window")
    cfg = RunCfg.load(d / "config.json")
    cfg.physics.t_min, cfg.physics.t_max = 0.0, edges[len(windows)]
    return ChainModel(windows, edges[:len(windows) + 1], cfg, src="chain: " + ", ".join(srcs))


def is_chain(path) -> bool:
    return (Path(path) / "chain.json").exists()


def evaluate_chain(chain_dir, n_pts: int = 280, dt: float = 0.5, snapshot_dt: float = 5.0,
                   residual_times=(0.0, 25.0, 50.0, 75.0, 100.0), device: str = "cpu"):
    """Evaluate the whole chain into DIR/eval.npz and DIR/eval.json. evaluate_run does the work, with load_model patched
    to return the chain."""
    from . import evaluate as EV
    model = load_chain(chain_dir, device)
    with mock.patch.object(EV, "load_model", lambda run_dir, device="cpu": (model.cfg, model)):
        return EV.evaluate_run(chain_dir, n_pts=n_pts, dt=dt, snapshot_dt=snapshot_dt, residual_times=residual_times,
                               device=device)
