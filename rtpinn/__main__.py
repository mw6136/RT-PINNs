"""Command line of RT-PINN, called from the repository root: python -m rtpinn COMMAND [options].

    train     --preset NAME [--set key=value ...] [--out DIR] [--eval]
    chain     --preset NAME --windows 0,5,10 --out DIR [--epochs-per-window E] [--eval]   (time marching)
    eval      --run DIR [--npts 280] [--dt 0.5]   (diagnostics of a trained network or chain)
    study     --presets a,b,c   (train and evaluate several presets)
    bayesopt  [--base enhanced] [--budget-s 600] [--objective loss|growth]   (network width and depth)
    inverse   --truth DIR [--truth-kind twin|pyranda] [--data field] [--ansatz soft|hard]   (initial interface)
    presets   (list the presets)

python -m rtpinn COMMAND --help lists every option.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from .config import PRESETS, RunCfg, override, preset


def _parse_set(items):
    """{key: value} of key=value strings, each value read as a Python literal, else as JSON, else as plain text."""
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            try:
                out[k] = json.loads(v)
            except ValueError:
                out[k] = v
    return out


def _cfg(args):
    cfg = RunCfg.load(args.config) if args.config else preset(args.preset, args.scale)
    cfg = override(cfg, **_parse_set(args.set))
    if args.threads:
        cfg.train.threads = args.threads
    return cfg


def cmd_train(args):
    from .train import Trainer
    cfg = _cfg(args)
    run_dir = Path(args.out) if args.out else Path(cfg.out_root) / cfg.name
    Trainer(cfg, run_dir=run_dir, device=args.device).fit(resume=not args.no_resume, max_wall_s=args.max_wall)
    if args.eval:
        from .evaluate import evaluate_run
        _, info = evaluate_run(run_dir, n_pts=args.npts, dt=args.dt, snapshot_dt=args.snapshot_dt, device=args.device)
        print(json.dumps(info, indent=2))


def cmd_chain(args):
    """Time marching: a repeated call skips the finished windows and resumes the unfinished one."""
    from .chain import evaluate_chain, parse_windows, train_chain
    cfg = _cfg(args)
    edges = parse_windows(args.windows)
    out = Path(args.out)
    res = train_chain(cfg, edges, out, epochs=args.epochs_per_window, later=_parse_set(args.later_set),
                      device=args.device, max_wall_per_window=args.max_wall_per_window)
    if args.eval:
        if not res["complete"]:
            print(f"[chain] {out}: not every window is trained; no evaluation", flush=True)
            return
        _, info = evaluate_chain(out, n_pts=args.npts, dt=args.dt, snapshot_dt=args.snapshot_dt, device=args.device)
        print(json.dumps(info, indent=2))


def cmd_eval(args):
    from .chain import evaluate_chain, is_chain
    from .evaluate import evaluate_run
    ev = evaluate_chain if is_chain(args.run) else evaluate_run
    _, info = ev(args.run, n_pts=args.npts, dt=args.dt, snapshot_dt=args.snapshot_dt)
    print(json.dumps(info, indent=2))


def cmd_study(args):
    from .chain import _finished
    from .evaluate import evaluate_run
    from .train import Trainer
    for name in args.presets.split(","):
        cfg = preset(name.strip(), args.scale)
        cfg = override(cfg, **_parse_set(args.set))
        if args.threads:
            cfg.train.threads = args.threads
        run_dir = Path(cfg.out_root) / cfg.name
        if _finished(run_dir, cfg) and (run_dir / "eval.json").exists() and not args.redo:
            print(f"[study] {cfg.name}: finished and evaluated, skipping")
            continue
        Trainer(cfg, run_dir=run_dir, device=args.device).fit(max_wall_s=args.max_wall)
        if not _finished(run_dir, cfg):
            print(f"[study] {cfg.name}: stopped before the end of training (wall budget); evaluating the current state",
                  flush=True)
        evaluate_run(run_dir, n_pts=args.npts, dt=args.dt, snapshot_dt=args.snapshot_dt, device=args.device)
        print(f"[study] {cfg.name}: done", flush=True)


def _bo_paths(args):
    """(output folder, prefix of the trial names) of a Bayesian optimization, both with the --tag."""
    tag = f"_{args.tag}" if args.tag else ""
    return Path(args.root) / f"{args.base}_{args.scale}{tag}", f"bo_{args.base}_{args.scale}{tag}"


def _bo_trial_cfg(args, c, out, prefix):
    """Configuration of the trial c = (width, depth): the base preset, the --set overrides, and the candidate."""
    w, d = c
    cfg = override(preset(args.base, args.scale), **_parse_set(args.set))
    cfg = override(cfg, **{"model.width": w, "model.depth": d})
    cfg.name = f"{prefix}_w{w}_d{d}"
    cfg.out_root = str(out / "runs")
    if args.threads:
        cfg.train.threads = args.threads
    return cfg


def fit_schedule(cfg, budget_s, run_dir, device="auto", n_epochs: int = 10, warm: int = 2, frac: float = 0.85):
    """Fit the epochs of cfg to frac * budget_s [s], with the time per epoch measured on n_epochs epochs after `warm`
    untimed ones. run_dir/fit_schedule.json keeps the numbers for a resumed trial. Returns (cfg, fit)."""
    import shutil
    import tempfile

    from .train import Trainer
    path = Path(run_dir) / "fit_schedule.json"
    if path.exists():
        fit = json.loads(path.read_text())
    else:
        timing = override(cfg, **{"train.log_every": 10 ** 9, "train.ckpt_every": 10 ** 9, "train.lbfgs_iters": 0,
                                  "train.epochs": max(cfg.train.epochs, warm + n_epochs + 1)})
        tmp = tempfile.mkdtemp(prefix="rtpinn_fit_")
        try:
            tr = Trainer(timing, run_dir=tmp, device=device, verbose=False)
            tr.fit(resume=False, stop_epoch=warm)
            w0 = tr.wall
            tr.fit(resume=False, stop_epoch=warm + n_epochs)
            spe = (tr.wall - w0) / n_epochs
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        epochs = max(1, int(frac * budget_s / max(spe, 1e-9)))
        fit = {"s_per_epoch": spe, "timed_epochs": n_epochs, "budget_s": budget_s, "fraction": frac,
               "epochs": epochs, "lr_warmup": min(50, epochs // 20)}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(fit, indent=2))
    return override(cfg, **{"train.epochs": int(fit["epochs"]), "train.lr_warmup": int(fit["lr_warmup"])}), fit


def cmd_bayesopt(args):
    import math

    from . import bayesopt as BO
    from .losses import bc_loss, ic_loss, pde_loss
    from . import sampling as S
    from .train import Trainer

    out, prefix = _bo_paths(args)
    hist_path = out / "history.json"
    history = json.loads(hist_path.read_text())["history"] if hist_path.exists() else []
    growth = args.objective == "growth"
    times = [float(v) for v in args.times.split(",") if v.strip()] if args.times else None
    if times and not growth:
        print("WARNING --times is used only by --objective growth", flush=True)
    if growth and times:
        t_max = override(preset(args.base, args.scale), **_parse_set(args.set)).physics.t_max
        if max(times) <= 0 or min(times) < 0 or max(times) > t_max + 1e-9:
            raise SystemExit(f"--times {args.times}: the score times must lie in (0, t_max = {t_max:g}]")
    settings = {k: getattr(args, k) for k in ("base", "scale", "budget_s", "n_init", "n_iter", "threads", "set",
                                              "objective", "times", "fit_schedule", "tag")}
    if history:
        # a resumed search must have the settings in bo_settings.json; without that file, those of a default loss search
        s_path = out / "bo_settings.json"
        old = (json.loads(s_path.read_text()) if s_path.exists()
               else {"objective": "loss", "times": None, "set": None, "fit_schedule": False})
        diff = [k for k in ("objective", "times", "set", "fit_schedule", "budget_s")
                if k in old and old[k] != settings[k]]
        if diff:
            raise SystemExit(f"{hist_path} holds a search with other settings ("
                             + ", ".join(f"{k} {old[k]!r}, now {settings[k]!r}" for k in diff)
                             + "): start a separate search with --tag (or --root)")
    if growth or args.set or args.fit_schedule or args.tag:
        out.mkdir(parents=True, exist_ok=True)
        (out / "bo_settings.json").write_text(json.dumps(settings, indent=2))

    def objective(c):
        w, d = c
        cfg = _bo_trial_cfg(args, c, out, prefix)
        run_dir = out / "runs" / cfg.name
        if args.fit_schedule:
            cfg, fit = fit_schedule(cfg, args.budget_s, run_dir, args.device)
            print(f"BO trial {c}: {fit['s_per_epoch']:.3f} s per epoch -> {cfg.train.epochs} epochs, "
                  f"warm-up {cfg.train.lr_warmup}", flush=True)
        tr = Trainer(cfg, run_dir=run_dir, device=args.device, verbose=False).fit(max_wall_s=args.budget_s)
        phys, m = cfg.physics, tr.model
        if growth:
            from .evaluate import growth_score
            J, parts = growth_score(m, phys, times or [f * phys.t_max for f in (0.25, 0.5, 0.75, 1.0)])
            parts.update(width=w, depth=d, epochs_done=tr.epoch, epochs=cfg.train.epochs, wall_s=tr.wall)
            (run_dir / "growth_score.json").write_text(json.dumps(parts, indent=2))
            if not math.isfinite(J):
                raise FloatingPointError(f"non-finite growth score {J}")
            return J
        Xv = S.interior(phys, 4096, 12345, 0, tr.dtype, tr.device)   # independent validation points
        Lp, _, _, _ = pde_loss(m, phys, Xv, normalize=True)
        Li, _ = ic_loss(m, phys, S.initial(phys, 2048, 12345, tr.dtype, tr.device))
        Lb, _ = bc_loss(m, phys, S.boundary(phys, 1024, 12345, tr.dtype, tr.device))
        val = float(Lp + Li + Lb)
        return math.log10(max(val, 1e-30))

    def log(msg):
        print(msg, flush=True)

    def on_trial(hist):
        BO.save_history(hist_path, BO.best_trial(hist, skip_failed=growth), hist)

    # the growth score has no natural upper level, so a failed trial gets max(J) + 1 and is never the best
    best, hist = BO.optimize(objective, n_init=args.n_init, n_iter=args.n_iter, history=history, log=log,
                             on_trial=on_trial, fail_offset=1.0 if growth else None)
    BO.save_history(hist_path, best, hist)
    print(json.dumps(best, indent=2))


def inverse_setup(args):
    """(cfg, icfg, name) of the inverse command: the base preset with the settings of the inverse problem (HARD_INVERSE
    for --ansatz hard), the overrides --set and --inv-set, and a default name built from the options."""
    from .config import HARD_INVERSE
    from .inverse import InverseCfg, inverse_cfg_set
    times = [float(v) for v in args.times.split(",")]
    hard = args.ansatz == "hard"
    cfg = override(preset(args.base, args.scale), **{
        "physics.t_max": max(times), "model.fourier_scales": [2.0, 2.0, 5.0], "model.periodic_modes": 8,
        "train.horizon": [], "train.lbfgs_iters": 0})
    if hard:
        cfg = override(cfg, **HARD_INVERSE)
    cfg = override(cfg, **_parse_set(args.set))
    if args.threads:
        cfg.train.threads = args.threads
    E = cfg.train.epochs
    kw = dict(data_type=args.data, noise=args.noise, obs_times=times, truth=args.truth_kind, truth_path=args.truth,
              seed=args.seed, learn_delta=not args.fixed_delta, ic_resample_every=max(50, E // 40))
    if hard:
        kw.update(learn_delta=args.data == "field" and not args.fixed_delta, lr_ic=5e-3, freeze_frac=0.05,
                  lr_ic_schedule="cosine", ic_warm_frac=0.05, delta_range=[0.125, 4.0])
    if args.theta_init:
        kw["theta_init"] = args.theta_init
    icfg = inverse_cfg_set(InverseCfg(**kw), _parse_set(args.inv_set))
    default = f"inv_{args.data}_n{int(round(100 * args.noise))}_s{args.seed}_{args.scale}"
    truth_tag = Path(args.truth).name
    if args.truth_kind != "twin" or truth_tag != preset("enhanced", args.scale).name:
        default += f"_{args.truth_kind}-{truth_tag}"
    if times != [5.0, 10.0, 15.0, 20.0]:
        default += "_t" + "-".join(f"{t:g}" for t in times)
    if args.fixed_delta:
        default += "_fd"
    if hard:
        default += "_hard"
    if icfg.theta_init != "random":
        default += f"_ti-{icfg.theta_init}"
    if float(icfg.freeze_frac) >= 1.0:
        default += "_fixed"
    if int(icfg.nominal_mode) != 4:
        default += f"_nm{int(icfg.nominal_mode)}"
    name = args.name or default
    cfg.name = name
    return cfg, icfg, name


def _inverse_status(run_dir, cfg):
    """'finished' (all epochs of cfg reported), 'stopped' (fewer, and no checkpoint to resume), or None."""
    p = Path(run_dir) / "inverse_report.json"
    if not p.exists():
        return None
    try:
        epochs = json.loads(p.read_text()).get("epochs", -1)
    except (OSError, ValueError):
        return None
    if epochs >= cfg.train.epochs:
        return "finished"
    return None if (Path(run_dir) / "ckpt.pt").exists() else "stopped"


def _inverse_run_dir(args, name):
    """Run folder: --out, else results/inverse/<name>."""
    return Path(args.out) if args.out else Path("results/inverse") / name


def cmd_inverse(args):
    from .inverse import InverseTrainer
    cfg, icfg, name = inverse_setup(args)
    run_dir = _inverse_run_dir(args, name)
    status = None if args.redo else _inverse_status(run_dir, cfg)
    if status == "finished":
        print(f"[inverse] {name}: finished, skipping (use --redo to repeat)")
        return
    if status == "stopped":
        print(f"[inverse] {name}: its report stops before epoch {cfg.train.epochs} and no checkpoint is there to resume; "
              "skipping (use --redo to train afresh)")
        return
    rep = InverseTrainer(cfg, icfg, run_dir=run_dir, device=args.device).fit(resume=not args.redo,
                                                                             max_wall_s=args.max_wall)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("history", "inverse")}, indent=2))


# options that several commands share
OPTIONS = {
    "preset": dict(default="baseline", help="named configuration (the command presets lists them)"),
    "scale": dict(default="local", choices=["local", "smoke"], help="local: as in the paper (default), smoke: a quick check"),
    "config": dict(help="start from a stored config.json instead of a preset"),
    "set": dict(nargs="*", metavar="KEY=VALUE", help="changes of the configuration, for example train.epochs=2000"),
    "max-wall": dict(type=float, help="limit of the wall time of a training [s], summed over all calls that resume it"),
    "threads": dict(type=int, default=0, help="threads of PyTorch (default: those of the configuration)"),
    "npts": dict(type=int, default=280, help="grid points per Ly of the evaluation (default 280)"),
    "dt": dict(type=float, default=0.5, help="time step of the evaluated series (default 0.5)"),
    "snapshot-dt": dict(type=float, default=5.0, help="time between the stored fields (default 5)"),
    "device": dict(default="auto", help="auto (default), cpu, or cuda"),
}


def _add_options(parser, *names):
    for name in names:
        parser.add_argument("--" + name, **OPTIONS[name])


def build_parser():
    p = argparse.ArgumentParser(prog="python -m rtpinn")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train one network")
    _add_options(t, "preset", "scale", "config", "set")
    t.add_argument("--out", help="output folder (default results/runs/<name>)")
    t.add_argument("--no-resume", action="store_true", help="start from epoch 0 although a checkpoint exists")
    t.add_argument("--eval", action="store_true", help="evaluate the trained network into eval.npz and eval.json")
    _add_options(t, "max-wall", "threads", "npts", "dt", "snapshot-dt", "device")
    t.set_defaults(func=cmd_train)

    ch = sub.add_parser("chain", help="time marching, with one network per window")
    _add_options(ch, "preset", "scale", "config", "set")
    ch.add_argument("--windows", required=True, help="window edges 0 = t_0 < t_1 < ... < t_K, comma separated")
    ch.add_argument("--epochs-per-window", type=int, help="epochs of every window (default: those of the configuration)")
    ch.add_argument("--later-set", nargs="*", metavar="KEY=VALUE",
                    help="changes for the windows k >= 1 only, after their default model.scalar_phi_power=1")
    ch.add_argument("--out", required=True, help="output folder of the chain")
    ch.add_argument("--max-wall-per-window", type=float,
                    help="budget of wall time per window [s]; a window that it stops counts as done")
    ch.add_argument("--eval", action="store_true", help="evaluate the whole chain into eval.npz and eval.json")
    _add_options(ch, "threads", "npts", "dt", "snapshot-dt", "device")
    ch.set_defaults(func=cmd_chain)

    e = sub.add_parser("eval", help="diagnostics of a trained network or chain")
    e.add_argument("--run", required=True, help="folder of the training")
    _add_options(e, "npts", "dt", "snapshot-dt")
    e.set_defaults(func=cmd_eval)

    s = sub.add_parser("study", help="train and evaluate several presets, one after another")
    s.add_argument("--presets", required=True, help="names of the presets, comma separated")
    s.add_argument("--redo", action="store_true", help="evaluate finished trainings again")
    _add_options(s, "scale", "set", "max-wall", "threads", "npts", "dt", "snapshot-dt", "device")
    s.set_defaults(func=cmd_study)

    b = sub.add_parser("bayesopt", help="Bayesian optimization of the network width and depth")
    b.add_argument("--base", default="enhanced", help="preset of the trials (default enhanced)")
    b.add_argument("--budget-s", type=float, default=600.0, help="wall time of a trial [s] (default 600)")
    b.add_argument("--n-init", type=int, default=4,
                   help="trials before the first model of the objective (default 4, at most 5)")
    b.add_argument("--n-iter", type=int, default=8, help="trials that the optimizer proposes (default 8)")
    b.add_argument("--objective", default="loss", choices=["loss", "growth"],
                   help="loss: validation loss (default), growth: error of the linear growth")
    b.add_argument("--times", help="times of the growth objective, comma separated (default: quarters of t_max)")
    b.add_argument("--fit-schedule", action="store_true", help="time 10 epochs per trial and fit the epochs to the budget")
    b.add_argument("--tag", default="", help="suffix of the output folder and of the trial names")
    b.add_argument("--root", default="results/bayesopt", help="parent folder of the outputs (default results/bayesopt)")
    _add_options(b, "scale", "set", "threads", "device")
    b.set_defaults(func=cmd_bayesopt)

    v = sub.add_parser("inverse", help="initial interface from later snapshots")
    v.add_argument("--truth", required=True, help="folder of the training or iLES that gives the snapshots")
    v.add_argument("--truth-kind", default="twin", choices=["twin", "pyranda"],
                   help="twin: a trained network (default), pyranda: an iLES")
    v.add_argument("--data", default="field", choices=["field", "contour", "profile", "width"],
                   help="observed quantity (default field, the heavy-fluid mass fraction)")
    v.add_argument("--noise", type=float, default=0.0, help="relative noise of the data (default 0)")
    v.add_argument("--times", default="5,10,15,20", help="observation times, comma separated (default 5,10,15,20)")
    v.add_argument("--base", default="enhanced", help="preset of the network (default enhanced)")
    v.add_argument("--ansatz", default="soft", choices=["soft", "hard"],
                   help="hard: the network satisfies the initial state of the unknown interface by construction")
    v.add_argument("--theta-init", choices=["random", "linear", "truth"],
                   help="start of the interface parameters (default random; truth for validation only)")
    v.add_argument("--fixed-delta", action="store_true", help="keep the interface thickness at physics.delta")
    v.add_argument("--inv-set", nargs="*", metavar="KEY=VALUE", help="changes of the inverse settings (InverseCfg)")
    v.add_argument("--name", help="name of the training (default: made from the settings)")
    v.add_argument("--out", help="output folder (default results/inverse/<name>)")
    v.add_argument("--seed", type=int, default=0, help="seed of the data and of the random start (default 0)")
    v.add_argument("--redo", action="store_true", help="remove the outputs of a finished training and train again")
    _add_options(v, "scale", "set", "max-wall", "threads", "device")
    v.set_defaults(func=cmd_inverse)

    l = sub.add_parser("presets", help="list the presets")
    l.set_defaults(func=lambda a: print("\n".join(PRESETS)))
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
