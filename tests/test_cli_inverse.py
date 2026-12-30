"""Tests for the run folder of the inverse command: --out, --name, and the default results/inverse/<name>.
A stub replaces the trainer, so nothing trains.
"""
import json
import os
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

import rtpinn.inverse as inverse_mod
from rtpinn.__main__ import _inverse_run_dir, build_parser, inverse_setup, main

# fields of the multi-mode iLES, the hard map, and no smoothness prior (reg = 0)
ARGV = ["inverse", "--truth", "results/pyranda/RT_2D_mm_N560", "--truth-kind", "pyranda", "--data", "field",
        "--times", "5,10,15,20", "--ansatz", "hard", "--theta-init", "random", "--inv-set", "reg=0", "--threads", "2"]
NAME = "inv_field_n0_s0_local_pyranda-RT_2D_mm_N560_hard"  # the default name of ARGV (reg adds no suffix)


class _StubTrainer:
    """Records the run folder and the name that it is given, and trains nothing."""
    calls = []

    def __init__(self, cfg, icfg, run_dir=None, device="cpu", verbose=True):
        _StubTrainer.calls.append((run_dir, cfg.name))

    def fit(self, resume=False, max_wall_s=None):
        return {}


def test_inverse_out_sets_the_run_folder_only():
    p = build_parser()
    args = p.parse_args(ARGV)
    cfg, icfg, name = inverse_setup(args)
    assert args.out is None and name == NAME and cfg.name == NAME, name
    assert _inverse_run_dir(args, name) == Path("results/inverse") / NAME
    args_out = p.parse_args(ARGV + ["--out", "results/examples/inverse_mm"])
    cfg_out, icfg_out, name_out = inverse_setup(args_out)
    assert _inverse_run_dir(args_out, name_out) == Path("results/examples/inverse_mm")
    # --out changes neither the name nor the configurations
    assert name_out == NAME and asdict(cfg_out) == asdict(cfg) and icfg_out == icfg
    # --name sets the default folder, and --out takes precedence over it
    args_name = p.parse_args(ARGV + ["--name", "a_name"])
    assert _inverse_run_dir(args_name, inverse_setup(args_name)[2]) == Path("results/inverse/a_name")
    args_both = p.parse_args(ARGV + ["--name", "a_name", "--out", "elsewhere/run"])
    name_both = inverse_setup(args_both)[2]
    assert name_both == "a_name" and _inverse_run_dir(args_both, name_both) == Path("elsewhere/run")


def test_cmd_inverse_uses_the_run_folder_and_skips_a_finished_training_there():
    epochs = inverse_setup(build_parser().parse_args(ARGV))[0].train.epochs
    root, cwd, real = Path(tempfile.mkdtemp(prefix="rtpinn_test_")), os.getcwd(), inverse_mod.InverseTrainer
    out = root / "examples" / "inverse_mm"
    try:
        os.chdir(root)  # results/inverse/<name> resolves below root
        inverse_mod.InverseTrainer = _StubTrainer
        _StubTrainer.calls = []
        main(ARGV)
        main(ARGV + ["--out", str(out)])
        assert _StubTrainer.calls == [(Path("results/inverse") / NAME, NAME), (out, NAME)], _StubTrainer.calls
        # with a finished report in the --out folder, the command trains nothing
        out.mkdir(parents=True)
        (out / "inverse_report.json").write_text(json.dumps({"epochs": epochs}))
        main(ARGV + ["--out", str(out)])
        assert len(_StubTrainer.calls) == 2
        assert not (root / "results").exists()  # the trainer, not cmd_inverse, creates the run folder
    finally:
        inverse_mod.InverseTrainer = real
        os.chdir(cwd)
        shutil.rmtree(root, ignore_errors=True)
