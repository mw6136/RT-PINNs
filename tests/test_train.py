"""Tests for rtpinn.train: a short training, exact resume with every optimizer, sampler, and weighting, and L-BFGS."""
import json
import shutil
import tempfile
from pathlib import Path

import torch

from rtpinn.config import override, preset
from rtpinn.train import Trainer, load_model


def _tmp():
    return Path(tempfile.mkdtemp(prefix="rtpinn_test_"))


def test_smoke_baseline_runs_and_writes_outputs():
    d = _tmp()
    try:
        cfg = override(preset("baseline", "smoke"), **{"train.epochs": 30})
        Trainer(cfg, run_dir=d, verbose=False).fit()
        for f in ("config.json", "log.csv", "ckpt.pt", "model_final.pt", "summary.json"):
            assert (d / f).exists(), f
        summ = json.loads((d / "summary.json").read_text())
        assert summ["epochs"] == 30 and summ["n_params"] == 116_741
        cfg2, model = load_model(d)
        assert model.n_params() == 116_741
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _params(trainer):
    return torch.cat([p.detach().flatten() for p in trainer.model.parameters()])


def _resume_equivalence(name, **extra):
    base = override(preset(name, "smoke"), **{"train.epochs": 24, "train.ckpt_every": 12, "train.log_every": 6,
                                              "train.resample_every": 5, "train.gradnorm_every": 4,
                                              "train.switch_epoch": 10, "train.lr_step": 7, **extra})
    d1, d2 = _tmp(), _tmp()
    try:
        full = Trainer(base, run_dir=d1, verbose=False).fit()
        Trainer(base, run_dir=d2, verbose=False).fit(stop_epoch=13)  # interrupted between two resampling epochs
        resumed = Trainer(base, run_dir=d2, verbose=False).fit(resume=True)
        diff = (_params(full) - _params(resumed)).abs().max().item()
        return diff
    finally:
        shutil.rmtree(d1, ignore_errors=True)
        shutil.rmtree(d2, ignore_errors=True)


def test_resume_is_exact():
    for name in ("baseline", "c6_soap", "c5_rad", "c4_gradnorm", "enhanced", "soap_siren"):
        diff = _resume_equivalence(name)
        assert diff < 1e-6, (name, diff)
    for extra in ({"train.causal": True}, {"train.horizon": [[0.0, 25.0], [0.25, 50.0], [0.5, 75.0], [0.75, 100.0]]}):
        diff = _resume_equivalence("enhanced", **extra)
        assert diff < 1e-6, (extra, diff)


def test_lbfgs_stage_runs():
    d = _tmp()
    try:
        cfg = override(preset("enhanced_lbfgs", "smoke"), **{"train.epochs": 10, "train.lbfgs_iters": 20})
        tr = Trainer(cfg, run_dir=d, verbose=False).fit()
        assert tr.lbfgs_done == 20
        summ = json.loads((d / "summary.json").read_text())
        assert summ["lbfgs_iters"] == 20
    finally:
        shutil.rmtree(d, ignore_errors=True)
