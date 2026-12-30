"""Tests for rtpinn.sampling and the growing time horizon of the trainer."""
import shutil
import tempfile
from pathlib import Path

import torch

from rtpinn import sampling as S
from rtpinn.config import override, preset
from rtpinn.physics import Physics
from rtpinn.train import Trainer


def test_interface_band_ic_points():
    phys = Physics()
    X = S.initial(phys, 2000, 0, torch.float64, "cpu", band_frac=0.5, band_width=3.0)
    assert X.shape == (2000, 3) and torch.all(X[:, 0] == 0)
    eta = phys.eta(X[:, 2:3])
    d = (X[:, 1:2] - eta).abs() / phys.delta
    frac_in_band = float((d <= 3.0 + 1e-9).double().mean())
    assert 0.5 <= frac_in_band < 0.6, frac_in_band  # the band half, plus about 5 % of the uniform half
    X0 = S.initial(phys, 2000, 0, torch.float64, "cpu")
    d0 = (X0[:, 1:2] - phys.eta(X0[:, 2:3])).abs() / phys.delta
    assert float((d0 <= 3.0).double().mean()) < 0.1


def test_draws_are_reproducible_and_bounded():
    phys = Physics()
    a = S.interior(phys, 500, 3, 7, torch.float64, "cpu", t_hi=25.0)
    b = S.interior(phys, 500, 3, 7, torch.float64, "cpu", t_hi=25.0)
    assert torch.equal(a, b)
    assert a[:, 0].max() <= 25.0 and a[:, 1].max() <= phys.Lx and a[:, 2].max() <= phys.Ly


def test_rad_prefers_large_residuals():
    cand = torch.arange(1000, dtype=torch.float64).reshape(-1, 1).repeat(1, 3)
    res = torch.zeros(1000, 1, dtype=torch.float64)
    res[900:] = 100.0
    # the 100 points with a large residual carry 92 % of the weight
    pick = S.rad_select(cand, res, 50, k=1.0, c=0.1, seed=0, epoch=0)
    assert float((pick[:, 0] >= 900).double().mean()) > 0.8
    # with a large uniform floor c, the draw is close to uniform
    pick = S.rad_select(cand, res, 50, k=1.0, c=100.0, seed=0, epoch=0)
    assert float((pick[:, 0] >= 900).double().mean()) < 0.3


def test_growing_horizon_limits_points():
    d = Path(tempfile.mkdtemp())
    try:
        cfg = override(preset("baseline", "smoke"), **{"train.epochs": 20, "train.resample_every": 5,
                                                         "train.horizon": [[0.0, 25.0], [0.5, 100.0]]})
        tr = Trainer(cfg, run_dir=d, verbose=False)
        assert tr.t_hi(0) == 25.0 and tr.t_hi(9) == 25.0 and tr.t_hi(10) == 100.0
        X = tr._points_for_epoch(0)
        assert float(X[:, 0].max()) <= 25.0
        for e in range(1, 11):
            X = tr._points_for_epoch(e)
        assert float(X[:, 0].max()) > 25.0
    finally:
        shutil.rmtree(d, ignore_errors=True)
