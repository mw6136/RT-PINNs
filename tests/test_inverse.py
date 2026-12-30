"""Tests for true_coefficients and score of rtpinn.inverse."""
import math

import numpy as np

from rtpinn.inverse import score, true_coefficients
from rtpinn.physics import Physics


def _coef(a, phi):
    return a * math.cos(phi), -a * math.sin(phi)


def test_true_coefficients_single_mode():
    phys = Physics()
    modes = list(range(1, 9))
    c, s = true_coefficients(phys, modes)
    assert abs(c[3]) < 1e-15 and abs(s[3] - 0.5) < 1e-15  # 0.5 cos(4y - pi/2) = 0.5 sin(4y)
    assert np.all(np.delete(np.hypot(c, s), 3) == 0)


def test_score_exact_shifted_and_reflected():
    modes = list(range(1, 9))
    Ly = 2 * math.pi
    c_t, s_t = np.zeros(8), np.zeros(8)
    c_t[3], s_t[3] = _coef(0.5, -math.pi / 2)
    c_t[1], s_t[1] = _coef(0.1, 0.3)  # with two modes, a reflection is not a shift
    r = score(c_t, s_t, c_t, s_t, modes, Ly)
    assert r["E_a"] < 1e-12 and r["E_eta"] < 1e-12 and r["phase_err"] < 1e-12 and r["false_mode_energy"] == 0
    # a shift by s0 adds m s0 to the phase of mode m (s0 lies on the shift grid of score)
    s0 = 37 * Ly / 1024
    c_r, s_r = np.zeros(8), np.zeros(8)
    for i, m in enumerate(modes):
        a, phi = math.hypot(c_t[i], s_t[i]), math.atan2(-s_t[i], c_t[i])
        c_r[i], s_r[i] = _coef(a, phi + m * s0)
    r = score(c_r, s_r, c_t, s_t, modes, Ly)
    assert r["E_a"] < 1e-12 and r["E_eta"] > 0.1
    assert r["E_eta_shift"] < 1e-6 and r["phase_err_shift"] < 1e-6 and r["phase_err"] > 0.1
    # a reflection y -> -y changes the sign of every phase
    c_f, s_f = c_t.copy(), -s_t
    r = score(c_f, s_f, c_t, s_t, modes, Ly)
    assert r["E_eta_shift_refl"] < 1e-6 and r["E_eta_shift"] > 1e-3
    # a mode that the truth does not have
    c_x = c_t.copy()
    c_x[6] = 0.05
    r = score(c_x, s_t, c_t, s_t, modes, Ly)
    assert abs(r["false_mode_energy"] - 0.05 ** 2 / (0.5 ** 2 + 0.1 ** 2)) < 1e-12
