"""Number of forward simulations in an optimization loop around a flow solver that recovers the initial interface.

    python scripts/inverse_loop_count.py [--model sheet] [--case mm_random]    count, store, and print
    python scripts/inverse_loop_count.py --table                               print the stored results

Two fast models of the interface (modes, sheet) replace the flow solver. They map the unknowns c_m, s_m (m = 1-8) and
ln Delta to Y_h at the observation points. The observations come from the same model with the true interface, without
noise. The unknowns, their scales and bounds, the observation times, and the starts are those of the inverse networks.
A gradient takes 17 simulations (forward differences), and the optimizers stop at the default tolerances of SciPy.
"""
import argparse
import csv
import json
import math
import multiprocessing
import os
import pathlib
import time

import numpy as np
from scipy.optimize import least_squares, minimize

ROOT = pathlib.Path(os.environ.get("RTPINN_DATA") or pathlib.Path(__file__).resolve().parents[1])  # holds results/
OUT = ROOT / "results" / "bench" / "inverse_loop_count.json"

LX, LY, AT, G = 2.8 * math.pi, 2.0 * math.pi, 0.5, 0.01
DELTA = 2.0 * LX / 256  # true interface thickness
T_OBS = np.array([5.0, 10.0, 15.0, 20.0])  # t/tau_0 = 0.28, 0.56, 0.85, 1.13
MODES = np.arange(1, 9)
SCALE = 0.1  # the optimizer works with c_m / SCALE and s_m / SCALE
D_START = 2.0 * DELTA  # Delta of the random start, and the reference of ln Delta
D_RANGE = (0.25 * DELTA, 8.0 * DELTA)
TOL = 0.01  # relative error allowed for every true amplitude
TRUTH = {"single": [(4, 0.5, -0.5 * math.pi)],
         "mm": [(2, 0.08, 0.7), (3, 0.06, -2.1), (5, 0.05, 1.3), (7, 0.04, -0.4)]}
CASES = {"single_linear": ("single", "linear"), "mm_random": ("mm", "random"), "single_random": ("single", "random")}
NET = 3.30  # core-hours of one inverse network
N_MARK, N_STEP = 96, 10  # markers of the sheet, RK4 steps per observation interval


def truth(name):
    """Unknowns of the true interface: eta_0 = sum_m c_m cos(m y) + s_m sin(m y), ln Delta."""
    c, s = np.zeros(8), np.zeros(8)
    for m, a, phase in TRUTH[name]:
        c[m - 1] += a * math.cos(phase)
        s[m - 1] -= a * math.sin(phase)
    return np.r_[c, s, math.log(DELTA)]


def gamma(delta):
    """Growth rate of each mode for a diffuse interface of thickness delta."""
    return np.sqrt(AT * G * MODES / (1.0 + MODES * delta))


# ---- forward models ----
def modes_eta(th, y, it):
    """Interface height at time T_OBS[it] and positions y from independent modes, da/dt = v / (1 + v / v_pot) with
    v = a_0 gamma sinh(gamma t) and v_pot the potential-flow velocity of the bubble or the spike. A second harmonic
    holds their asymmetry."""
    c, s = th[:8], th[8:16]
    gm, t = gamma(math.exp(th[16])), T_OBS[it]
    tt = np.linspace(0.0, t, 41)
    out = np.zeros_like(y)
    for i, m in enumerate(MODES):
        a0 = math.hypot(c[i], s[i])
        if a0 < 1e-14:
            continue
        v = a0 * gm[i] * np.sinh(gm[i] * tt)
        v_pot = [math.sqrt(2.0 * AT * G / (3.0 * m * (1.0 + q * AT))) for q in (1, -1)]
        ab, as_ = (a0 + np.trapezoid(v / (1.0 + v / w), tt) for w in v_pot)
        co = (c[i] * np.cos(m * y) + s[i] * np.sin(m * y)) / a0
        out += 0.5 * (ab + as_) * co + 0.5 * (ab - as_) * (2.0 * co * co - 1.0)
    return out


def sheet_rhs(y, x, gam, d2):
    """Marker velocities (dy, dx) and circulation rates of a batch of periodic vortex sheets (B, n), in the Boussinesq
    limit (rate 2 A_t g dx/ds). The kernel is regularized over Delta, so that a mode k grows at the linear rate
    [A_t g k exp(-k Delta)]^(1/2)."""
    ch, sh, co, si = np.cosh(x), np.sinh(x), np.cos(y), np.sin(y)
    A = np.stack([ch, -sh, -co, -si], axis=2)
    B = np.stack([ch, sh, co, si], axis=1)
    f = gam[:, None, :] / (A @ B + d2[:, None, None])
    dot = lambda q: (f @ q[:, :, None])[:, :, 0]
    dy = -(sh * dot(ch) - ch * dot(sh)) / (4.0 * math.pi)
    dx = (si * dot(co) - co * dot(si)) / (4.0 * math.pi)
    return dy, dx, AT * G * (np.roll(x, -1, axis=1) - np.roll(x, 1, axis=1))


def sheet_paths(TH, n=N_MARK, n_step=N_STEP):
    """Marker positions (y, x) of the sheets TH (B, 17) at the observation times, two arrays (4, B, n)."""
    y0 = np.arange(n) * LY / n
    ang = np.outer(y0, MODES)
    x = TH[:, :8] @ np.cos(ang).T + TH[:, 8:16] @ np.sin(ang).T
    y = np.tile(y0, (TH.shape[0], 1))
    gam = np.zeros_like(x)
    d2 = np.cosh(np.exp(TH[:, 16])) - 1.0
    dt = T_OBS[0] / n_step
    ys, xs = [], []
    for _ in T_OBS:
        for _ in range(n_step):
            k1 = sheet_rhs(y, x, gam, d2)
            k2 = sheet_rhs(y + 0.5 * dt * k1[0], x + 0.5 * dt * k1[1], gam + 0.5 * dt * k1[2], d2)
            k3 = sheet_rhs(y + 0.5 * dt * k2[0], x + 0.5 * dt * k2[1], gam + 0.5 * dt * k2[2], d2)
            k4 = sheet_rhs(y + dt * k3[0], x + dt * k3[1], gam + dt * k3[2], d2)
            y, x, gam = (q + dt / 6.0 * (a + 2.0 * b + 2.0 * c + d)
                         for q, a, b, c, d in zip((y, x, gam), k1, k2, k3, k4))
        ys.append(y)
        xs.append(x)
    return np.stack(ys), np.stack(xs)


def signed_distance(py, px, y, x):
    """Distance of the points to the closed periodic polyline (y, x), positive above it."""
    y1, x1 = np.r_[y[1:], y[0] + LY], np.r_[x[1:], x[0]]
    shift = LY * np.floor((py[:, None] - 0.5 * (y + y1)) / LY + 0.5)
    a, b = py[:, None] - (y + shift), px[:, None] - x  # point relative to the start of each segment
    ey, ex = y1 - y, x1 - x
    w = np.clip((a * ey + b * ex) / np.maximum(ey * ey + ex * ex, 1e-300), 0.0, 1.0)
    d = np.sqrt(np.min((a - w * ey) ** 2 + (b - w * ex) ** 2, axis=1))
    cross = (a >= 0.0) != (a - ey >= 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        above = np.where(cross, x + a / ey * ex > px[:, None], False)
    return np.where(np.sum(above, axis=1) % 2 == 1, -d, d)


def forward(TH, pts, model, paths=None):
    """Y_h (B, 4 n) for the unknowns TH (B, 17) at the points pts[it] = (x, y) of the four times. paths is the result
    of sheet_paths(TH), if it is known."""
    TH = np.atleast_2d(TH)
    if model == "sheet":
        ys, xs = sheet_paths(TH) if paths is None else paths
    out = []
    for b, th in enumerate(TH):
        row = []
        for it, p in enumerate(pts):
            px, py = p[:, 0] - 0.5 * LX, p[:, 1]
            d = px - modes_eta(th, py, it) if model == "modes" else signed_distance(py, px, ys[it, b], xs[it, b])
            row.append(0.5 * (1.0 + np.tanh(d / math.exp(th[16]))))
        out.append(np.concatenate(row))
    return np.array(out)


# ---- observations and starts ----
def observations(name, model, seed, n):
    """n points per time, 70 % of them in the layer 0.02 < Y_h < 0.98, and the values of the true interface."""
    rng = np.random.default_rng(1000 + seed)
    n_in = int(round(0.7 * n))
    th = truth(name)[None]
    paths = sheet_paths(th) if model == "sheet" else None
    inside, outside = ([[] for _ in range(4)] for _ in range(2))
    while min(sum(map(len, q)) for q in inside) < n_in:
        pool = [np.c_[rng.uniform(0.0, LX, 2 * n), rng.uniform(0.0, LY, 2 * n)] for _ in range(4)]
        for it, q in enumerate(forward(th, pool, model, paths)[0].reshape(4, -1)):
            layer = (q > 0.02) & (q < 0.98)
            inside[it].append(pool[it][layer])
            outside[it].append(pool[it][~layer])
    pts = [np.r_[np.concatenate(a)[:n_in], np.concatenate(b)[:n - n_in]] for a, b in zip(inside, outside)]
    return pts, forward(th, pts, model, paths)[0]


def start(kind, pts, data, seed):
    """First estimate of the unknowns, either random (coefficients of standard deviation 1e-3, thickness 2 Delta) or
    linear (the interface fitted at the first time, with each mode scaled back to t = 0 by cosh(gamma_m t))."""
    if kind == "random":
        return np.r_[np.random.default_rng(seed).normal(0.0, 1e-3, 16), math.log(D_START)]
    n = len(pts[0])
    y, x = pts[0][:, 1], pts[0][:, 0] - 0.5 * LX
    B = np.c_[np.cos(np.outer(y, MODES)), np.sin(np.outer(y, MODES))]
    res = lambda v: 0.5 * (1.0 + np.tanh((x - B @ v[:16]) / math.exp(v[16]))) - data[:n]
    v = np.zeros(17)
    for width in (1.0, 0.5, 0.25):  # from a wide profile to a narrow one
        v = np.r_[least_squares(lambda u: res(np.r_[u, math.log(width)]), v[:16]).x, math.log(width)]
    v = least_squares(res, v).x
    ch = np.cosh(gamma(math.exp(v[16])) * T_OBS[0])
    return np.r_[v[:8] / ch, v[8:16] / ch, v[16]]


# ---- optimization loop ----
class Loop:
    """Misfit and gradient for the optimizers, with the count n of simulations and the trace of (n, unknowns)."""

    def __init__(self, pts, data, model, h=1e-6):
        self.pts, self.data, self.model, self.h = pts, data, model, h
        self.norm = data.std() * math.sqrt(data.size)
        self.n, self.trace, self.last = 0, [], None

    @staticmethod
    def unknowns(p):
        return np.r_[p[:16] * SCALE, p[16] + math.log(D_START)]

    @staticmethod
    def params(th):
        return np.r_[th[:16] / SCALE, th[16] - math.log(D_START)]

    def residual(self, p):
        if self.last is None or not np.array_equal(self.last[0], p):
            r = (forward(self.unknowns(p), self.pts, self.model)[0] - self.data) / self.norm
            self.n += 1
            self.trace.append((self.n, self.unknowns(p)))
            self.last = (p.copy(), r)
        return self.last[1]

    def jacobian(self, p):
        r = self.residual(p)
        q = np.array([self.unknowns(p + self.h * e) for e in np.eye(17)])
        self.n += 17
        return (((forward(q, self.pts, self.model) - self.data) / self.norm - r) / self.h).T

    def misfit(self, p):
        r = self.residual(p)
        return float(r @ r), 2.0 * self.jacobian(p).T @ r


def amplitude_error(th, name):
    """Largest relative error of the amplitudes over the true modes."""
    t = truth(name)
    a, at = np.hypot(th[:8], th[8:16]), np.hypot(t[:8], t[8:16])
    return float(np.max(np.abs(a[at > 0] / at[at > 0] - 1.0)))


def count(task):
    """One loop: number of simulations until every true amplitude stays within TOL, and until convergence."""
    model, case, optimizer, seed, n_obs = task
    name, kind = CASES[case]
    t0 = time.time()
    pts, data = observations(name, model, seed, n_obs)
    loop = Loop(pts, data, model)
    p0 = Loop.params(start(kind, pts, data, seed))
    lo, hi = (math.log(d / D_START) for d in D_RANGE)
    if optimizer == "least_squares":  # trust region on all observed values
        least_squares(loop.residual, p0, jac=loop.jacobian, max_nfev=100,
                      bounds=(np.r_[np.full(16, -np.inf), lo], np.r_[np.full(16, np.inf), hi]))
    else:  # gradient of the misfit only
        minimize(loop.misfit, p0, jac=True, method="L-BFGS-B", bounds=[(None, None)] * 16 + [(lo, hi)])
    err = [(n, amplitude_error(th, name)) for n, th in loop.trace]
    within = None
    for n, e in reversed(err):
        if e > TOL:
            break
        within = n
    return dict(model=model, case=case, optimizer=optimizer, seed=seed, n_obs=n_obs, n_within_1pct=within,
                n_total=loop.n, error_start=err[0][1], error_end=err[-1][1],
                delta_end=math.exp(loop.trace[-1][1][16]) / DELTA,
                wall_s=round(time.time() - t0, 1))


def table(rec):
    """Print the ranges over the seeds, and the loop cost at the measured cost of one iLES to t/tau_0 = 1.13."""
    sel = lambda **k: [r for r in rec if all(r[a] == b for a, b in k.items())]
    span = lambda v: "%d-%d" % (min(v), max(v)) if min(v) != max(v) else "%d" % v[0]
    for case in CASES:
        for model in ("modes", "sheet"):
            row = []
            for opt in ("least_squares", "lbfgs"):
                q = sel(case=case, model=model, optimizer=opt)
                row.append("%s %s (converged %s), %d seeds" % (
                    opt, span([r["n_within_1pct"] for r in q]), span([r["n_total"] for r in q]), len(q))
                           if q else opt + " -")
            print("%-14s %-6s %s" % (case, model, " | ".join(row)))
    rows = csv.DictReader(open(ROOT / "results" / "bench" / "cost_table_matched.csv", encoding="utf-8"))
    cost = {(r["case"], int(r["npts"])): float(r["iles_core_h_allin"]) for r in rows if float(r["horizon"]) == 20.0}
    for case, name in (("single_linear", "single"), ("mm_random", "mm")):
        for opt in ("least_squares", "lbfgs"):
            n = [r["n_total"] for r in sel(case=case, optimizer=opt)]
            for npts in (140, 280, 560, 1120) if n else ():
                c = cost[(name, npts)]
                print("%-14s %-13s N_pts %4d: %.4f core-h per simulation, loop %.2f to %.2f core-h, %.2f to %.2f times "
                      "one inverse network" % (case, opt, npts, c, min(n) * c, max(n) * c,
                                               min(n) * c / NET, max(n) * c / NET))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", nargs="+", default=["modes", "sheet"], choices=["modes", "sheet"])
    ap.add_argument("--case", nargs="+", default=list(CASES), choices=list(CASES))
    opts = ["least_squares", "lbfgs"]
    ap.add_argument("--optimizer", nargs="+", default=opts, choices=opts)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=3, help="processes, one loop each")
    ap.add_argument("--n-obs", type=int, default=512, help="points per observation time")
    ap.add_argument("--table", action="store_true", help="print the ranges of the stored records and stop")
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    a = ap.parse_args()
    if not a.table:
        tasks = [(m, c, o, k, a.n_obs) for m in a.model for c in a.case for o in a.optimizer for k in range(a.seeds)]
        new = []
        with multiprocessing.Pool(a.jobs) as pool:
            for r in pool.imap_unordered(count, tasks):
                new.append(r)
                print(json.dumps(r), flush=True)
        key = lambda r: (r["model"], r["case"], r["optimizer"], r["seed"])
        rec = {key(r): r for r in (json.load(open(a.out, encoding="utf-8")) if a.out.exists() else []) + new}
        a.out.write_text(json.dumps([rec[k] for k in sorted(rec)], indent=1) + "\n", encoding="utf-8")
    table(json.load(open(a.out, encoding="utf-8")))


if __name__ == "__main__":
    main()
