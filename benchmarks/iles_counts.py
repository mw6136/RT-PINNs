"""Cycles, outputs, and logged times of the stored iLES, for the cost tables and the plan of the timings.

    python benchmarks/iles_counts.py [--out results/bench/iles/production_counts.json]

Reads the folders results/pyranda/RT_2D_* of the simulations that have ended. RT_2D_cfl0.5_N1120 continues RT_2D_N1120
from t = 36 at CFL 0.5, and the counts of a continued simulation start at t = 0.
"""
import argparse
import glob
import math
import os
import re

import numpy as np

from bench_common import BENCH, ROOT, read_json, write_json

PROD = os.path.join(ROOT, 'results', 'pyranda')
OUT_DEFAULT = os.path.join(BENCH, 'iles', 'production_counts.json')
SEG_DT = 2.0  # segment length for the s per cycle (time units)
MIN_SEG_CYCLES = 50  # shorter segments are merged into the next one
MILESTONE_DT = 5.0


def fastest_segment(ts, t_from):
    """The segment after t_from with the least solver time per cycle, among those of about SEG_DT time units."""
    t, cyc, wall = ts['t'], ts['cycle'], ts['wall_solver']
    segs, i, last = [], 0, len(t) - 1
    while i < last:
        j = i + 1
        while j < last and (t[j] - t[i] < SEG_DT - 1e-9 or cyc[j] - cyc[i] < MIN_SEG_CYCLES):
            j += 1
        n = int(cyc[j] - cyc[i])
        if t[i] >= t_from - 1e-9:
            segs.append(dict(t0=round(float(t[i]), 3), t1=round(float(t[j]), 3), cycles=n,
                             solver_s_per_cycle=round(float(wall[j] - wall[i]) / n, 4)))
        i = j
    return min(segs, key=lambda s: s['solver_s_per_cycle'])


def cycles_at(ts):
    """{t: cycle} at every MILESTONE_DT time units up to the last output."""
    k = np.round(ts['t'] / MILESTONE_DT)
    hit = (k > 0) & (np.abs(ts['t'] - k * MILESTONE_DT) < 1e-6)
    return {'%g' % (m * MILESTONE_DT): int(c) for m, c in zip(k[hit], ts['cycle'][hit])}


def count_files(d, after=-1.0, upto=math.inf):
    """Number of fields dumps and of video frames in folder d with after < t <= upto."""
    def count(pattern):
        times = [float(re.search(r'_t([0-9.]+)\.npz$', p).group(1)) for p in glob.glob(os.path.join(d, pattern))]
        return sum(after + 1e-9 < t <= upto + 1e-9 for t in times)
    return dict(n_fields_dumps=count('fields_t*.npz'), n_video_frames=count(os.path.join('video', 'video_t*.npz')))


def one_run(d):
    """Counts of the simulation in folder d, None if it has not ended."""
    perf = read_json(os.path.join(d, 'perf.json'))
    if perf is None:
        return None
    meta, fork = read_json(os.path.join(d, 'meta.json')), read_json(os.path.join(d, 'fork.json'))
    with np.load(os.path.join(d, 'timeseries.npz')) as z:
        ts = {k: z[k] for k in ('t', 'cycle', 'wall_solver')}
    return dict(npts=perf['npts'], case=meta['ic_case'], cfl=meta['CFL'], nprocs=perf['nprocs'], status=perf['status'],
                t_end=round(perf['t_end'], 4), cycles=perf['cycles'], cycles_at_t=cycles_at(ts), n_outputs=len(ts['t']),
                **count_files(d), fork=fork and {k: fork[k] for k in ('parent', 't', 'cycle')},
                logged={k: round(perf[k], 2) for k in ('wall_setup_s', 'wall_record_s', 'wall_fields_s')},
                fastest_segment=fastest_segment(ts, fork['t'] if fork else 0.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', default=OUT_DEFAULT)
    ap.add_argument('--prod', default=PROD, help='folder of the simulations (default results/pyranda)')
    a = ap.parse_args()
    runs = {os.path.basename(d): one_run(d) for d in sorted(glob.glob(os.path.join(a.prod, 'RT_2D_*')))}
    runs = {nm: r for nm, r in runs.items() if r}
    if not runs:
        raise SystemExit('no simulation that has ended in %s' % a.prod)
    for nm, r in runs.items():
        if r['fork']:  # the outputs of the first simulation up to the fork are stored in the folder of the second
            t, parent = r['fork']['t'], r['fork']['parent']
            own = count_files(os.path.join(a.prod, parent), after=t)
            moved = count_files(os.path.join(a.prod, nm), upto=t)
            runs[parent].update({k: own[k] + moved[k] for k in own})
    write_json(a.out, runs=runs)
    for nm, r in runs.items():
        print('%-20s %-10s t_end %7.2f %6d cycles' % (nm, r['status'], r['t_end'], r['cycles']))
    print('written %s' % a.out)


if __name__ == '__main__':
    main()
