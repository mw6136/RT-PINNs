"""Summary of the iLES timings, and the resulting cost of every stored simulation.

    python benchmarks/iles_bench_summary.py [--out results/bench/iles/summary.json]

Reads the plan of iles_plan.py, the repeats RUNS/<id>/r<k>/ of iles_bench.sh, and the counts of iles_counts.py. Also
writes the costs to cost_table_iles.csv. The cost of a simulation is setup + s per cycle x cycles + output dumps, and
a cycle takes the time of the slowest rank.
"""
import argparse
import glob
import os

import numpy as np

from bench_common import BENCH, judge, load, read_json, rnd, write_csv, write_json

HERE = os.path.join(BENCH, 'iles')
# largest use just before and after a repeat
USE_MAX = {'win_cpu_pct': ('CPU % of Windows', 20.0), 'busy_vcpus_3s': ('vCPUs of WSL', 0.5)}
ON_CORE_MIN = 0.95  # least CPU time over wall time of a rank
MODE = {'single': 'single-mode', 'mm': 'multi-mode'}
# pairs of benchmarks on the 1120 grid that must have the same s per cycle
STATE_CHECKS = {'mm_vs_single_1120': ('N1120_mm_t30', 'N1120_single_t30'),
                'fresh_vs_t30_1120': ('N1120_single_fresh', 'N1120_single_t30'),
                't5_vs_t30_1120': ('N1120_single_t5', 'N1120_single_t30'),
                't60_vs_t30_1120_mm': ('N1120_mm_t60', 'N1120_mm_t30')}
COLUMNS = ['folder', 'npts', 'case', 'ranks', 'status', 't_end', 'cycles', 'bench', 's_per_cycle',
           'solver_core_h', 'setup_s', 'output_s', 'total_core_h', 'role', 'basis']


# ---- timings ----
def failed_checks(b, run, spec):
    """Checks that a repeat did not pass, from bench.json and run.json."""
    use = [(f'{name} {when}', float(run[when].get(key) or 0.0), limit)
           for when in ('before', 'after') for key, (name, limit) in USE_MAX.items()]
    out = [f'{name}: {value:g} (limit {limit:g})' for name, value, limit in use if value > limit]
    if min(b['cpu_over_wall_timed']) < ON_CORE_MIN:
        out.append('a rank was not on a core all the time')
    if not run['production_launch']:
        out.append('launched with other options than the stored simulations')
    if any(run[k] < spec[k] for k in ('cycles', 'warmup')):
        out.append('fewer cycles than planned')
    return out


def read_repeat(path, spec):
    """Values of the repeat with this bench.json of the planned benchmark `spec`, None if it did not reach the end."""
    b, folder = read_json(path), os.path.dirname(os.path.dirname(path))
    run = read_json(os.path.join(folder, 'run.json'))
    if run is None or b['status'] != 'bench':
        return None
    pace = np.max([r['wall'] for r in b['per_rank']], axis=0)[b['warmup']:]  # wall time of each cycle, slowest rank
    n = pace.size // 3
    return dict(name=os.path.basename(folder), mean_s=float(pace.mean()),
                drift=float((pace[-n:].mean() - pace[:n].mean()) / pace.mean()) if n > 1 else None,
                cpu_over_wall=float(np.mean(b['cpu_over_wall_timed'])), setup_s=b['setup_s'],
                probe_s=b['probe_s_median'], mem_peak_mb_per_rank=b['mem_peak_mb_per_rank'],
                failed=failed_checks(b, run, spec))


def benchmarks(plan, runs):
    """{id: timings} of the benchmarks of the plan that have repeats in the folder `runs`. The s per cycle is the median
    over the repeats of the mean cycle time."""
    S = {}
    for spec in plan['benchmarks']:
        files = sorted(glob.glob(os.path.join(runs, spec['id'], 'r[0-9]', 'BENCH_RT_2D_*', 'bench.json')))
        reps = [r for r in (read_repeat(f, spec) for f in files) if r]
        if not reps:
            continue
        used, quality, why = judge(reps, spec['repeats'])
        means = [r['mean_s'] for r in used]
        m = float(np.median(means))
        S[spec['id']] = dict(
            {k: spec[k] for k in ('npts', 'ranks', 'case', 'start', 'cycles')}, quality=quality, quality_why=why,
            s_per_cycle=rnd(m, 5), spread_pct=rnd(100 * (max(means) - min(means)) / m, 2),
            cpu_over_wall_mean=rnd(np.mean([r['cpu_over_wall'] for r in used]), 3),
            setup_s=rnd(np.median([r['setup_s'] for r in used]), 3),
            probe_s={k: rnd(np.median([r['probe_s'][k] for r in used])) for k in used[0]['probe_s']},
            mem_peak_mb_per_rank=[max(v) for v in zip(*(r['mem_peak_mb_per_rank'] for r in used))],
            repeats=[{k: rnd(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in reps])
    return S


def state_checks(S):
    """Ratios of the s per cycle of STATE_CHECKS, the same if within 3 % or within the spread of the repeats."""
    out = {}
    for name, (a, b) in STATE_CHECKS.items():
        if a in S and b in S:
            ratio = S[a]['s_per_cycle'] / S[b]['s_per_cycle']
            tol = max(0.03, S[a]['spread_pct'] / 100.0, S[b]['spread_pct'] / 100.0)
            out[name] = dict(num=a, den=b, ratio=rnd(ratio), tolerance=rnd(tol), same=abs(ratio - 1.0) <= tol)
    return out


# ---- cost of the simulations ----
def benchmark_of(S, r):
    """(id, basis) of the benchmark for simulation r: this grid and case, else this grid in single mode, else None."""
    for case in (r['case'], 'single'):
        bid = 'N%d_%s_t30' % (r['npts'], case)
        if bid in S:
            return bid, '%s benchmark of this grid' % MODE[case]
    return None, None


def cost_s(b, cycles, outputs):
    """(solver, output, total) wall time in s of `cycles` cycles with the numbers of outputs in `outputs`."""
    n, n_video, n_fields = (outputs[k] for k in ('n_outputs', 'n_video_frames', 'n_fields_dumps'))
    p = b['probe_s']
    out = n_fields * p['fields'] + max(0, n_video - n_fields) * p['video'] \
        + max(0, n - max(n_video, n_fields)) * p.get('diag', p['video'])
    solver = b['s_per_cycle'] * cycles
    return solver, out, b['setup_s'] + solver + out


def cost_rows(S, runs):
    """One row per simulation, and one for the two parts of a continued one, whose cycles the second part holds."""
    rows, second = [], {r['fork']['parent']: nm for nm, r in runs.items() if r['fork']}
    for nm, r in sorted(runs.items(), key=lambda kv: (kv[1]['npts'], kv[1]['case'], kv[0])):
        bid, basis = benchmark_of(S, r)
        if bid is None:
            continue
        b = S[bid]
        solver, out, total = cost_s(b, r['cycles'], r)
        row = dict({k: r[k] for k in ('npts', 'case', 'status', 't_end', 'cycles')}, ranks=r['nprocs'], bench=bid,
                   s_per_cycle=b['s_per_cycle'], solver_core_h=rnd(solver * r['nprocs'] / 3600, 3))
        rows.append(dict(row, folder=nm, role='continued in %s' % second[nm] if nm in second else 'result', basis=basis,
                         setup_s=b['setup_s'], output_s=rnd(out, 1),
                         total_core_h=rnd(total * r['nprocs'] / 3600, 3)))
        if r['fork']:
            rows.append(dict(row, folder='single_N1120 (composite)', role='result (single mode, N1120)',
                             basis='CFL 1 to t = %g, then CFL 0.5' % r['fork']['t']))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--plan', default=os.path.join(HERE, 'plan.json'))
    ap.add_argument('--runs', default=os.path.join(HERE, 'runs'))
    ap.add_argument('--counts', default=os.path.join(HERE, 'production_counts.json'))
    ap.add_argument('--out', default=os.path.join(HERE, 'summary.json'))
    ap.add_argument('--csv', default=os.path.join(HERE, 'cost_table_iles.csv'))
    a = ap.parse_args()
    S = benchmarks(load(a.plan, 'iles_plan.py'), a.runs)
    if not S:
        raise SystemExit(f'no timings in {a.runs}: make those of {a.plan} first')
    checks, rows = state_checks(S), cost_rows(S, load(a.counts, 'iles_counts.py')['runs'])
    write_json(a.out, benchmarks=S, checks=checks, cost_table=rows)
    write_csv(a.csv, COLUMNS, rows)
    for bid, s in S.items():
        print('%-20s %8.5f s per cycle, spread %.2f %%, %s' % (bid, s['s_per_cycle'], s['spread_pct'],
                                                             '; '.join([s['quality']] + s['quality_why'])))
    for name, c in checks.items():
        print('%-20s ratio %.4f (tolerance %.3f): %s' % (name, c['ratio'], c['tolerance'],
                                                       'same' if c['same'] else 'different'))
    print('written %s and %s' % (a.out, a.csv))


if __name__ == '__main__':
    main()
