"""Cost of the iLES (pyranda) and of the neural solver (rtpinn) in core-hours, from the timings of both.

    python benchmarks/cost_table.py [--out results/bench/cost_table.json]

Writes cost_table.csv (one row per simulation, training, and chain window), cost_table_matched.csv (both solvers to the
same time), and cost_table_inference.csv (seconds per snapshot of the networks). The "solver" columns hold the time
stepping or the optimization alone, and the "allin" columns include the setup and the outputs.
"""
import argparse
import itertools
import statistics as st
from pathlib import Path

import numpy as np

import iles_bench_summary as IBS
import nn_cost_table as NCT
from bench_common import BENCH, DRIFT_MAX, MACHINE, ROOT, load, read_json, rel, rnd, write_csv, write_json

INPUTS = {'iles_plan': 'iles/plan.json', 'iles_runs': 'iles/runs', 'iles_counts': 'iles/production_counts.json',
          'nn_plan': 'nn/plan.json', 'nn_base': 'nn', 'nn_counts': 'nn/production_counts.json'}  # in results/bench
HORIZONS = (15.0, 20.0, 30.0, 70.0)
# cases of the matched rows: chain, iLES case, label, and end of the validated time, up to which the PDE residual is
# below half that of a frozen field
CASES = {'single': ('nl05_chain_w5', 'single', 'single mode', 17.5), 'mm': ('mm_chain', 'mm', 'multi-mode', 15.0),
         'single_w20': ('nl05_chain_w20', 'single', 'single mode, windows of 20 time units (nl05_chain_w20),', 20.0)}
DT_OUT, DT_FIELDS = 0.5, 5.0  # intervals of the iLES outputs (diagnostics, fields)
COLUMNS = ['side', 'kind', 'run', 'part', 'role', 'status', 'quality', 'basis', 'bench_or_class', 'unit', 'n_units',
           'ranks_or_threads', 't_end', 's_per_unit_solver', 's_per_unit_allin', 'wall_h_solver', 'wall_h_allin',
           'core_h_solver', 'core_h_allin', *('core_h_%s_t%g' % (k, t) for t in HORIZONS for k in ('solver', 'allin')),
           'cpu_per_wall', 'note']
MATCHED_COLUMNS = ['label', 'case', 'horizon', 'within_trust_horizon', 'npts', 'quality', 'iles_run', 'iles_ranks',
                   'iles_cycles', 'iles_s_per_cycle', 'iles_core_h_solver', 'iles_core_h_allin', 'iles_wall_h_allin',
                   'iles_quality', 'nn_chain', 'nn_windows', 'nn_covers_to', 'nn_threads', 'nn_core_h_train_solver',
                   'nn_core_h_train_allin', 'nn_train_quality', 'nn_eval_snapshots', 'nn_eval_threads',
                   'nn_eval_core_h', 'nn_eval_quality', 'nn_core_h_allin', 'nn_over_iles_solver', 'nn_over_iles_allin',
                   'nn_note', 'nn_eval_note']
INFERENCE_COLUMNS = ['net', 't', 'window', 'N', 'points', 'threads', 'mode', 's_per_snapshot', 'core_s_per_snapshot',
                     'points_per_s', 'quality', 'other_cores', 'why', 'file']


def worst(qualities):
    """'flagged' if one of the qualities is, None if one is missing, else 'clean'."""
    q = set(qualities)
    return None if None in q else 'flagged' if 'flagged' in q else 'clean'


def total(rows, key):
    """Sum of a column, None if a value is missing."""
    v = [r.get(key) for r in rows]
    return None if None in v else rnd(sum(v))


def ratio(a, b):
    return rnd(a / b, 3) if a and b else None


def cost(solver_s, total_s, n, procs, digits):
    """Cost columns of n cycles or epochs on `procs` ranks or threads, from the wall times in s."""
    return dict(s_per_unit_solver=rnd(solver_s / n, digits), s_per_unit_allin=rnd(total_s / n, digits),
                wall_h_solver=rnd(solver_s / 3600.0), wall_h_allin=rnd(total_s / 3600.0),
                core_h_solver=rnd(solver_s * procs / 3600.0), core_h_allin=rnd(total_s * procs / 3600.0))


# ---- iLES ----
def cost_to(b, r, t):
    """(cycles, cost columns) of simulation r from t = 0 to t, (None, {}) if it ended before."""
    n = r['cycles_at_t'].get('%g' % t)
    if n is None:
        return None, {}
    dt = dict(n_outputs=DT_OUT, n_video_frames=1.0 if r['npts'] >= 1120 else 0.5, n_fields_dumps=DT_FIELDS)
    solver, _, all_in = IBS.cost_s(b, n, {k: int(t / v + 1e-9) + 1 for k, v in dt.items()})
    return n, cost(solver, all_in, n, r['nprocs'], 5)


def part_rows(base, b, nm, r, first):
    """Rows for the solver cycles of the two parts of a continued simulation: `first` up to the fork, and r after it."""
    parent, t, n = (r['fork'][k] for k in ('parent', 't', 'cycle'))
    parts = (('part 1: CFL %g, t = 0-%g (to the fork point)' % (first['cfl'], t), parent, first, n),
             ('part 2: CFL %g, t = %g-%s' % (r['cfl'], t, r['t_end']), nm, r, r['cycles'] - n))
    return [dict(base, kind='part', run=run, part=part, role='part of the composite', status=q['status'],
                 t_end=q['t_end'], n_units=k, note='solver cycles only (total = solver)',
                 **cost(b['s_per_cycle'] * k, b['s_per_cycle'] * k, k, r['nprocs'], 5)) for part, run, q, k in parts]


def iles_rows(S, runs):
    """(rows, {(case, npts): (row, counts, timings)}) of the simulations on the timed grids. A continued simulation has
    a row for the whole, followed by the two parts."""
    rows, sims = [], {}
    parents = {r['fork']['parent'] for r in runs.values() if r['fork']}
    for nm, r in sorted(runs.items(), key=lambda kv: (kv[1]['npts'], kv[1]['case'], kv[0])):
        bid, basis = IBS.benchmark_of(S, r)
        if bid is None or nm in parents:
            continue
        b, n, ranks, cfl = S[bid], r['cycles'], r['nprocs'], 'CFL %s' % r['cfl']
        base = dict(side='iles', status=r['status'], quality=b['quality'], basis='measured: ' + basis, unit='cycle',
                    bench_or_class=bid, ranks_or_threads=ranks, t_end=r['t_end'], cpu_per_wall=b['cpu_over_wall_mean'])
        row = dict(base, kind='run', run=nm, part='whole simulation', role='result', n_units=n)
        rows.append(row)
        if r['fork']:
            first = runs[r['fork']['parent']]
            cfl = 'CFL %g to t = %g, then CFL %g' % (first['cfl'], r['fork']['t'], r['cfl'])
            row.update(run='%s + %s' % (r['fork']['parent'], nm), role='result (composite)',
                       part='%s N%d: %s' % (IBS.MODE[r['case']], r['npts'], cfl))
            rows += part_rows(base, b, nm, r, first)
        solver, _, all_in = IBS.cost_s(b, n, r)
        row.update(cost(solver, all_in, n, ranks, 5), note='whole simulation to t_end = %s (%s)' % (r['t_end'], cfl))
        for t in HORIZONS:
            c = cost_to(b, r, t)[1]
            row.update({'core_h_%s_t%g' % (k, t): c.get('core_h_' + k) for k in ('solver', 'allin')})
        sims[r['case'], r['npts']] = row, r, b
    return rows, sims


# ---- neural solver ----
def chain_row(chain, windows, copies):
    """Total of the windows of a chain. A copied window counts at the original, and a regression fit to iLES fields
    does not count."""
    w = [x for x in windows if x['role'] != 'fit_seed']
    note = 'sum of ' + ', '.join(x['part'] for x in w)
    for source, same in itertools.groupby(copies, lambda e: e['copy_of'].rpartition('/')[0]):
        note += '; copied from %s and counted there: %s' % (source, ', '.join('w%02d' % e['window'] for e in same))
    return dict(side='nn', kind='run', run=chain, part='total', role=windows[-1]['role'], status='finished',
                quality=worst(x['quality'] for x in w), unit='epoch', n_units=sum(x['n_units'] for x in w), note=note,
                basis=', '.join(sorted({x['basis'].split(':')[0] for x in w})),
                ranks_or_threads='/'.join(sorted({str(x['ranks_or_threads']) for x in w})),
                **{k: total(w, k) for k in ('wall_h_solver', 'wall_h_allin', 'core_h_solver', 'core_h_allin')})


def nn_rows(counts, classes):
    """(rows, {chain: rows of the windows}) of the trainings, the first with one total per chain."""
    rows, chains, copies = [], {}, {}
    for e in counts['entries']:
        if e['status'] == 'copy':
            copies.setdefault(e['chain'], []).append(e)
            continue
        c, E, thr = classes[e['class']], e['schedule']['epochs'], e['threads']
        row = dict(side='nn', kind='run', run=e['path'], part='whole training', role=e['role'], status=e['status'],
                   quality=c['quality'], basis=c['basis'], bench_or_class=e['class'], unit='epoch', n_units=E,
                   ranks_or_threads=thr)
        if e['role'] == 'fit_seed':
            s = e['logged_s']
            row.update(quality='flagged', basis='logged time', s_per_unit_allin=rnd(s / E),
                       wall_h_allin=rnd(s / 3600.0), core_h_allin=rnd(s * thr / 3600.0),
                       note='regression fit to iLES fields, not in the total')
        elif c['components']:
            solver, all_in, _ = NCT.entry_cost(e, c['components'])
            row.update(cost(solver, all_in, E, thr, 4), cpu_per_wall=rnd(c['components'].get('cpu_per_wall'), 3))
        if e['chain']:
            row.update(kind='window', run=e['chain'], part='w%02d' % e['window'])
            chains.setdefault(e['chain'], []).append(row)
        else:
            rows.append(row)
    rows += [chain_row(chain, windows, copies.get(chain, [])) for chain, windows in chains.items()]
    return sorted(rows, key=lambda r: (r['role'], r['run'])), chains


def evaluation(inf, net, npts, t_end, edges, train_threads):
    """(core-hours, columns) of evaluating a chain at the output times of the iLES up to t_end, at the smallest timed
    thread count that is not below the one of the training. The first snapshot of a window computes the start state
    (cold), and later ones reuse it (warm), except at N = 1120, where the points exceed the cache."""
    rows = [x for x in inf if x['net'] == net and x['N'] == npts]
    if not rows:
        return None, {}
    counts = sorted({x['threads'] for x in rows})
    threads = min([n for n in counts if n >= train_threads] or counts[-1:])
    rows = [x for x in rows if x['threads'] == threads]
    s = {}  # s per snapshot in every window, by mode
    for mode in ('cold', 'warm'):
        timed = {}
        for x in rows:
            if x['mode'] == mode:
                timed.setdefault(x['window'], []).append(x['s_per_snapshot'])
        if timed:
            s[mode] = np.interp(range(len(edges) - 1), sorted(timed), [st.median(timed[k]) for k in sorted(timed)])
    times = np.arange(round(t_end / DT_OUT) + 1) * DT_OUT
    # a time on the edge of two windows belongs to the earlier one
    windows, n = np.unique(np.maximum(np.searchsorted(edges[:-1], times) - 1, 0), return_counts=True)
    seconds = sum(s['cold'][k] + (m - 1) * s.get('warm', s['cold'])[k] for k, m in zip(windows, n))
    core_h = seconds * threads / 3600.0
    later = 'warm' if 'warm' in s else 'cold (N = %d)' % npts
    note = ('%d snapshots at %d thread(s): the first of each window cold, the others %s; window times interpolated in '
            'k between the measured windows %s' % (len(times), threads, later, sorted({x['window'] for x in rows})))
    return core_h, dict(nn_eval_core_h=rnd(core_h), nn_eval_threads=threads, nn_eval_snapshots=len(times),
                        nn_eval_quality=worst(x['quality'] for x in rows), nn_eval_note=note)


# ---- both solvers to the same time ----
def matched_rows(sims, chains, inf):
    """One row per case, horizon, and grid. A window is trained whole, and a chain that ends before the horizon has no
    values."""
    out = []
    for case, (net, iles_case, label, validated) in CASES.items():
        chain = 'results/growth/' + net
        edges = read_json(ROOT / chain / 'chain.json')['windows']
        for t, npts in itertools.product(HORIZONS, sorted(n for c, n in sims if c == iles_case)):
            sim, r, b = sims[iles_case, npts]
            cycles, iles = cost_to(b, r, t)
            row = dict(label='%s to t = %g, N = %d' % (label, t, npts), case=case, horizon=t, npts=npts,
                       within_trust_horizon=t <= validated, iles_run=sim['run'], iles_ranks=r['nprocs'],
                       iles_cycles=cycles, iles_s_per_cycle=b['s_per_cycle'], iles_quality=b['quality'], nn_chain=chain,
                       **{'iles_' + k: iles.get(k) for k in ('core_h_solver', 'core_h_allin', 'wall_h_allin')})
            out.append(row)
            if t > edges[-1]:
                row['nn_note'] = 'beyond the chain (it ends at t = %g)' % edges[-1]
                continue
            w = [x for x, t0 in zip(chains[chain], edges) if t0 < t]
            threads = sorted({x['ranks_or_threads'] for x in w})
            solver, all_in = total(w, 'core_h_solver'), total(w, 'core_h_allin')
            core_h, columns = evaluation(inf, net, npts, t, edges, threads[-1])
            both = None if None in (all_in, core_h) else rnd(all_in + core_h)
            row.update(columns, nn_windows='-'.join(sorted({w[0]['part'], w[-1]['part']})), nn_covers_to=edges[len(w)],
                       nn_threads='/'.join(map(str, threads)), nn_core_h_train_solver=solver,
                       nn_core_h_train_allin=all_in, nn_train_quality=worst(x['quality'] for x in w),
                       nn_core_h_allin=both, nn_over_iles_solver=ratio(solver, row['iles_core_h_solver']),
                       nn_over_iles_allin=ratio(both, row['iles_core_h_allin']),
                       nn_note='windows needed to cover t = 0-%g (a window is trained whole)' % t)
            row['quality'] = worst(row.get(k) for k in ('iles_quality', 'nn_train_quality', 'nn_eval_quality'))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    for name, path in INPUTS.items():
        ap.add_argument('--' + name.replace('_', '-'), type=Path, default=BENCH / path)
    ap.add_argument('--out', type=Path, default=BENCH / 'cost_table.json')
    a = ap.parse_args()
    S = IBS.benchmarks(load(a.iles_plan, 'iles_plan.py'), a.iles_runs)
    iles, sims = iles_rows(S, load(a.iles_counts, 'iles_counts.py')['runs'])
    counts = load(a.nn_counts, 'nn_counts.py')
    classes = NCT.timings(a.nn_base, counts, load(a.nn_plan, 'nn_plan.py'))
    nn, chains = nn_rows(counts, classes)
    nn = [x for r in nn for x in [r, *chains.get(r['run'], [])]]  # the windows after the total of the chain
    inf = [dict(x, s_per_snapshot=rnd(x['s_per_snapshot']), core_s_per_snapshot=rnd(x['s_per_snapshot'] * x['threads']),
                points_per_s=rnd(x['points_per_s'], 0), other_cores=rnd(x['other_cores'], 3))
           for x in NCT.inference_rows(a.nn_base)]
    matched = matched_rows(sims, chains, inf)
    for c in classes.values():
        c['components'] = {k: rnd(v, 5) for k, v in (c['components'] or {}).items() if v is not None}
    inputs = {k: getattr(a, k) for k in INPUTS}
    write_json(
        a.out, settings=dict(drift_max=DRIFT_MAX, horizons=HORIZONS, dt_outputs=DT_OUT, dt_fields=DT_FIELDS,
                             validated_to={k: v[3] for k, v in CASES.items()}),
        machine=MACHINE,
        inputs={k: dict(path=rel(p), written=(read_json(p) or {}).get('written')) for k, p in inputs.items()},
        iles=dict(benchmarks=S, rows=iles), nn=dict(classes=classes, rows=nn), inference=inf)
    for m in matched:
        print('%-10s t = %2g  N = %4d  core-hours: iLES %s, neural solver %s, ratio %s' % (
            m['case'], m['horizon'], m['npts'],
            *(m.get(k) or '-' for k in ('iles_core_h_allin', 'nn_core_h_allin', 'nn_over_iles_allin'))))
    print('written %s' % a.out)
    for name, columns, rows in (('', COLUMNS, iles + nn), ('_matched', MATCHED_COLUMNS, matched),
                                ('_inference', INFERENCE_COLUMNS, inf)):
        path = a.out.with_name(a.out.stem + name + '.csv')
        write_csv(path, columns, rows)
        print('written %s' % path)


if __name__ == '__main__':
    main()
