"""Write the plan of the iLES benchmarks: grid, ranks, start state, cycles, repeats, and expected minutes of each.

    python benchmarks/iles_plan.py [--out results/bench/iles/plan.json]

Every grid is timed at its production rank count from the state at t = 30. On the 1120 grid, other start states and the
multi-mode case check that the cost per cycle does not depend on the flow. The expected minutes are estimates from
the times that the stored simulations logged.
"""
import argparse
import os

from bench_common import BENCH, load, write_json

COUNTS = os.path.join(BENCH, 'iles', 'production_counts.json')
OUT = os.path.join(BENCH, 'iles', 'plan.json')
WARMUP = 5
WARMUP_S = 120.0  # seconds, until the clocks have settled at their sustained level
PROBES = 2  # timed dumps per kind of output
LAUNCH_S = 20.0  # per repeat: load probes, start of mpirun and Python, record
LOAD_S = {140: 0.5, 280: 1.0, 560: 2.5, 1120: 6.0}  # reading the start state
RANKS = {140: 1, 280: 1, 560: 2, 1120: 4}  # production rank counts
DELTA_N = {140: 212, 280: 256, 560: 256, 1120: 256}  # interface thickness 2 Lx / DELTA_N

# id, npts, case, start, timed cycles, repeats, role
BENCHMARKS = [
    ('N140_single_t30', 140, 'single', 't30', 150, 3, 'cost: N140 d212, both cases'),
    ('N280_single_t30', 280, 'single', 't30', 80, 3, 'cost: N280, both cases'),
    ('N560_single_t30', 560, 'single', 't30', 40, 3, 'cost: N560, both cases'),
    ('N1120_single_t30', 1120, 'single', 't30', 30, 3, 'cost: N1120 single mode (both CFL 1 and CFL 0.5 parts)'),
    ('N1120_mm_t30', 1120, 'mm', 't30', 30, 3, 'check: multi-mode against single mode on the same grid; cost: N1120 mm'),
    ('N1120_single_fresh', 1120, 'single', 'fresh', 30, 3, 'check: fresh start (t = 0) against the t = 30 state'),
    ('N1120_single_t5', 1120, 'single', 't5', 30, 1, 'check: early state (t = 5, subnormal census) against t = 30'),
    ('N1120_mm_t60', 1120, 'mm', 't60', 30, 1, 'check: a late state (t = 60, multi-mode) against t = 30'),
]


def grid_estimates(runs):
    """{npts: times in s}: the fastest segment of the stored simulations of a grid, and the longest setup and dumps."""
    out = {}
    for n in sorted({r['npts'] for r in runs.values()}):
        grid = {nm: r for nm, r in runs.items() if r['npts'] == n}
        nm = min(grid, key=lambda k: grid[k]['fastest_segment']['solver_s_per_cycle'])
        seg = grid[nm]['fastest_segment']
        out[n] = dict(
            s_per_cycle=seg['solver_s_per_cycle'],
            s_per_cycle_from='%s, t = %s-%s (%d cycles)' % (nm, seg['t0'], seg['t1'], seg['cycles']),
            setup_s=max(r['logged']['wall_setup_s'] for r in grid.values()),
            record_per_output_s=round(max(r['logged']['wall_record_s'] / r['n_outputs'] for r in grid.values()), 3),
            fields_dump_s=round(max(r['logged']['wall_fields_s'] / r['n_fields_dumps'] for r in grid.values()), 3))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--counts', default=COUNTS)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    G = grid_estimates(load(a.counts, 'iles_counts.py')['runs'])
    items, total = [], 0.0
    for bid, n, case, start, cyc, rep, role in BENCHMARKS:
        if n not in G:  # no stored simulation of this grid to start from
            continue
        g = G[n]
        kinds = 3 if n == 1120 else 2  # diagnostics alone (only at 1120), video, fields
        probes_s = PROBES * ((kinds - 1) * g['record_per_output_s'] + g['record_per_output_s'] + g['fields_dump_s'])
        first_s = g['record_per_output_s'] + g['fields_dump_s']  # the dump written at the start state
        pre = g['setup_s'] + (LOAD_S[n] if start != 'fresh' else 0.0) + first_s + WARMUP * g['s_per_cycle']
        per = LAUNCH_S + max(pre, WARMUP_S) + cyc * g['s_per_cycle'] + probes_s
        mins = rep * per / 60.0
        total += mins
        items.append(dict(
            id=bid, npts=n, nx=7 * n // 5, ny=n, delta_n=DELTA_N[n], ranks=RANKS[n], case=case, start=start,
            cycles=cyc, warmup=WARMUP, warmup_s=WARMUP_S, probes=PROBES, repeats=rep, role=role,
            outdir_pattern='results/bench/iles/runs/%s/r<k>' % bid,
            command='RT_BENCH_WARMUP_S=%g bash benchmarks/iles_bench.sh %d %d %s %s %d results/bench/iles/runs/%s/r1'
                    % (WARMUP_S, n, RANKS[n], case, start, cyc, bid),
            est_s_per_cycle=g['s_per_cycle'], est_s_per_cycle_from=g['s_per_cycle_from'],
            est_setup_s=g['setup_s'], est_probes_s=round(probes_s, 1), est_repeat_s=round(per, 1),
            expected_minutes=round(mins, 1)))
    rounds = max(b['repeats'] for b in items)
    order = []
    for r in range(1, rounds + 1):
        ids = [b['id'] for b in items if b['repeats'] >= r]
        order += ['%s/r%d' % (i, r) for i in (ids if r % 2 else ids[::-1])]
    write_json(
        a.out, script='benchmarks/iles_plan.py',
        launch='each repeat: bash benchmarks/iles_bench.sh, plain `mpirun -np RANKS` as in production',
        warmup=WARMUP, warmup_s=WARMUP_S, probes_per_kind=PROBES, rounds=rounds, order=order, benchmarks=items,
        expected_minutes_total=round(total, 1),
        estimates=dict(grids=G, launch_overhead_s=LAUNCH_S, load_s=LOAD_S))
    print('%-20s %5s %3s %-6s %-6s %6s %4s %9s %9s' % ('id', 'N', 'np', 'case', 'start', 'cycles', 'rep', 's/cyc est',
                                                       'minutes'))
    for b in items:
        print('%-20s %5d %3d %-6s %-6s %6d %4d %9.3f %9.1f' % (b['id'], b['npts'], b['ranks'], b['case'], b['start'],
                                                               b['cycles'], b['repeats'], b['est_s_per_cycle'],
                                                               b['expected_minutes']))
    print('expected minutes: %.1f (%d repeats in %d rounds); written %s' % (total, len(order), rounds, a.out))


if __name__ == '__main__':
    main()
