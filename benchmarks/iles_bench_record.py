"""Write OUTDIR/run.json, the record of one repeat of iles_bench.sh, which calls this program.

    python iles_bench_record.py OUTDIR RC T0 T1 NPTS RANKS CASE START CYCLES DELTA_N FROM BENCH_JSON
"""
import json
import os
import sys


def kv(path):
    d = {}
    try:
        with open(path) as f:
            for line in f:
                k, _, v = line.rstrip('\n').partition('=')
                d[k] = v
    except OSError:
        pass
    return d


def main():
    out, rc, t0, t1, npts, ranks, case, start, cycles, dn, frm, bj = sys.argv[1:13]
    tmo = int(os.environ.get('BENCH_TIMEOUT_S', '0') or 0)
    timed_out = tmo > 0 and int(rc) in (124, 137)
    rec = dict(schema='iles-bench-run-1', outdir=out, exit_code=int(rc),
               status='timeout' if timed_out else ('bench' if bj else 'failed'), npts=int(npts), ranks=int(ranks),
               case=case, start=start, from_path=frm or None, cycles=int(cycles), delta_n=float(dn),
               warmup=int(os.environ.get('RT_BENCH_WARMUP', '5')),
               warmup_s=float(os.environ.get('RT_BENCH_WARMUP_S', '0') or 0),
               probes=int(os.environ.get('RT_BENCH_PROBES', '2')), timeout_s=tmo, timed_out=timed_out,
               mpirun_wall_s=float(t1) - float(t0), bench_json=bj or None,
               dumps_kept=os.environ.get('KEEP_DUMPS') == '1',
               before=kv(os.path.join(out, 'probe_before.txt')), after=kv(os.path.join(out, 'probe_after.txt')),
               deck='benchmarks/iles_bench_deck.py', command='mpirun -np %s python iles_bench_deck.py %s' % (ranks, npts),
               taskset=os.environ.get('TASKSET') or None, mpirun_opts=os.environ.get('MPIRUN_OPTS') or None,
               production_launch=not (os.environ.get('TASKSET') or os.environ.get('MPIRUN_OPTS')),
               env={k: os.environ.get(k) for k in ('RT_CASE', 'RT_DELTA_N', 'RT_BENCH_CYCLES', 'RT_BENCH_WARMUP',
                                                   'RT_BENCH_WARMUP_S', 'RT_BENCH_PROBES', 'RT_BENCH_FROM',
                                                   'BENCH_TIMEOUT_S', 'OMP_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE',
                                                   'PYTHONPATH')})
    msg = 'no bench.json (see %s/log.txt)' % out
    if timed_out:
        msg = 'stopped after the %d-s limit (timeout); %s' % (tmo, msg)
    if bj:
        with open(bj) as f:
            b = json.load(f)
        s = b.get('solver_s_per_cycle') or {}
        if not timed_out:
            rec['status'] = b.get('status')
        rec['result'] = dict(status=b.get('status'), median_s_per_cycle=s.get('median'), mean_s_per_cycle=s.get('mean'),
                             warmup_cycles=b.get('warmup'), warmup_wall_s=b.get('warmup_wall_s'), min=s.get('min'),
                             max=s.get('max'), grind_core_ns_per_cell_cycle=b.get('grind_core_ns_per_cell_cycle'),
                             setup_s=b.get('setup_s'), probe_s_median=b.get('probe_s_median'),
                             mem_peak_mb_per_rank=b.get('mem_peak_mb_per_rank'),
                             subnormal_end=(b.get('subnormal') or {}).get('end', {}) and
                             b['subnormal']['end'].get('subnormal'))
        if s.get('median'):
            msg = '%s, mean %.4f, median %.4f s/cycle over %d cycles after %s warm-up cycles' % (
                b.get('status'), s.get('mean') or float('nan'), s['median'], s.get('n', 0), b.get('warmup'))
    tmp = os.path.join(out, 'run.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(rec, f, indent=1)
    os.replace(tmp, os.path.join(out, 'run.json'))
    print('iles_bench: exit %s, mpirun %.1f s, %s' % (rc, float(t1) - float(t0), msg))


if __name__ == '__main__':
    main()
