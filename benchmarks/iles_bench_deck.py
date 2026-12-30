"""Time the solver cycles and the outputs of the deck iles/pyranda_rt_deck.py (started by iles_bench.sh).

    RT_BENCH_CYCLES=N [RT_BENCH_...=...] mpirun -np NPROC python iles_bench_deck.py NPTS

It reads the deck, puts in the timing code of CHANGES, and executes the result, so that the numerics are those of the
simulations. After RT_BENCH_WARMUP cycles (default 5), but not before RT_BENCH_WARMUP_S seconds from the start (default
0), it times N cycles and RT_BENCH_PROBES outputs of each kind (default 2), and writes BENCH_RT_2D_*/bench.json.
RT_BENCH_FROM names a fields_t*.npz to start from. Checkpoints are off, and the other settings are those of the deck.
"""
import hashlib
import json
import os
import platform
import re
import sys
import time as wallclock

PROD_DECK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'iles', 'pyranda_rt_deck.py')

# ---- settings ----
BENCH_CYCLES = int(os.environ.get('RT_BENCH_CYCLES', '0'))
BENCH_WARMUP = int(os.environ.get('RT_BENCH_WARMUP', '5'))
BENCH_WARMUP_S = float(os.environ.get('RT_BENCH_WARMUP_S', '0') or '0')  # minimum warm-up [s], for a settled CPU clock
BENCH_PROBES = int(os.environ.get('RT_BENCH_PROBES', '2'))
BENCH_FROM = os.path.abspath(os.environ['RT_BENCH_FROM']) if os.environ.get('RT_BENCH_FROM') else ''
assert BENCH_CYCLES >= 1, 'BENCH: set RT_BENCH_CYCLES (timed solver cycles) to 1 or more'
assert BENCH_WARMUP >= 0 and BENCH_PROBES >= 0, 'BENCH: RT_BENCH_WARMUP and RT_BENCH_PROBES must be >= 0'
assert BENCH_WARMUP_S >= 0, 'BENCH: RT_BENCH_WARMUP_S must be >= 0'
assert not BENCH_FROM or os.path.isfile(BENCH_FROM), 'BENCH: RT_BENCH_FROM=%s is not a file' % BENCH_FROM
BENCH = dict(wall=[], cpu=[], dt=[], probes=[], subnormal={}, setup_s=None, load_s=None, k0=0, t_start=0.0,
             cycle_start=0, from_t=None, from_cycle=None, where_start=None,
             W=(BENCH_WARMUP if BENCH_WARMUP_S <= 0 else None), warm_end_s=None)  # W: number of warm-up cycles
BENCH_RK_STAGES = 5  # per cycle of pyranda's rk4


# ---- timing functions ----
# The deck calls them after it has defined the names that are missing here (numpy, ss, M, record, PERF, ...).
# numpy is not imported above, because its import belongs to the setup time.
def bench_where():
    """CPUs this rank may run on, and the one it ran on last (field 39 of /proc/self/stat)."""
    out = dict(cpus_allowed=None, cpu_last=None)
    try:
        out['cpus_allowed'] = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    try:
        with open('/proc/self/stat') as f:
            out['cpu_last'] = int(f.read().rsplit(')', 1)[1].split()[36])
    except (OSError, ValueError, IndexError):
        pass
    return out


def bench_subnormals():
    """Count the subnormal values in all pyranda variables: a dict on rank 0, None on the other ranks (collective).

    Arithmetic with them is several times slower if the build of pyranda does not flush them to zero."""
    tiny = numpy.finfo(numpy.float64).tiny
    cnt, tot = {}, 0
    for name in sorted(ss.variables):
        d = ss.variables[name].data
        a = None if d is None else numpy.asarray(d)
        if a is None or a.dtype != numpy.float64:
            continue
        tot += a.size
        n = int(numpy.count_nonzero((numpy.abs(a) < tiny) & (a != 0.0)))
        if n:
            cnt[name] = n
    allc = M.comm.gather((cnt, tot), root=0)
    if not M.master:
        return None
    per = {}
    for c, _ in allc:
        for name, n in c.items():
            per[name] = per.get(name, 0) + n
    total = sum(x for _, x in allc)
    nsub = sum(per.values())
    return dict(subnormal=nsub, values=total, fraction=(nsub / float(total)) if total else None,
                by_variable=dict(sorted(per.items(), key=lambda kv: -kv[1])))


def bench_load_fields(path):
    """Replace the state by that of a fields file and return (t, cycle) of the file (collective).

    w is set to 0. updateVars runs twice, because the artificial diffusivities need the :dt: of the new state."""
    with numpy.load(path) as z:
        tt, cyc = float(z['t']), int(z['cycle'])
        F = {n: numpy.asarray(z[n], dtype=numpy.float64) for n in ('rho', 'u', 'v', 'p', 'Yh')}
    bad = sorted(n for n, a in F.items() if a.shape != (nx, ny))
    assert not bad, 'BENCH: %s holds %s of shape %s, not (%d, %d)' % (path, bad, F[bad[0]].shape, nx, ny)
    shp = ss.variables['rho'].data.shape
    i0, j0 = int(M.chunk_3d_lo[0]), int(M.chunk_3d_lo[1])
    blk = {n: a[i0:i0 + shp[0], j0:j0 + shp[1]].reshape(shp) for n, a in F.items()}
    rho, u, v, p, Yh = (blk[n] for n in ('rho', 'u', 'v', 'p', 'Yh'))
    Yl = 1.0 - Yh
    gam = (Yh * CPh + Yl * CPl) / (Yh * CVh + Yl * CVl)
    cons = dict(rhoYh=rho * Yh, rhoYl=rho * Yl, rhou=rho * u, rhov=rho * v, rhow=numpy.zeros(shp),
                Et=p / (gam - 1.0) + 0.5 * rho * (u * u + v * v))
    assert sorted(cons) == sorted(ss.conserved), 'BENCH: conserved variables are %s' % ss.conserved
    for U in ss.conserved:
        new = numpy.empty_like(ss.variables[U].data)  # keeps the memory order of pyranda
        new[...] = cons[U]
        ss.variables[U].data = new
    ss.updateVars()
    ss.updateVars()
    ss.cycle = cyc
    ss.time = tt
    return tt, cyc


def bench_probe(t_now):
    """Time record() at the current state, BENCH_PROBES times for each kind of output (collective).

    diag computes the diagnostics, video also writes a frame, and fields also fields_t*.npz and timeseries.npz."""
    kinds = []
    if VIDEO_EVERY != 1:
        kinds.append(('diag', 1))
    if VIDEO_EVERY and VIDEO_EVERY % FIELD_EVERY:
        kinds.append(('video', VIDEO_EVERY))
    kinds.append(('fields', FIELD_EVERY))
    out = []
    for kind, kk in kinds:
        for _ in range(BENCH_PROBES):
            M.comm.Barrier()
            t0 = wallclock.perf_counter()
            record(kk, t_now, 0.0)
            s = wallclock.perf_counter() - t0
            M.comm.Barrier()
            out.append(dict(kind=kind, k=kk, s=s))
    return out


def bench_stats(x):
    a = numpy.asarray(x, dtype=float)
    if a.size == 0:
        return None
    med = float(numpy.median(a))
    return dict(n=int(a.size), median=med, mean=float(a.mean()), std=float(a.std(ddof=1)) if a.size > 1 else 0.0,
                min=float(a.min()), max=float(a.max()), p10=float(numpy.percentile(a, 10)),
                p90=float(numpy.percentile(a, 90)), mad=float(numpy.median(numpy.abs(a - med))), sum=float(a.sum()))


def bench_finish(status, t_now):
    """Time the outputs (status bench only), gather the timings of all ranks, and write bench.json (collective)."""
    if status == 'bench':
        BENCH['probes'] = bench_probe(t_now)
    BENCH['subnormal']['end'] = bench_subnormals()
    ru = rusage_now()
    w_end = bench_where()
    mine = dict(rank=int(M.comm.Get_rank()), wall=BENCH['wall'], cpu=BENCH['cpu'], solver_s=PERF['solver'],
                record_s=PERF['record'], maxrss_mb=ru[2] if ru else None, cpu_user_s=ru[0] if ru else None,
                cpu_sys_s=ru[1] if ru else None, host=platform.node(), cpus_allowed=w_end['cpus_allowed'],
                cpu_last_start=(BENCH['where_start'] or {}).get('cpu_last'), cpu_last_end=w_end['cpu_last'])
    ranks = M.comm.gather(mine, root=0)
    if not M.master:
        return
    n = min(len(r['wall']) for r in ranks)
    W, npr, cells = (BENCH['W'] if BENCH['W'] is not None else min(BENCH_WARMUP, n)), len(ranks), nx * ny
    walls = numpy.array([r['wall'][:n] for r in ranks]).reshape(npr, n)
    cpus = numpy.array([r['cpu'][:n] for r in ranks]).reshape(npr, n)
    pace = walls.max(axis=0)  # the slowest rank sets the pace of each cycle
    st = bench_stats(pace[W:])
    med = st['median'] if st else None
    probe_s = {}
    for pr in BENCH['probes']:
        probe_s.setdefault(pr['kind'], []).append(pr['s'])
    try:
        load_end = list(os.getloadavg())
    except (OSError, AttributeError):
        load_end = None
    try:
        with open(PROD_DECK, 'rb') as f:
            prod_sha = hashlib.sha1(f.read()).hexdigest()
    except OSError:
        prod_sha = None
    rss = [r['maxrss_mb'] for r in ranks]
    bench = dict(
        schema='iles-bench-1', status=status, problem=problem, outdir=OUTDIR_ABS, npts=Npts, nx=nx, ny=ny,
        cells=cells, nprocs=npr, decomp=[int(M.px), int(M.py), int(M.pz)], cells_per_rank=cells / float(npr),
        case=IC_CASE, modes=MODES, ic_pressure=IC_PRESSURE, delta_n=DELTA_N, cfl=CFL, video_dt=VIDEO_DT,
        rk_stages=BENCH_RK_STAGES, start='from' if BENCH_FROM else 'fresh', from_path=BENCH_FROM or None,
        from_t=BENCH['from_t'], from_cycle=BENCH['from_cycle'], t_start=BENCH['t_start'],
        cycle_start=BENCH['cycle_start'], t_end=float(t_now), cycle_end=int(ss.cycle), warmup=W,
        warmup_min_cycles=BENCH_WARMUP, warmup_s_target=BENCH_WARMUP_S, warmup_wall_s=BENCH['warm_end_s'],
        cycles_requested=BENCH_CYCLES, cycles_run=int(n), cycles_timed=int(max(0, n - W)),
        solver_s_per_cycle=st, solver_s_per_cycle_rank0=bench_stats(walls[0, W:]),
        warmup_s_per_cycle=[float(x) for x in pace[:W]],
        grind_core_ns_per_cell_cycle=(med * npr / cells * 1e9) if med else None,
        grind_core_ns_per_cell_stage=(med * npr / cells / BENCH_RK_STAGES * 1e9) if med else None,
        cell_cycles_per_core_s=(cells / (med * npr)) if med else None,
        cpu_over_wall_timed=[float(c[W:].sum() / w[W:].sum()) if w[W:].sum() > 0 else None
                             for c, w in zip(cpus, walls)],
        setup_s=BENCH['setup_s'], from_load_s=BENCH['load_s'], wall_setup_s_perf=T_SETUP,
        probes=BENCH['probes'], probe_s_median={kk: float(numpy.median(v)) for kk, v in probe_s.items()},
        subnormal=BENCH['subnormal'],
        mem_peak_mb_per_rank=rss, mem_peak_total_mb=(sum(rss) if None not in rss else None),
        per_rank=[dict(rank=r['rank'], host=r['host'], solver_s=r['solver_s'], record_s=r['record_s'],
                       maxrss_mb=r['maxrss_mb'], cpu_user_s=r['cpu_user_s'], cpu_sys_s=r['cpu_sys_s'],
                       cpus_allowed=r['cpus_allowed'], cpu_last_start=r['cpu_last_start'],
                       cpu_last_end=r['cpu_last_end'], wall=r['wall'], cpu=r['cpu']) for r in ranks],
        dt_step=BENCH['dt'], loadavg_start=(ENV or {}).get('loadavg_start'), loadavg_end=load_end,
        started=T_START_ISO, ended=_iso(), wall_total_s=wallclock.perf_counter() - T_SCRIPT0,
        env=ENV, versions=VERSIONS, production_deck=dict(path=PROD_DECK, sha1=prod_sha),
        note=('solver_s_per_cycle: statistics over the timed cycles (after warmup) of the wall time of one ss.rk4 call '
              '(one cycle = 5 RK stages), the slowest rank of each cycle; setup = script start to the t = 0 state '
              '(imports, simulation build, IC); from_load_s = reading the production dump and two updateVars; probes '
              '= rank 0 wall time of record() for each kind of output dump; cpu_over_wall_timed below ~0.95 means the '
              'rank was not on a core all the time.'))
    with open(os.path.join(outdir, 'bench.json'), 'w') as f:
        json.dump(bench, f, indent=1, default=_jdef)
    say('BENCH: %s, %d + %d cycles on %d rank(s): median %.4f s/cycle (min %.4f, max %.4f), grind %.0f core-ns per '
        'cell and cycle; bench.json written' % (status, W, max(0, n - W), npr, med or float('nan'),
                                                st['min'] if st else float('nan'), st['max'] if st else float('nan'),
                                                (med * npr / cells * 1e9) if med else float('nan')))


# ---- changes of the deck ----
# as in a diff: lines with - go, lines with + are new, and the other lines show the place
CHANGES = r"""
-problem = 'RT_2D_%sN%d' % (_tag, Npts)
+problem = 'BENCH_RT_2D_%sN%d' % (_tag, Npts)  # never the folder of a simulation

-CKPT_DT = float(os.environ.get('RT_CKPT_DT', '5.0' if Npts <= 280 else '2.0' if Npts == 560 else '1.0'))
+CKPT_DT = float(os.environ.get('RT_CKPT_DT', '0'))  # no checkpoints

 CKPT_ON = CKPT_EVERY > 0
+assert not CKPT_ON, 'BENCH: checkpoints stay off in the benchmark deck (unset RT_CKPT_DT or set it to 0)'

 t = 0.0
+BENCH['setup_s'] = wallclock.perf_counter() - T_SCRIPT0  # up to the state at t = 0
+BENCH['subnormal']['ic'] = bench_subnormals()
+if BENCH_FROM:
+    _tb = wallclock.perf_counter()
+    t, BENCH['from_cycle'] = bench_load_fields(BENCH_FROM)
+    BENCH['load_s'] = wallclock.perf_counter() - _tb
+    BENCH['from_t'], BENCH['k0'] = t, int(round(t / DT_TS))
+    assert abs(BENCH['k0'] * DT_TS - t) < 1e-9, 'BENCH: the dump is not at an output time (t = %r)' % t
+    BENCH['subnormal']['from'] = bench_subnormals()
+BENCH['t_start'], BENCH['cycle_start'] = t, int(ss.cycle)

-    record(0, t, 0.0)
+    record(BENCH['k0'], t, 0.0)

-    k = 1
+    k = BENCH['k0'] + 1

 seg_loop_start(CKD['action'] == 'resume')
+BENCH['where_start'] = bench_where()

+        bench_finish('invalid_dt', t)
         perf_finish('invalid_dt', t)

+    _c0 = wallclock.process_time()
     t = ss.rk4(t, dt_step)
+    _t1, _c1 = wallclock.perf_counter(), wallclock.process_time()
     PERF['solver'] += wallclock.perf_counter() - _t0
+    BENCH['wall'].append(_t1 - _t0)
+    BENCH['cpu'].append(_c1 - _c0)
+    BENCH['dt'].append(dt_step)

+        bench_finish('nan', t)
         perf_finish('nan', t)

+    if BENCH['W'] is None and len(BENCH['wall']) >= BENCH_WARMUP:  # rank 0 ends the timed warm-up for all ranks
+        _wu = (wallclock.perf_counter() - T_SCRIPT0) if M.master else None
+        if M.comm.bcast(bool(_wu is not None and _wu >= BENCH_WARMUP_S), root=0):
+            BENCH['W'], BENCH['warm_end_s'] = len(BENCH['wall']), _wu
+    if BENCH['W'] is not None and len(BENCH['wall']) >= BENCH['W'] + BENCH_CYCLES:
+        break
 save_timeseries()
-perf_finish('done', t)
+bench_finish('bench', t)
+perf_finish('bench', t)  # with RT_BENCH_FROM, its cost per cycle is too low (ss.cycle counts from t = 0)
"""


def timed_deck():
    """Text of the deck with all CHANGES, each at the one place that holds its old lines."""
    with open(PROD_DECK) as f:
        text = f.read()
    for change in re.split('\n\n+', CHANGES.strip('\n')):
        lines = change.split('\n')
        old = '\n'.join(s[1:] for s in lines if s[0] != '+')
        new = '\n'.join(s[1:] for s in lines if s[0] != '-')
        parts = re.split('^%s$' % re.escape(old), text, flags=re.M)  # whole lines only
        if len(parts) != 2:
            sys.exit('BENCH: %s must hold these lines of CHANGES once, not %d times:\n%s'
                     % (PROD_DECK, len(parts) - 1, old))
        text = new.join(parts)
    return text


if __name__ == '__main__':
    exec(compile(timed_deck(), '<pyranda_rt_deck.py with timing>', 'exec'), globals())
