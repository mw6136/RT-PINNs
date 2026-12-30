"""2-D compressible Rayleigh-Taylor mixing with pyranda (implicit large eddy simulation), with checkpoint and restart.

    mpirun -np NPROC python pyranda_rt_deck.py NPTS [TSTOP]        (run_pyranda.sh picks a valid NPROC)

A heavy gas lies above a light one (gravity along -x), between no-slip walls in x and periodic in y, on 7 NPTS/5 x NPTS
nodes (NPTS = 140, 280, 560, or 1120). The simulation ends at TSTOP (default 100) or at an invalid time step (exit 1).

Environment variables (intervals are multiples of 0.5 time units):
  RT_CASE         interface, single (default, 0.5 sin(4y)) or mm (modes 2, 3, 5, and 7), from rtdiag.IC_CASES
  RT_MODES        interface as a JSON list [[m, a, phi], ...] of terms a cos(m y + phi), in place of RT_CASE
  RT_IC_PRESSURE  mean (default, hydrostatic for the y-averaged density) or column (hydrostatic in every column)
  RT_DELTA_N      interface thickness 2 Lx / RT_DELTA_N (default 256, unstable at NPTS = 140, where 212 works)
  RT_CFL          acoustic CFL number (default 1)
  RT_VIDEO_DT     interval of the video frames (default 0.5, and 1 at NPTS = 1120), 0 for none
  RT_CKPT_DT      interval of the checkpoints (default 5, 2 at NPTS = 560, and 1 at 1120), 0 for none and no resume
  RT_CKPT_KEEP    number of checkpoints kept (default 2)
  RT_CKPT_DIR     folder of the checkpoints, on a Linux file system (default ~/iles_ckpt/<output folder>)
  RT_CKPT_RESUME  auto (default), fresh (start over), or force (resume although earlier outputs are missing)
  RT_CKPT_VERIFY  1 (default, stop if the restored state differs from the saved one) or 0 (only warn)
  RT_CKPT_QUERY   1 prints what a start on RT_CKPT_NPROCS ranks would do, and exits

Output in RT_2D_[mm_ | custom_][column_][d<RT_DELTA_N>_][cfl<RT_CFL>_]N<NPTS>/: meta.json, timeseries.npz (diagnostics
every 0.5), fields_t*.npz (every 5), video/video_t*.npz, and perf.json (cost, written at the end).
The same command resumes an interrupted simulation from the newest checkpoint, with bitwise the same results, and skips
one that has ended. It refuses (exit 3) to resume with other settings or on another number of ranks.
"""
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time as wallclock
import zipfile

T_SCRIPT0 = wallclock.perf_counter()  # origin of the wall times in perf.json
T_START_ISO = wallclock.strftime('%Y-%m-%dT%H:%M:%S%z')
import numpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the folder that holds rtpinn/
from rtpinn import rtdiag


# ---- settings ----
Npts = int(sys.argv[1]) if len(sys.argv) > 1 else 140
TSTOP = float(sys.argv[2]) if len(sys.argv) > 2 else 100.0
assert Npts in (140, 280, 560, 1120), 'Npts must be one of 140, 280, 560, 1120'
IC_PRESSURE = os.environ.get('RT_IC_PRESSURE', 'mean')
IC_CASE = os.environ.get('RT_CASE', 'single')
MODES = json.loads(os.environ['RT_MODES']) if os.environ.get('RT_MODES') else rtdiag.IC_CASES[IC_CASE]
assert IC_PRESSURE in ('column', 'mean'), 'RT_IC_PRESSURE must be column or mean'
DT_TS = 0.5  # interval of the diagnostics
FIELD_EVERY = 10  # fields every FIELD_EVERY * DT_TS = 5
VIDEO_DT = float(os.environ.get('RT_VIDEO_DT', '0.5' if Npts <= 560 else '1.0'))  # video frames, 0 for none
VIDEO_EVERY = int(round(VIDEO_DT / DT_TS))
assert VIDEO_DT >= 0.0 and abs(VIDEO_EVERY * DT_TS - VIDEO_DT) < 1e-12, 'RT_VIDEO_DT must be 0 or a multiple of 0.5'
VIDEO_STRIDE = 16  # u and v in the video frames at every 16th node
CFL = float(os.environ.get('RT_CFL', '1.0'))  # acoustic CFL number

Lx, Ly = 2.8 * numpy.pi, 2.0 * numpy.pi
nx, ny = 7 * Npts // 5, Npts
DELTA_N = float(os.environ.get('RT_DELTA_N', '256'))  # interface thickness delta = 2 Lx / DELTA_N
delta = 2.0 * Lx / DELTA_N
_tag = ('custom_' if os.environ.get('RT_MODES') else ('' if IC_CASE == 'single' else IC_CASE + '_')) + \
    ('' if IC_PRESSURE == 'mean' else 'column_') + ('' if DELTA_N == 256.0 else 'd%g_' % DELTA_N) + \
    ('' if CFL == 1.0 else 'cfl%g_' % CFL)
problem = 'RT_2D_%sN%d' % (_tag, Npts)

# ---- checkpoint settings ----
DECK_VERSION = 'ckpt2'  # change it with the numerics or the checkpoint layout
CKPT_FORMAT = 'rt-iles-ckpt-2'
CKPT_DT = float(os.environ.get('RT_CKPT_DT', '5.0' if Npts <= 280 else '2.0' if Npts == 560 else '1.0'))
CKPT_EVERY = int(round(CKPT_DT / DT_TS))
assert CKPT_DT >= 0.0 and abs(CKPT_EVERY * DT_TS - CKPT_DT) < 1e-12, 'RT_CKPT_DT must be 0 or a multiple of 0.5'
CKPT_ON = CKPT_EVERY > 0
CKPT_KEEP = int(os.environ.get('RT_CKPT_KEEP', '2'))
assert CKPT_KEEP >= 1, 'RT_CKPT_KEEP must be at least 1'
CKPT_DIR = os.path.abspath(os.path.expanduser(os.environ.get('RT_CKPT_DIR') or os.path.join('~', 'iles_ckpt', problem)))
CKPT_RESUME = os.environ.get('RT_CKPT_RESUME', 'auto')
assert CKPT_RESUME in ('auto', 'fresh', 'force'), 'RT_CKPT_RESUME must be auto, fresh, or force'
CKPT_VERIFY = os.environ.get('RT_CKPT_VERIFY', '1') != '0'
HB_EVERY = 30.0  # heartbeat interval of segments_<runid>.json [s]
N_OUT = int(round(TSTOP / DT_TS))  # index of the last output, at t = T_LAST
T_LAST = N_OUT * DT_TS
ENDED = ('done', 'nan', 'invalid_dt')  # perf.json status of a simulation that has ended
OUTDIR_ABS = os.path.realpath(problem)  # output folder, created by pyranda
# the settings that fix the trajectory and the outputs, hashed to the run id (TSTOP and NPROC are checked separately)
SIG = json.loads(json.dumps(dict(deck_version=DECK_VERSION, problem=problem, outdir=OUTDIR_ABS, npts=Npts, nx=nx,
                                 ny=ny, case=IC_CASE, modes=MODES, ic_pressure=IC_PRESSURE, delta_n=DELTA_N, cfl=CFL,
                                 dt_ts=DT_TS, field_every=FIELD_EVERY, video_dt=VIDEO_DT)))
RUNID = hashlib.sha1(json.dumps(SIG, sort_keys=True).encode()).hexdigest()[:10]
LOCK_PATH = os.path.join(CKPT_DIR, 'lock_' + hashlib.sha1(OUTDIR_ABS.encode()).hexdigest()[:10])
_LOCK_FD = []
RANK0, NPROCS = True, 1  # set from MPI below
CKS = dict(count=0, bytes_last=0, write_s_last=0.0, write_s_max=0.0)  # rank 0: checkpoint statistics
SEG, SEGMENTS = None, []  # rank 0: this segment (one process of a simulation) and all segments
SEG_START_ISO = T_START_ISO  # start of this segment (after a resume, T_START_ISO is that of the first)
T_EQ0 = T_SCRIPT0  # origin of the wall time without interruptions, moved back on a resume
HB = [T_SCRIPT0]  # perf_counter at the last heartbeat
PENDING = set()  # rank 0: outputs to fsync before the next checkpoint
RUS_BASE = [0.0, 0.0, 0.0]  # CPU time (user, system) [s] and peak memory [MB] up to the resumed checkpoint
RUS_LOOP0 = [0.0, 0.0]  # CPU time of this process before the resumed time loop, 0 for a fresh start


def _iso():
    return wallclock.strftime('%Y-%m-%dT%H:%M:%S%z')


def _jdef(o):
    return o.item() if hasattr(o, 'item') else str(o)


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _write_json(path, obj):
    """Write obj to path atomically (temporary file, fsync, rename)."""
    tmp = '%s.tmp%d' % (path, os.getpid())
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, default=_jdef)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_path(path):
    """fsync a file written earlier, ignoring a missing file or a file system without fsync."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def say(msg):
    if RANK0:
        print(msg)
        sys.stdout.flush()


def seg_file():
    return os.path.join(CKPT_DIR, 'segments_%s.json' % RUNID)


def ckpt_lock(probe=False):
    """Lock the output folder (flock) until this process ends. False only if another process holds the lock.

    A file system without flock gives a warning, and probe=True tests the lock without creating it."""
    import errno
    import fcntl
    try:
        fd = os.open(LOCK_PATH, os.O_RDWR if probe else os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as e:
        if not probe:  # with probe, no lock file means that nobody holds it
            print('ckpt: WARNING: cannot open %s (%s): this simulation is not locked' % (LOCK_PATH, e))
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        os.close(fd)
        if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
            return False  # held by another process
        if not probe:
            print('ckpt: WARNING: no flock on %s (%s): this simulation is not locked' % (LOCK_PATH, e))
        return True
    if probe:
        os.close(fd)
        return True
    os.ftruncate(fd, 0)
    os.write(fd, ('%s pid %d since %s\n' % (platform.node(), os.getpid(), T_START_ISO)).encode())
    _LOCK_FD.append(fd)
    return True


def ckpt_list():
    """All complete checkpoints in CKPT_DIR as [(meta, path)], newest first."""
    try:
        names = os.listdir(CKPT_DIR)
    except OSError:
        return []
    out = []
    for nm in names:
        if not nm.startswith('ckpt_'):
            continue
        p = os.path.join(CKPT_DIR, nm)
        m = _read_json(os.path.join(p, 'meta.json'))
        if isinstance(m, dict) and m.get('complete') is True and isinstance(m.get('sig'), dict) and 'k_out' in m:
            out.append((m, p))
    out.sort(key=lambda mp: (mp[0]['k_out'], mp[1]), reverse=True)
    return out


def npz_problem(path, need=(), crc=False):
    """What is wrong with an npz file, '' if it is readable with the arrays `need` (crc=True checks CRC-32 too)."""
    try:
        with zipfile.ZipFile(path) as z:
            miss = [n for n in need if n + '.npy' not in z.namelist()]
            if miss:
                return 'arrays %s missing' % miss
            if crc:
                bad = z.testzip()
                if bad is not None:
                    return 'bad CRC in %s' % bad
    except FileNotFoundError:
        return 'missing'
    except Exception as e:  # BadZipFile, zlib.error, OSError
        return '%s: %s' % (type(e).__name__, e)
    return ''


def ckpt_damage(m, p):
    """What is wrong with the files of checkpoint p (size, CRC-32), '' if they are intact."""
    for fn, size in sorted(m.get('files', {}).items()):
        q = os.path.join(p, fn)
        try:
            have = os.path.getsize(q)
        except OSError:
            return '%s missing' % fn
        if have != size:
            return '%s has %d bytes, not %d' % (fn, have, size)
        pr = npz_problem(q, crc=True) if fn.endswith('.npz') else ''
        if pr:
            return '%s: %s' % (fn, pr)
    return ''


def output_problems(k_last):
    """{output index: [file (problem)]} for the missing or unreadable fields and video files up to index k_last."""
    bad = {}
    for kk in range(k_last + 1):
        names = []
        if kk % FIELD_EVERY == 0:
            names.append('fields_t%07.3f.npz' % (kk * DT_TS))
        if VIDEO_EVERY and kk % VIDEO_EVERY == 0:
            names.append('video/video_t%07.3f.npz' % (kk * DT_TS))
        for nm in names:
            pr = npz_problem(os.path.join(OUTDIR_ABS, nm), ('t', 'Yh'))
            if pr:
                bad.setdefault(kk, []).append('%s (%s)' % (nm, pr))
    return bad


def outputs_any():
    """True if the output folder holds any output of a simulation."""
    try:
        names = os.listdir(OUTDIR_ABS)
    except OSError:
        return False
    return any(nm in ('meta.json', 'timeseries.npz', 'perf.json', 'perf_prev.json', 'video') or
               nm.startswith('fields_t') for nm in names)


def perf_ours():
    """The perf.json of the output folder if this simulation wrote it and has ended, else None."""
    pj = _read_json(os.path.join(OUTDIR_ABS, 'perf.json'))
    if isinstance(pj, dict) and pj.get('status') in ENDED and isinstance(pj.get('ckpt'), dict) and \
            pj['ckpt'].get('runid') == RUNID:
        return pj
    return None


def run_done():
    """Message if this simulation has already ended at TSTOP with every output readable, else ''."""
    pj = perf_ours()
    if pj is None:
        return ''
    try:
        t_end, tstop = float(pj['t_end']), float(pj['tstop'])
    except (KeyError, TypeError, ValueError):
        return ''
    if int(round(tstop / DT_TS)) != N_OUT or (pj['status'] == 'done' and abs(t_end - T_LAST) > 1e-9):
        return ''
    if output_problems(min(N_OUT, int(math.floor(t_end / DT_TS + 1e-9)))) or \
            npz_problem(os.path.join(OUTDIR_ABS, 'timeseries.npz'), ('t',)) or \
            not os.path.isfile(os.path.join(OUTDIR_ABS, 'meta.json')):
        return ''
    return '%s has ended at t = %g (perf.json: status %s, %s)' % (OUTDIR_ABS, t_end, pj['status'], pj.get('ended'))


def ckpt_scan(nprocs):
    """Decide how to start (writes nothing): dict(action, reason, retire, and for a resume also path and meta).

    The action is done, resume, fresh, or refuse, and retire lists the checkpoints to move to retired/."""
    allc = ckpt_list()
    mine = [(m, p) for m, p in allc if m['sig'].get('outdir') == OUTDIR_ABS]
    note = '' if len(mine) == len(allc) else \
        '; %d checkpoint(s) of other output folders left alone' % (len(allc) - len(mine))
    fresh_fix = 'RT_CKPT_RESUME=fresh starts over (its checkpoints go to %s)' % os.path.join(CKPT_DIR, 'retired')
    if CKPT_RESUME == 'fresh':
        return dict(action='fresh', reason='RT_CKPT_RESUME=fresh' + note, retire=[p for m, p in mine])
    done = run_done()
    if done:
        return dict(action='done', reason=done + note, retire=[])
    if not mine:
        pj = perf_ours()
        if pj is not None and outputs_any():
            return dict(action='refuse', retire=[],
                        reason='%s holds this simulation, ended at t = %g (perf.json status %s, tstop %g), and %s has '
                               'no checkpoint to go on from: RT_CKPT_RESUME=fresh starts it again from t = 0'
                               % (OUTDIR_ABS, pj['t_end'], pj['status'], pj['tstop'], CKPT_DIR))
        return dict(action='fresh', reason='no checkpoint of %s in %s%s' % (OUTDIR_ABS, CKPT_DIR, note), retire=[])
    if not outputs_any():
        return dict(action='fresh', retire=[p for m, p in mine],
                    reason='%s holds no outputs (deleted or moved), so its %d checkpoint(s) cannot complete it%s'
                           % (OUTDIR_ABS, len(mine), note))
    m0, p0 = mine[0]
    diff = ['%s %s (now %s)' % (key, json.dumps(m0['sig'].get(key)), json.dumps(SIG[key]))
            for key in SIG if m0['sig'].get(key) != SIG[key]]
    if diff:
        return dict(action='refuse', retire=[],
                    reason='the newest checkpoint of %s, %s, was written with other settings: %s; %s'
                           % (OUTDIR_ABS, p0, ', '.join(diff), fresh_fix))
    if m0['nprocs'] != nprocs:
        return dict(action='refuse', retire=[],
                    reason='%s was written on %d MPI ranks (decomposition %s) and this start has %d: use %d ranks '
                           'again, or %s' % (p0, m0['nprocs'], m0['decomp'], nprocs, m0['nprocs'], fresh_fix))
    if m0['t'] > T_LAST + 1e-9:
        return dict(action='refuse', retire=[],
                    reason='the simulation is already at t = %g (%s), past this TSTOP (%g): TSTOP >= %g continues it, '
                           'TSTOP = %g ends it there, or %s' % (m0['t'], p0, TSTOP, m0['t'], m0['t'], fresh_fix))
    bad_out = output_problems(m0['k_out'])
    why, skipped = [], []
    for m, p in mine:  # newest first
        if m.get('runid') != RUNID:
            continue
        dmg = ckpt_damage(m, p)
        if dmg:
            why.append('%s damaged: %s' % (os.path.basename(p), dmg))
            skipped.append(p)
            continue
        miss = [x for kk in sorted(bad_out) if kk <= m['k_out'] for x in bad_out[kk]]
        if miss and CKPT_RESUME != 'force':
            why.append('%s comes after outputs that are missing or unreadable: %s'
                       % (os.path.basename(p), ', '.join(miss)))
            skipped.append(p)
            continue
        reason = '%s (t = %g, cycle %d)%s' % (p, m['t'], m['cycle'], note)
        if why:
            reason += '; newer ones moved to retired/: ' + '; '.join(why)
        if miss:
            reason += '; RT_CKPT_RESUME=force: these outputs stay missing: ' + ', '.join(miss)
        return dict(action='resume', path=p, meta=m, retire=skipped, reason=reason)
    return dict(action='refuse', retire=[],
                reason='no usable checkpoint of %s: %s; RT_CKPT_RESUME=force resumes the newest undamaged one anyway '
                       '(missing outputs stay missing), or %s' % (OUTDIR_ABS, '; '.join(why), fresh_fix))


def ckpt_decide(nprocs, probe=False):
    """Take the lock and return ckpt_scan, or the action off, nockpt, or busy (probe=True writes nothing)."""
    if not CKPT_ON:
        return dict(action='off', reason='RT_CKPT_DT = 0')
    if not probe:
        try:
            os.makedirs(CKPT_DIR, exist_ok=True)
        except OSError as e:
            return dict(action='nockpt', reason='cannot create %s (%s)' % (CKPT_DIR, e))
    if not ckpt_lock(probe=probe):
        try:
            with open(LOCK_PATH) as f:
                hold = f.read().strip()
        except OSError:
            hold = '?'
        return dict(action='busy',
                    reason='another simulation in %s is active (%s; lock %s)' % (OUTDIR_ABS, hold, LOCK_PATH))
    return ckpt_scan(nprocs)


def seg_save():
    if CKPT_ON and RANK0:
        try:
            _write_json(seg_file(), SEGMENTS)
        except OSError as e:
            say('ckpt: WARNING: cannot write %s (%s)' % (seg_file(), e))


def seg_alive(t, cycle=None):
    """Record the progress of this segment, in case the process is killed (rank 0)."""
    HB[0] = wallclock.perf_counter()
    if SEG is not None and CKPT_ON and RANK0:
        SEG.update(alive=_iso(), alive_wall_s=HB[0] - T_SCRIPT0, t=t)
        if cycle is not None:
            SEG['cycle'] = int(cycle)
        seg_save()


def seg_begin(d):
    """Add this segment to the history (rank 0). On a resume, first close the segments that were killed.

    A killed segment ends at the last heartbeat, so redone_s, the wall time after the checkpoint, is a lower bound."""
    global SEG, SEGMENTS
    if not RANK0:
        return
    res = d['action'] == 'resume'
    m = d['meta'] if res else {}
    t0, c0 = (float(m['t']), int(m['cycle'])) if res else (0.0, 0)
    SEG = dict(id=1, mode='resume' if res else 'fresh', start=SEG_START_ISO, host=platform.node(), pid=os.getpid(),
               nprocs=NPROCS, t_start=t0, cycle_start=c0, ckpts=[], alive=_iso(),
               alive_wall_s=wallclock.perf_counter() - T_SCRIPT0, t=t0, cycle=c0)
    hist = []
    if res:
        hist = _read_json(seg_file())
        if not (isinstance(hist, list) and any(s.get('id') == m['segment'] for s in hist)):
            hist = m['segments']  # the copy in the checkpoint
        lost = 0.0
        for s in hist:
            if 'end' in s:
                continue
            w, end = s.get('alive_wall_s') or 0.0, s.get('alive', s.get('start'))
            if s['id'] == m['segment']:
                if m['seg_wall_s'] > w:  # killed between the checkpoint and the heartbeat
                    w, end = m['seg_wall_s'], m['written']
                s['redone_s'] = max(0.0, w - m['seg_wall_s'])
            elif s['id'] > m['segment']:
                s['redone_s'] = w  # resumed from the same checkpoint and killed before the next one
            else:
                s['redone_s'] = None  # unknown
            s.update(status='killed', end=end, wall_s=w)
            lost += s['redone_s'] or 0.0
        SEG.update(id=max(s['id'] for s in hist) + 1,
                   resume=dict(at=SEG_START_ISO, from_ckpt=os.path.basename(d['path']), t=m['t'], k=m['k_out'],
                               cycle=m['cycle'], lost_s=lost, restore_s=None))
    SEGMENTS = hist + [SEG]
    seg_save()


def seg_end(status, t, cycle):
    """Close this segment (rank 0)."""
    if SEG is not None:
        SEG.update(end=_iso(), status=status, wall_s=wallclock.perf_counter() - T_SCRIPT0, t_end=float(t),
                   cycle_end=int(cycle), redone_s=0.0)
        seg_save()


def ckpt_retire(paths):
    """Move checkpoints or the segment history to CKPT_DIR/retired/ (rank 0)."""
    if not paths:
        return
    rdir = os.path.join(CKPT_DIR, 'retired')
    os.makedirs(rdir, exist_ok=True)
    stamp = wallclock.strftime('%Y%m%dT%H%M%S')
    for p in paths:
        try:
            os.rename(p, os.path.join(rdir, '%s.%s' % (os.path.basename(p), stamp)))
        except OSError as e:
            say('ckpt: cannot move %s to %s (%s)' % (p, rdir, e))
    say('ckpt: moved %d item(s) of this output folder to %s (not deleted)' % (len(paths), rdir))


def ckpt_tidy(d):
    """Remove interrupted writes, and move what d['retire'] lists to retired/ (rank 0)."""
    for nm in sorted(os.listdir(CKPT_DIR)):
        if nm.startswith(('.tmp_ckpt_%s_' % RUNID, '.old_ckpt_%s_' % RUNID)):
            shutil.rmtree(os.path.join(CKPT_DIR, nm), ignore_errors=True)
            say('ckpt: removed %s (interrupted write)' % nm)
    retire = list(d['retire'])
    if d['action'] == 'fresh' and os.path.exists(seg_file()):
        retire.append(seg_file())
    ckpt_retire(retire)


if os.environ.get('RT_CKPT_QUERY') == '1':
    # for run_pyranda.sh: print what a start on RT_CKPT_NPROCS ranks would do, without MPI and without writing
    _q = ckpt_decide(int(os.environ.get('RT_CKPT_NPROCS', '1')), probe=True)
    print('ckpt-query: %s %s' % (_q['action'], _q['reason']))
    sys.exit(0)

# rank 0 decides how to start, and a finished or refused simulation exits here, before the expensive setup
CKD = dict(action='off', reason='RT_CKPT_DT = 0')
if CKPT_ON:
    from mpi4py import MPI as _MPI  # pyranda uses the same COMM_WORLD
    _W = _MPI.COMM_WORLD
    RANK0, NPROCS = _W.Get_rank() == 0, _W.Get_size()
    CKD = _W.bcast(ckpt_decide(NPROCS) if RANK0 else None, root=0)
    if CKD['action'] in ('done', 'refuse', 'busy'):
        say('ckpt: %s: %s' % (CKD['action'], CKD['reason']))
        if CKD['action'] == 'done':
            say('ckpt: nothing to do (RT_CKPT_RESUME=fresh runs it again from t = 0)')
        _W.Barrier()
        sys.exit(0 if CKD['action'] == 'done' else 3)
    if CKD['action'] == 'nockpt':
        say('ckpt: WARNING: %s: this simulation writes no checkpoints' % CKD['reason'])
        CKPT_ON = False
    else:
        if RANK0:
            ckpt_tidy(CKD)
        say('ckpt: %s: %s' % ('resuming from' if CKD['action'] == 'resume' else 'fresh start', CKD['reason']))
        seg_begin(CKD)

from pyranda import pyrandaSim, pyrandaBC, pyrandaTimestep

imesh = """
xdom = (0.0, %r, %d, periodic=False)
ydom = (0.0, %r, %d, periodic=True)
zdom = (0.0, %r, 1, periodic=True)
""" % (Lx, nx, Ly * (ny - 1) / ny, ny, Ly * (ny - 1) / ny)

mwH, mwL, gx, Runiv = 3.0, 1.0, -0.01, 1.0
CPh, CVh, CPl, CVl = 1.4, 1.0, 1.4, 1.0
# pyranda replaces these keys as raw substrings in the EOM and IC strings: no other name there may contain one
parm_dict = {'gx': gx, 'CPh': CPh, 'CPl': CPl, 'CVh': CVh, 'CVl': CVl,
             'mwH': mwH, 'mwL': mwL, 'Runiv': Runiv, 'delta': delta}
C = rtdiag.consts(Lx=Lx, Ly=Ly, gx=gx, mw_h=mwH, mw_l=mwL, cp_h=CPh, cv_h=CVh, cp_l=CPl, cv_l=CVl)

ss = pyrandaSim(problem, imesh)
ss.addPackage(pyrandaTimestep(ss))
ss.addPackage(pyrandaBC(ss))

# Two-gas equations of motion with artificial viscosities, conductivity, and diffusivity (Cook 2007). updateVars
# evaluates the lines without ddt after every RK stage: filter (fbar), primitive variables, fluxes, :dt:, and walls.
eom = """
ddt(:rhoYh:)  =  -ddx(:rhoYh:*:u: - :Jx:)    - ddy(:rhoYh:*:v: - :Jy:)   - ddz(:rhoYh:*:w: - :Jz:)
ddt(:rhoYl:)  =  -ddx(:rhoYl:*:u: + :Jx:)    - ddy(:rhoYl:*:v: + :Jy:)   - ddz(:rhoYl:*:w: + :Jz:)
ddt(:rhou:)   =  -ddx(:rhou:*:u: - :tauxx:)  - ddy(:rhou:*:v: - :tauxy:) - ddz(:rhou:*:w: - :tauxz:) + :rho:*gx
ddt(:rhov:)   =  -ddx(:rhov:*:u: - :tauxy:)  - ddy(:rhov:*:v: - :tauyy:) - ddz(:rhov:*:w: - :tauyz:)
ddt(:rhow:)   =  -ddx(:rhow:*:u: - :tauxz:)  - ddy(:rhow:*:v: - :tauyz:) - ddz(:rhow:*:w: - :tauzz:)
ddt(:Et:)     =  -ddx( (:Et: - :tauxx:)*:u: - :tauxy:*:v: - :tauxz:*:w: - :tx:*:kappa:) - ddy( (:Et: - :tauyy:)*:v: -:tauxy:*:u: - :tauyz:*:w: - :ty:*:kappa:) - ddz( (:Et: - :tauzz:)*:w: - :tauxz:*:u: - :tauyz:*:v: - :tz:*:kappa:) + :rho:*gx*:u:
:rhoYh:     =  fbar( :rhoYh:  )
:rhoYl:     =  fbar( :rhoYl:  )
:rhou:      =  fbar( :rhou: )
:rhov:      =  fbar( :rhov: )
:rhow:      =  fbar( :rhow: )
:Et:        =  fbar( :Et:   )
:rho:       = :rhoYh: + :rhoYl:
:Yh:        =  :rhoYh: / :rho:
:Yl:        =  :rhoYl: / :rho:
:u:         =  :rhou: / :rho:
:v:         =  :rhov: / :rho:
:w:         =  :rhow: / :rho:
:cv:        = :Yh:*CVh + :Yl:*CVl
:cp:        = :Yh:*CPh + :Yl:*CPl
:gamma:     = :cp:/:cv:
:p:         =  ( :Et: - .5*:rho:*(:u:*:u: + :v:*:v:) ) * ( :gamma: - 1.0 )
:mw:        = 1.0 / ( :Yh: / mwH + :Yl: / mwL )
:R:         = Runiv / :mw:
:T:         = :p: / (:rho: * :R: )
:ux:        =  ddx(:u:)
:vy:        =  ddy(:v:)
:wz:        =  ddz(:w:)
:div:       =  :ux: + :vy: + :wz:
:uy:        =  ddy(:u:)
:uz:        =  ddz(:u:)
:vx:        =  ddx(:v:)
:vz:        =  ddz(:v:)
:wy:        =  ddy(:w:)
:wx:        =  ddx(:w:)
:Yx:        =  ddx(:Yh:)
:Yy:        =  ddy(:Yh:)
:Yz:        =  ddz(:Yh:)
:enst:      = sqrt( (:uy:-:vx:)**2 + (:uz: - :wx:)**2 + (:vz:-:wy:)**2 )
:S:         = sqrt( :ux:*:ux: + :vy:*:vy: + :wz:*:wz: + .5*((:uy:+:vx:)**2 + (:uz: + :wx:)**2 + (:vz:+:wy:)**2) )
:mu:        = 1.0e-4 * gbar( abs(ring(:S:  )) ) * :rho:
:beta:      = 7.0e-2 * gbar( abs(ring(:div:)) * :rho: )
:Dsgs:      =  1.0e-4 * ring(:Yh:)
:Ysgs:      =  1.0e2  * (abs(:Yh:) - 1.0 + abs(1.0-:Yh: ) )*gridLen**2
:adiff:     =  gbar( :rho:*numpy.maximum(:Dsgs:,:Ysgs:) / :dt: )
:Jx:        =  :adiff:*:Yx:
:Jy:        =  :adiff:*:Yy:
:Jz:        =  :adiff:*:Yz:
:taudia:    =  (:beta:-2./3.*:mu:) *:div: - :p:
:tauxx:     =  2.0*:mu:*:ux:   + :taudia:
:tauyy:     =  2.0*:mu:*:vy:   + :taudia:
:tauzz:     =  2.0*:mu:*:wz:   + :taudia:
:tauxy:     = :mu:*(:uy:+:vx:)
:tauxz:     = :mu:*(:uz:+:wx:)
:tauyz:     = :mu:*(:vz:+:wy:)
[:tx:,:ty:,:tz:] = grad(:T:)
:kappa:     = 1.0e-3 * gbar( ring(:T:)* :rho:*:cv:/(:T: * :dt: ) )
:cs:        = sqrt( :p: / :rho: * :gamma: )
:dt:        = dt.courant(:u:,:v:,:w:,:cs:)*1.0
:dt:        = numpy.minimum(:dt:,0.2 * dt.diff(:beta:,:rho:))
:dt:        = numpy.minimum(:dt:,0.2 * dt.diff(:mu:,:rho:))
:dt:        = numpy.minimum(:dt:,0.2 * dt.diff(:adiff:,:rho:))
bc.const(['Yh'],['xn'],1.0)
bc.const(['Yh'],['x1'],0.0)
bc.const(['Yl'],['x1'],1.0)
bc.const(['Yl'],['xn'],0.0)
bc.const(['u','v','w'],['x1','xn'],0.0)
:rhoYh: = :rho:*:Yh:
:rhoYl: = :rho:*:Yl:
:rhou: = :rho:*:u:
:rhov: = :rho:*:v:
:rhow: = :rho:*:w:
:mix:  = 4.0*:Yh:*:Yl:
"""
ss.EOM(eom, parm_dict)

# The whole state for a checkpoint: the conserved arrays that the last RK stage hands to updateVars, before the filter,
# and the previous :dt:, which :adiff: and :kappa: read. STASH keeps references to them, not copies.
STASH = {}
if CKPT_ON:
    _updateVars = ss.updateVars

    def _updateVars_stash(verbose=False):
        STASH['pre'] = {U: ss.variables[U].data for U in ss.conserved}
        STASH['dt'] = ss.variables['dt'].data if 'dt' in ss.variables else None
        _updateVars(verbose=verbose)

    ss.updateVars = _updateVars_stash

# initial state: at rest, T = T0, tanh profile of Y_h around the interface, pressure from RT_IC_PRESSURE
ic = """
p0     = 1.0
T0     = 1.0
@OFFSET@
:Yh: = 0.5 * (1.0 + tanh( (meshx-offset) / delta ))
:Yl: = 1.0 - :Yh:
:mw:        = 1.0 / ( :Yh: / mwH + :Yl: / mwL )
:R:         = Runiv / :mw:
R_l = Runiv / mwL
R_h = Runiv / mwH
A = gx * (R_h + R_l) / (2.0 * T0 * R_l * R_h)
B = gx * delta * (R_l - R_h) / (2.0 * T0 * R_l * R_h)
beta_R = (R_h - R_l) / (R_h + R_l)
xi_int = (meshx-offset) / delta
@P_LINE@
:v: = 3d(0.0)
:w: = 3d(0.0)
:u: = 3d(0.0)
:T:         = 3d(T0)
:rho:       = :p: / ( :R: * :T: )
:error:     = ddx(:p:) - :rho:*gx
:cv:        = :Yh:*CVh + :Yl:*CVl
:cp:        = :Yh:*CPh + :Yl:*CPl
:gamma:     = :cp:/:cv:
:cs:  = sqrt( :p: / :rho: * :gamma: )
:dt: = dt.courant(:u:,:v:,:w:,:cs:)
:rhoYh: = :rho:*:Yh:
:rhoYl: = :rho:*:Yl:
:rhou: = :rho:*:u:
:rhov: = :rho:*:v:
:rhow: = :rho:*:w:
:Et:  = :p: / (:gamma:-1.0) + 0.5*:rho:*(:u:*:u: + :v:*:v: + :w:*:w:)
"""
# interface at Lx/2 + sum a cos(m y + phi), with the values as numeric literals
ic = ic.replace('@OFFSET@', 'offset = 1.4*pi' + ''.join(' + (%r)*cos(%r*meshy + (%r))' % (float(a), float(m), float(ph))
                                                    for m, a, ph in MODES))
if IC_PRESSURE == 'mean':
    # p0(x) from the y-averaged density, with p0 = 1 at Lx/2. setIC executes the IC lines in a method of ss, so that
    # self.p0fun is found there.
    _xg, _lnp, _dlnp = rtdiag.mean_hydrostatic_log_pressure(Lx, Ly, rtdiag.eta_of(MODES, Lx), delta,
                                                            Runiv / mwH, Runiv / mwL, gx)
    ss.p0fun = lambda X: numpy.exp(rtdiag.hermite(X, _xg, _lnp, _dlnp))
    ic = ic.replace('@P_LINE@', ':p: = self.p0fun(meshx)')
else:
    ic = ic.replace('@P_LINE@', ':p: = p0 * exp(A * (meshx-offset)) * (numpy.cosh(xi_int) * (1.0 + beta_R * tanh(xi_int)))**(B)')
ss.setIC(ic, parm_dict)

# ---- helpers ----
M = ss.PyMPI
RANK0, NPROCS = bool(M.master), int(M.comm.Get_size())
x1d = numpy.linspace(0.0, Lx, nx)  # nodes on both walls
y1d = numpy.arange(ny) * (Ly / ny)  # periodic, without the node at Ly
outdir = problem  # created by pyranda


def gather2d(a):
    """Global (nx, ny) array on rank 0, None on the other ranks (collective)."""
    parts = M.comm.gather((int(M.chunk_3d_lo[0]), int(M.chunk_3d_lo[1]),
                           numpy.ascontiguousarray(a[:, :, 0])), root=0)
    if not M.master:
        return None
    G = numpy.empty((M.nx, M.ny))
    for i0, j0, b in parts:
        G[i0:i0 + b.shape[0], j0:j0 + b.shape[1]] = b
    return G


TIMES, CYCLES, DTS, WALL = [], [], [], []
PERF = dict(solver=0.0, record=0.0, video=0.0, fields=0.0, ckpt=0.0)  # cumulative seconds on this rank
PERF_KEYS = tuple(PERF)
WALL_SOLVER, WALL_RECORD = [], []  # rank 0: PERF at each output time
HYD = {}
SCAL = {k: [] for k in rtdiag.SCALAR_KEYS}
PROF = {k: [] for k in rtdiag.PROFILE_KEYS}
ETA = []
t_wall0 = wallclock.time()


def save_timeseries():
    if not M.master:
        return
    numpy.savez(os.path.join(outdir, 'timeseries.npz'), t=numpy.array(TIMES), cycle=numpy.array(CYCLES),
                dt=numpy.array(DTS), wall=numpy.array(WALL), x=x1d, y=y1d, eta_c=numpy.array(ETA),
                wall_solver=numpy.array(WALL_SOLVER), wall_record=numpy.array(WALL_RECORD),
                **{k: numpy.array(v) for k, v in SCAL.items()},
                **{'prof_' + k: numpy.array(v) for k, v in PROF.items()})


def video_frame(t, G):
    """Write a video frame (rank 0): Yh and, up to NPTS = 560, rho, vorticity, p - mean_y(p), and coarse u, v."""
    vdir = os.path.join(outdir, 'video')
    os.makedirs(vdir, exist_ok=True)
    out = dict(t=t, cycle=ss.cycle, x=x1d, y=y1d, Yh=G['Yh'].astype(numpy.float16))
    if Npts <= 560:
        dvdx = numpy.gradient(G['v'], x1d, axis=0, edge_order=2)
        dudy = (numpy.roll(G['u'], -1, axis=1) - numpy.roll(G['u'], 1, axis=1)) / (2.0 * (y1d[1] - y1d[0]))
        s = VIDEO_STRIDE
        out.update(rho=G['rho'].astype(numpy.float16), omega=(dvdx - dudy).astype(numpy.float16),
                   dp=(G['p'] - G['p'].mean(axis=1, keepdims=True)).astype(numpy.float16),
                   u_c=G['u'][::s, ::s].astype(numpy.float32), v_c=G['v'][::s, ::s].astype(numpy.float32),
                   x_c=x1d[::s], y_c=y1d[::s])
    numpy.savez_compressed(os.path.join(vdir, 'video_t%07.3f.npz' % t), **out)


def record(k, t, dt_last):
    names = ('rho', 'u', 'v', 'p', 'Yh') + (('T',) if k % FIELD_EVERY == 0 else ())
    G = {n: gather2d(ss.var(n).data) for n in names}  # collective
    if not M.master:
        return
    s, prof, eta = rtdiag.snapshot_record(x1d, y1d, G['rho'], G['u'], G['v'], G['p'], G['Yh'], C)
    if k == 0:  # hydrostatic error of the y-averaged initial state, interior nodes
        res = numpy.gradient(prof['p_bar'], x1d) - prof['rho_bar'] * gx
        HYD['ybar_hydrostatic_error_max_interior'] = float(numpy.max(numpy.abs(res[3:-3])))
    TIMES.append(t); CYCLES.append(ss.cycle); DTS.append(dt_last); WALL.append(wallclock.time() - t_wall0)
    for key in rtdiag.SCALAR_KEYS:
        SCAL[key].append(s[key])
    for key in rtdiag.PROFILE_KEYS:
        PROF[key].append(prof[key])
    ETA.append(eta)
    if VIDEO_EVERY and k % VIDEO_EVERY == 0:
        t0 = wallclock.perf_counter()
        video_frame(t, G)
        PERF['video'] += wallclock.perf_counter() - t0
    if k % FIELD_EVERY == 0:
        t0 = wallclock.perf_counter()
        numpy.savez(os.path.join(outdir, 'fields_t%07.3f.npz' % t), t=t, cycle=ss.cycle, x=x1d, y=y1d, **G)
        save_timeseries()
        PERF['fields'] += wallclock.perf_counter() - t0
    ss.iprint('t=%8.3f cycle=%7d h=%.4f h_C=%.4f a_b=%.4f a_s=%.4f Theta=%.3f Ma=%.4f wall=%.0fs' %
              (t, ss.cycle, s['h'], s['h_C'], s['a_b'], s['a_s'], s['Theta'], s['mach'], WALL[-1]))


def outputs_written(k):
    """Mark the files of output k for the fsync before the next checkpoint, and update the heartbeat (rank 0)."""
    if not (CKPT_ON and M.master):
        return
    if k % FIELD_EVERY == 0:
        PENDING.update((os.path.join(outdir, 'fields_t%07.3f.npz' % (k * DT_TS)),
                        os.path.join(outdir, 'timeseries.npz')))
    if VIDEO_EVERY and k % VIDEO_EVERY == 0:
        PENDING.add(os.path.join(outdir, 'video', 'video_t%07.3f.npz' % (k * DT_TS)))
    seg_alive(k * DT_TS, ss.cycle)


# ---- cost record ----
def env_info():
    """Machine and software, for meta.json and perf.json (rank 0)."""
    info = dict(host=platform.node(), platform=platform.platform(), machine=platform.machine(),
                python=sys.version.split()[0], numpy=numpy.__version__, logical_cpus=os.cpu_count(),
                omp_num_threads=os.environ.get('OMP_NUM_THREADS'), wsl='microsoft' in platform.release().lower())
    try:
        with open('/proc/cpuinfo') as f:
            info['cpu'] = next((ln.split(':', 1)[1].strip() for ln in f if ln.startswith('model name')), None)
    except OSError:
        info['cpu'] = platform.processor() or None
    try:
        with open('/proc/meminfo') as f:
            kb = next((int(ln.split()[1]) for ln in f if ln.startswith('MemTotal')), None)
        info['mem_total_gb'] = None if kb is None else round(kb / 1048576.0, 2)
    except OSError:
        info['mem_total_gb'] = None
    try:
        from mpi4py import MPI
        info['mpi'] = MPI.Get_library_version().splitlines()[0].strip()
    except Exception:
        info['mpi'] = None
    try:
        info['loadavg_start'] = list(os.getloadavg())
    except (OSError, AttributeError):
        info['loadavg_start'] = None
    import pyranda
    info['pyranda'] = os.path.dirname(os.path.abspath(pyranda.__file__))
    return info


def perf_mark():
    """Append the solver and output times so far to the time series (rank 0)."""
    if M.master:
        WALL_SOLVER.append(PERF['solver'])
        WALL_RECORD.append(PERF['record'])


def rusage_now():
    """[CPU time user [s], CPU time system [s], peak memory [MB]] of this process, or None."""
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return [ru.ru_utime, ru.ru_stime, ru.ru_maxrss / 1024.0]
    except Exception:
        return None


def rusage_eq(ru):
    """rusage_now values without the interruptions: CPU time up to the resumed checkpoint plus this time loop."""
    return [RUS_BASE[0] + ru[0] - RUS_LOOP0[0], RUS_BASE[1] + ru[1] - RUS_LOOP0[1], max(RUS_BASE[2], ru[2])]


def perf_finish(status, t_reached):
    """Write perf.json, the cost of the simulation and of the restarts (collective)."""
    ru = rusage_now()
    if ru is None:
        mine = dict(maxrss_mb=None, cpu_user_s=None, cpu_sys_s=None)
    else:
        e = rusage_eq(ru)
        mine = dict(maxrss_mb=e[2], cpu_user_s=e[0], cpu_sys_s=e[1])
    mine.update(rank=int(M.comm.Get_rank()), solver_s=PERF['solver'], record_s=PERF['record'], ckpt_s=PERF['ckpt'])
    both = M.comm.gather((mine, ru), root=0)
    if not M.master:
        return
    ranks = [a for a, _ in both]
    wall = wallclock.perf_counter() - T_EQ0  # without the time lost in interruptions
    npr = M.comm.Get_size()
    solver = max(r['solver_s'] for r in ranks)
    cells = nx * ny
    cyc = int(ss.cycle)
    disk = {}
    for name, pat in (('fields', 'fields_t'), ('timeseries', 'timeseries.npz')):
        disk[name] = sum(os.path.getsize(os.path.join(outdir, f)) for f in os.listdir(outdir) if f.startswith(pat))
    vdir = os.path.join(outdir, 'video')
    disk['video'] = sum(os.path.getsize(os.path.join(vdir, f)) for f in os.listdir(vdir)) if os.path.isdir(vdir) else 0
    try:
        load_end = list(os.getloadavg())
    except (OSError, AttributeError):
        load_end = None
    rss = [r['maxrss_mb'] for r in ranks]
    perf = dict(status=status, problem=problem, npts=Npts, nx=nx, ny=ny, cells=cells, nprocs=npr,
                decomp=[int(M.px), int(M.py), int(M.pz)], t_end=float(t_reached), tstop=TSTOP, cycles=cyc,
                rk_stages=5, started=T_START_ISO, ended=wallclock.strftime('%Y-%m-%dT%H:%M:%S%z'),
                wall_total_s=wall, wall_setup_s=T_SETUP, wall_loop_s=wall - T_SETUP,
                wall_solver_s=solver, wall_record_s=PERF['record'], wall_video_s=PERF['video'],
                wall_fields_s=PERF['fields'],
                core_hours_total=wall * npr / 3600.0, core_hours_solver=solver * npr / 3600.0,
                grind_core_ns_per_cell_cycle=(solver * npr / (cyc * cells) * 1e9) if cyc else None,
                cell_cycles_per_core_s=(cyc * cells / (solver * npr)) if solver > 0 else None,
                mem_peak_total_mb=(sum(rss) if None not in rss else None), disk_bytes=disk,
                loadavg_end=load_end, per_rank=ranks, env=ENV,
                note=('solver = ss.rk4 calls (max over ranks; halo exchanges included); record = gathers to rank 0, '
                      'in-situ rtdiag diagnostics, and dumps (rank 0); wall_total includes imports and setup'))
    if SEG is not None:
        SEG['per_rank'] = [dict(rank=a['rank'], cpu_user_s=x[0], cpu_sys_s=x[1], maxrss_mb=x[2], at='end')
                           for a, x in both if x is not None]
    seg_end(status, t_reached, cyc)
    spent = sum(s.get('wall_s') or 0.0 for s in SEGMENTS) if SEGMENTS else wall  # no segments with RT_CKPT_DT = 0
    perf.update(wall_ckpt_s=PERF['ckpt'],
                ckpt=dict(dt=CKPT_DT, keep=CKPT_KEEP, dir=CKPT_DIR if CKPT_ON else None, runid=RUNID,
                          deck_version=DECK_VERSION, count=CKS['count'], bytes_last=CKS['bytes_last'],
                          write_s_last=CKS['write_s_last'], write_s_max=CKS['write_s_max'], write_s_total=PERF['ckpt']),
                segments=SEGMENTS, restarts=[dict(segment=s['id'], **s['resume']) for s in SEGMENTS if s.get('resume')],
                wall_spent_s=spent, wall_lost_s=spent - wall,
                ckpt_note=('wall_total_s, the wall times in timeseries.npz, the solver, record, and ckpt times, and '
                           'cpu_user_s, cpu_sys_s, and maxrss_mb in per_rank are those without an interruption, as '
                           'they continue from the checkpoint after a resume. segments[i].per_rank is the getrusage '
                           'of that process at the end or, if it was killed, at the newest checkpoint. wall_spent_s '
                           'is the wall time summed over all segments, where a killed one ends at the last '
                           'heartbeat. A restart costs the repeated work (lost_s, a lower bound) and the setup and '
                           'restore (restore_s).'))
    with open(os.path.join(outdir, 'perf.json'), 'w') as f:
        json.dump(perf, f, indent=1, default=_jdef)


def perf_aside():
    """Rename an old perf.json to perf_prev.json (rank 0), because perf.json marks a simulation that has ended."""
    if not (CKPT_ON and M.master):
        return
    src = os.path.join(outdir, 'perf.json')
    if os.path.isfile(src):
        try:
            os.replace(src, os.path.join(outdir, 'perf_prev.json'))
            say('ckpt: the earlier perf.json of %s is now perf_prev.json (the simulation goes on)' % outdir)
        except OSError as e:
            say('ckpt: WARNING: cannot rename %s (%s)' % (src, e))


def meta_dict():
    """Contents of meta.json (rank 0)."""
    meta = dict(Npts=Npts, nx=nx, ny=ny, Lx=Lx, Ly=Ly, delta=delta, gx=gx, mwH=mwH, mwL=mwL,
                cp=CPh, cv=CVh, CFL=CFL, delta_n=DELTA_N, tstop=TSTOP, dt_ts=DT_TS, dt_fields=FIELD_EVERY * DT_TS,
                video_dt=VIDEO_DT, video_fields=(['Yh', 'rho', 'omega', 'dp', 'u_c', 'v_c'] if Npts <= 560 else ['Yh'])
                if VIDEO_EVERY else [], video_stride=VIDEO_STRIDE,
                nprocs=M.comm.Get_size(), decomp=[int(M.px), int(M.py), int(M.pz)],
                hydrostatic_error_max_interior=float(err_max),
                lad=dict(mu=1.0e-4, beta=7.0e-2, D=1.0e-4, Y=1.0e2, kappa=1.0e-3),
                walls='u=v=w=0 (no-slip), Yh=0 at x=0, Yh=1 at x=Lx', diagnostics='rtdiag ' + rtdiag.__file__,
                ic_pressure=IC_PRESSURE, ic_case=IC_CASE, modes=MODES,
                hydrostatic_note=('pointwise ddx(p) - rho gx. With ic_pressure=mean, it is (rho_bar - rho) gx in '
                                  'the layer by design, and only the y-average balances'),
                python=sys.version, numpy=numpy.__version__, env=ENV, started=T_START_ISO,
                perf_note='costs are in perf.json (at the end) and wall, wall_solver, wall_record of timeseries.npz')
    meta.update(HYD)
    return meta


def meta_fix():
    """On a resume, set tstop in meta.json, or write the file again if it is missing or unreadable (rank 0)."""
    path = os.path.join(outdir, 'meta.json')
    mj = _read_json(path)
    if not isinstance(mj, dict):
        mj, why = meta_dict(), 'written again (it was missing or unreadable)'
    elif mj.get('tstop') != TSTOP:
        why = 'tstop %s -> %r' % (mj.get('tstop'), TSTOP)
        mj['tstop'] = TSTOP
    else:
        return
    tmp = '%s.tmp%d' % (path, os.getpid())
    try:
        with open(tmp, 'w') as f:
            json.dump(mj, f, indent=1)
        os.replace(tmp, path)
    except OSError:
        with open(path, 'w') as f:
            json.dump(mj, f, indent=1)
    PENDING.add(path)
    say('ckpt: meta.json: %s' % why)


# ---- checkpoint and restart ----
def state_sha():
    """{variable: sha1} of every pyranda variable on this rank, with dtype, shape, and memory order."""
    out = {}
    for name in sorted(ss.variables):
        d = ss.variables[name].data
        a = None if d is None else numpy.asarray(d)
        if a is None or a.dtype == object:
            out[name] = repr(type(d))
            continue
        order = 'F' if a.flags.f_contiguous and not a.flags.c_contiguous else 'C'
        h = hashlib.sha1(('%s|%s|%s|' % (a.dtype.str, a.shape, order)).encode())
        h.update(numpy.ascontiguousarray(a.ravel(order='K')).view(numpy.uint8))
        out[name] = h.hexdigest()
    return out


def versions():
    import pyranda
    with open(os.path.abspath(__file__), 'rb') as f:
        deck_sha = hashlib.sha1(f.read()).hexdigest()
    return dict(python=sys.version.split()[0], numpy=numpy.__version__, deck_sha1=deck_sha,
                pyranda=os.path.dirname(os.path.abspath(pyranda.__file__)))


def seg_loop_start(resumed):
    """Record the end of the setup, or of the restore, just before the time loop."""
    global RUS_LOOP0
    if resumed:
        ru = rusage_now()
        RUS_LOOP0 = ru[:2] if ru else [0.0, 0.0]
    if CKPT_ON and M.master and SEG is not None:
        SEG['setup_s'] = wallclock.perf_counter() - T_SCRIPT0
        if SEG.get('resume'):
            SEG['resume']['restore_s'] = SEG['setup_s']
        seg_alive(SEG['t_start'], ss.cycle)


def ckpt_prune():
    """Keep only the newest CKPT_KEEP checkpoints of this simulation (rank 0)."""
    names = sorted(nm for nm in os.listdir(CKPT_DIR) if nm.startswith('ckpt_%s_k' % RUNID))
    for nm in names[:-CKPT_KEEP]:
        shutil.rmtree(os.path.join(CKPT_DIR, nm), ignore_errors=True)


def ckpt_write(k_out, t, dt_free):
    """Write the checkpoint of output k_out at time t (collective). A failure only gives a warning.

    Each rank writes a block into a temporary folder. Rank 0 adds state.npz and meta.json and renames the folder, so
    that an interrupted write leaves the previous checkpoint intact."""
    rank = int(M.comm.Get_rank())
    name = 'ckpt_%s_k%05d' % (RUNID, k_out)
    final, tmp = os.path.join(CKPT_DIR, name), os.path.join(CKPT_DIR, '.tmp_' + name)
    finite = all(numpy.isfinite(STASH['pre'][U]).all() for U in ss.conserved) and bool(numpy.isfinite(STASH['dt']))
    if M.comm.allreduce(0 if finite else 1):  # also waits for the outputs of rank 0, which t0 must not count
        say('ckpt: state not finite at t=%g: no checkpoint' % t)
        return
    t0 = wallclock.perf_counter()
    err, out_s = None, 0.0
    if M.master:
        if k_out % FIELD_EVERY:  # at the other outputs, record() has written it
            try:
                save_timeseries()
                PENDING.add(os.path.join(outdir, 'timeseries.npz'))
            except Exception as e:
                say('ckpt: WARNING: cannot write timeseries.npz (%s)' % e)
        for q in sorted(PENDING):  # outputs on disk before the checkpoint that follows them
            _fsync_path(q)
        out_s = wallclock.perf_counter() - t0
        try:
            if os.path.isdir(tmp):
                shutil.rmtree(tmp)
            os.makedirs(tmp)
        except OSError as e:
            err = 'rank 0: %s' % e
    err = M.comm.bcast(err, root=0)
    blk = dict(rank=rank, lo=[int(i) for i in M.chunk_3d_lo], hi=[int(i) for i in M.chunk_3d_hi],
               file='rank%05d.npz' % rank, size=None, sha=None, rusage=None, rusage_eq=None)
    if err is None:
        try:
            arrs = {'pre_' + U: STASH['pre'][U] for U in ss.conserved}
            arrs.update(dt_old=numpy.asarray(STASH['dt'], dtype=numpy.float64),
                        perf=numpy.array([PERF[key] for key in PERF_KEYS]))
            fn = os.path.join(tmp, blk['file'])
            t1 = wallclock.perf_counter()
            with open(fn, 'wb') as f:
                numpy.savez(f, **arrs)
                f.flush()
                os.fsync(f.fileno())
            t2 = wallclock.perf_counter()
            blk.update(size=os.path.getsize(fn), sha=state_sha(), t_block=t2 - t1)
            blk['t_sha'] = wallclock.perf_counter() - t2
            ru = rusage_now()
            if ru:
                blk.update(rusage=ru, rusage_eq=rusage_eq(ru))
        except Exception as e:
            err = 'rank %d: %s' % (rank, e)
    blk['err'] = err
    blks = M.comm.gather(blk, root=0)
    done = False
    if M.master:
        errs = [b['err'] for b in blks if b['err']]
        if not errs:
            try:
                st = dict(TIMES=numpy.array(TIMES), CYCLES=numpy.array(CYCLES), DTS=numpy.array(DTS),
                          WALL=numpy.array(WALL), WALL_SOLVER=numpy.array(WALL_SOLVER),
                          WALL_RECORD=numpy.array(WALL_RECORD), ETA=numpy.array(ETA),
                          loop=numpy.array([t, ss.time, ss.deltat, dt_free], dtype=numpy.float64))
                st.update({'SCAL__' + key: numpy.array(v) for key, v in SCAL.items()})
                st.update({'PROF__' + key: numpy.array(v) for key, v in PROF.items()})
                fst = os.path.join(tmp, 'state.npz')
                with open(fst, 'wb') as f:
                    numpy.savez(f, **st)
                    f.flush()
                    os.fsync(f.fileno())
                files = {b['file']: b['size'] for b in blks}
                files['state.npz'] = os.path.getsize(fst)
                write_s = wallclock.perf_counter() - t0
                cks = dict(count=CKS['count'] + 1, bytes_last=sum(files.values()), write_s_last=write_s,
                           write_s_max=max(CKS['write_s_max'], write_s))
                parts = dict(outputs_s=out_s, blocks_s=max(b['t_block'] for b in blks),
                             sha_s=max(b['t_sha'] for b in blks))
                meta = dict(format=CKPT_FORMAT, complete=True, runid=RUNID, sig=SIG, tstop=TSTOP,
                            nprocs=int(M.comm.Get_size()), decomp=[int(M.px), int(M.py), int(M.pz)],
                            conserved=list(ss.conserved), k_out=k_out, k_next=k_out + 1, t=t, cycle=int(ss.cycle),
                            written=_iso(), write_s=write_s, write_parts=parts, bytes=sum(files.values()), files=files,
                            blocks=[dict(rank=b['rank'], lo=b['lo'], hi=b['hi'], file=b['file']) for b in blks],
                            sha={str(b['rank']): b['sha'] for b in blks},
                            rusage_eq={str(b['rank']): b['rusage_eq'] for b in blks},
                            wall_end=wallclock.time() - t_wall0, wall_eq_end=wallclock.perf_counter() - T_EQ0,
                            segment=SEG['id'], seg_wall_s=wallclock.perf_counter() - T_SCRIPT0,
                            T_SETUP=T_SETUP, started=T_START_ISO, ENV=ENV, HYD=HYD, cks=cks,
                            segments=SEGMENTS, perf_keys=list(PERF_KEYS), versions=VERSIONS)
                _write_json(os.path.join(tmp, 'meta.json'), meta)  # last, marks the folder as complete
                _fsync_dir(tmp)
                if os.path.exists(final):  # a leftover of the same name
                    old = os.path.join(CKPT_DIR, '.old_%s_%d' % (name, os.getpid()))
                    os.rename(final, old)
                    os.rename(tmp, final)
                    shutil.rmtree(old, ignore_errors=True)
                else:
                    os.rename(tmp, final)
                _fsync_dir(CKPT_DIR)
                done = True
                CKS.update(cks)
                PENDING.clear()
                SEG['ckpts'].append([name, t, meta['seg_wall_s']])
                SEG['per_rank'] = [dict(rank=b['rank'], cpu_user_s=b['rusage'][0], cpu_sys_s=b['rusage'][1],
                                        maxrss_mb=b['rusage'][2], at=name) for b in blks if b['rusage']]
                seg_alive(t, ss.cycle)  # before the prune, so that a kill there still counts this checkpoint
                ckpt_prune()
            except Exception as e:
                errs.append('rank 0: %s' % e)
        if not done:
            shutil.rmtree(tmp, ignore_errors=True)
            say('ckpt: WARNING: no checkpoint at t=%g (%s); the simulation goes on' % (t, '; '.join(errs)))
    done = M.comm.bcast(done, root=0)
    PERF['ckpt'] += wallclock.perf_counter() - t0
    if done and M.master:
        say('ckpt: wrote %s (t=%g, cycle %d): %.1f MB in %.2f s (outputs %.2f s, blocks + fsync %.2f s, sha1 %.2f s)'
            % (final, t, ss.cycle, CKS['bytes_last'] / 1e6, wallclock.perf_counter() - t0, parts['outputs_s'],
               parts['blocks_s'], parts['sha_s']))


def ckpt_abort(code, status):
    """Close this segment with status and exit with code (collective)."""
    if M.master and SEG is not None:
        seg_end(status, SEG['t_start'], SEG['cycle_start'])
    sys.stdout.flush()
    M.comm.Barrier()
    sys.exit(code)


def ckpt_restore(d):
    """Load the checkpoint of d, recompute the derived variables, and compare all with the saved sha1 (collective).

    A checkpoint that cannot be read is moved to retired/ (exit 5), and the next start uses the older one."""
    global RUS_BASE
    m, p = d['meta'], d['path']
    rank = int(M.comm.Get_rank())
    lo, hi = [int(i) for i in M.chunk_3d_lo], [int(i) for i in M.chunk_3d_hi]
    mine = [b for b in m['blocks'] if b['lo'] == lo and b['hi'] == hi]
    ok = len(mine) == 1 and [int(M.px), int(M.py), int(M.pz)] == m['decomp'] and list(ss.conserved) == m['conserved']
    if M.comm.allreduce(0 if ok else 1):
        say('ckpt: refuse: %s has decomposition %s and variables %s; this start has %s and %s' %
            (p, m['decomp'], m['conserved'], [int(M.px), int(M.py), int(M.pz)], list(ss.conserved)))
        ckpt_abort(3, 'refused')
    b = mine[0]
    t1 = wallclock.perf_counter()
    ld, err = {}, None
    try:
        with numpy.load(os.path.join(p, b['file'])) as z:
            ld['pre'] = {U: z['pre_' + U] for U in ss.conserved}
            ld['dt_old'] = z['dt_old'][()]
            ld['perf'] = z['perf']
        with numpy.load(os.path.join(p, 'state.npz')) as z:
            ld['loop'] = z['loop']
            if M.master:
                ld['state'] = {key: z[key] for key in z.files}
    except Exception as e:
        err = 'rank %d: %s: %s' % (rank, type(e).__name__, e)
    errs = [e for e in M.comm.allgather(err) if e]
    if errs:
        if M.master:
            ckpt_retire([p])
            nxt = ckpt_scan(NPROCS)
            say('ckpt: ERROR: cannot read %s (%s): it was moved to retired/; the same command will now %s: %s' %
                (p, '; '.join(errs), nxt['action'], nxt['reason']))
        ckpt_abort(5, 'unreadable_ckpt')
    for U in ss.conserved:
        ss.variables[U].data = ld['pre'][U]
    ss.variables['dt'].data = ld['dt_old']
    PERF.update({key: float(v) for key, v in zip(m['perf_keys'], ld['perf'])})
    PERF['ckpt'] += m['write_s']  # the write of this checkpoint, not yet in the saved PERF
    ru = m.get('rusage_eq', {}).get(str(b['rank']))  # CPU time and peak memory of this rank at the checkpoint
    RUS_BASE = [float(x) for x in ru] if ru else [0.0, 0.0, 0.0]
    t2 = wallclock.perf_counter()
    ss.updateVars()  # repeats the last update before the checkpoint
    t3 = wallclock.perf_counter()
    ss.cycle = int(m['cycle'])
    t, ss.time, ss.deltat, dt_free = (float(x) for x in ld['loop'])
    if M.master:
        z = ld['state']
        TIMES[:] = z['TIMES'].tolist()
        CYCLES[:] = z['CYCLES'].tolist()
        DTS[:] = z['DTS'].tolist()
        WALL[:] = z['WALL'].tolist()
        WALL_SOLVER[:] = z['WALL_SOLVER'].tolist()
        WALL_RECORD[:] = z['WALL_RECORD'].tolist()
        ETA[:] = list(z['ETA'])
        for key in SCAL:
            SCAL[key][:] = z['SCAL__' + key].tolist()
        for key in PROF:
            PROF[key][:] = list(z['PROF__' + key])
    want = m['sha'][str(b['rank'])]
    have = state_sha()
    bad = sorted(n for n in set(want) | set(have) if want.get(n) != have.get(n))
    allbad = M.comm.gather(bad, root=0)
    nbad = M.comm.allreduce(len(bad))
    if M.master:
        HYD.update(m['HYD'])
        CKS.update(m['cks'])
        if nbad:
            say('ckpt: %s: the state restored from %s differs from the checkpoint in %s' %
                ('ERROR' if CKPT_VERIFY else 'WARNING', p, '; '.join('rank %d: %s' % (r, ', '.join(v))
                                                                    for r, v in enumerate(allbad) if v)))
        else:
            say('ckpt: restored t=%g cycle %d: all %d pyranda variables bitwise identical to the checkpoint on '
                '%d rank(s) (load %.2f s, updateVars %.2f s, lists + sha1 %.2f s)' %
                (t, ss.cycle, len(want), M.comm.Get_size(), t2 - t1, t3 - t2, wallclock.perf_counter() - t3))
        vd = {key: (m['versions'].get(key), val) for key, val in VERSIONS.items() if m['versions'].get(key) != val}
        if vd:
            say('ckpt: note: software differs from the checkpoint: %s' % vd)
    if nbad and CKPT_VERIFY:
        say('ckpt: stopping (exit 4): the software differs from the one that wrote %s (a pyranda or numpy change); '
            'set RT_CKPT_VERIFY=0 to go on anyway, or RT_CKPT_RESUME=fresh to start over' % p)
        ckpt_abort(4, 'verify_failed')
    return dict(t=t, k=int(m['k_next']), dt_free=dt_free, T_SETUP=m['T_SETUP'], started=m['started'], ENV=m['ENV'])


ENV = env_info() if M.master else None
VERSIONS = versions() if M.master else None
# pointwise hydrostatic error of the initial state, interior nodes
ii = ss.mesh.indices[0].data
interior = (ii >= 3) & (ii <= nx - 4)
err_max = M.max3D(numpy.where(interior, numpy.abs(ss.var('error').data), 0.0))
if SEG is not None:
    seg_alive(SEG['t_start'])
# ---- time loop ----
t = 0.0
if CKD['action'] == 'resume':
    _r = ckpt_restore(CKD)
    t, k, dt_free = _r['t'], _r['k'], _r['dt_free']
    T_SETUP, T_START_ISO = _r['T_SETUP'], _r['started']  # of the first segment
    if M.master:
        ENV = _r['ENV']
        if k <= N_OUT:
            perf_aside()
        meta_fix()
        PENDING.add(os.path.join(outdir, 'timeseries.npz'))
    save_timeseries()  # the interruption may have cut the file
else:
    T_SETUP = wallclock.perf_counter() - T_SCRIPT0
    perf_aside()
    _t0 = wallclock.perf_counter()
    record(0, t, 0.0)
    PERF['record'] += wallclock.perf_counter() - _t0
    perf_mark()
    if M.master:
        meta = meta_dict()
        with open(os.path.join(outdir, 'meta.json'), 'w') as f:
            json.dump(meta, f, indent=1)
        if CKPT_ON:
            PENDING.add(os.path.join(outdir, 'meta.json'))
    outputs_written(0)

    dt_free = 0.1 * float(ss.var('dt').data) * CFL  # start-up ramp
    k = 1
n_out = N_OUT
if CKD['action'] == 'resume':  # the wall clocks continue from the checkpoint
    t_wall0 = wallclock.time() - CKD['meta']['wall_end']
    T_EQ0 = wallclock.perf_counter() - CKD['meta']['wall_eq_end']
seg_loop_start(CKD['action'] == 'resume')
while k <= n_out:
    t_next = k * DT_TS
    dt_cfl = float(ss.var('dt').data)  # identical on all ranks
    if not (math.isfinite(dt_cfl) and dt_cfl > 0.0):
        ss.iprint('invalid dt (%r) at cycle %d, t=%g: stopping' % (dt_cfl, ss.cycle, t))
        save_timeseries()
        perf_finish('invalid_dt', t)
        sys.exit(1)
    dt_free = min(dt_cfl * CFL, 1.1 * dt_free)  # at most 10 % growth per step
    rem = t_next - t
    dt_step = rem / max(1, math.ceil(rem / dt_free - 1e-9))  # equal steps up to the output time
    _t0 = wallclock.perf_counter()
    t = ss.rk4(t, dt_step)
    PERF['solver'] += wallclock.perf_counter() - _t0
    if ss.cycle % 200 == 0 and not numpy.isfinite(M.sum3D(ss.var('rho').data)):  # collective
        ss.iprint('NaN detected at cycle %d, t=%g' % (ss.cycle, t))
        save_timeseries()
        perf_finish('nan', t)
        sys.exit(1)
    if abs(t - t_next) <= 1e-9 * max(1.0, t_next):
        t = t_next
        ss.time = t_next
        _t0 = wallclock.perf_counter()
        record(k, t, dt_step)
        PERF['record'] += wallclock.perf_counter() - _t0
        perf_mark()
        outputs_written(k)
        k += 1
        if CKPT_ON and ((k - 1) % CKPT_EVERY == 0 or k - 1 == n_out):  # k - 1 is the output just written
            ckpt_write(k - 1, t, dt_free)
    if CKPT_ON and M.master and wallclock.perf_counter() - HB[0] > HB_EVERY:
        seg_alive(t, ss.cycle)
save_timeseries()
perf_finish('done', t)
ss.iprint('done: %d cycles, wall %.1f s' % (ss.cycle, wallclock.time() - t_wall0))
