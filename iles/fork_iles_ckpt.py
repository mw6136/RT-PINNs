"""Continue an iLES at another acoustic CFL number from one of its checkpoints, in a new output folder.

    python3 iles/fork_iles_ckpt.py --parent RT_2D_N1120 --k 72 --cfl 0.5 [--dry-run]        (checkpoint at t = k / 2)

Run it where the simulation ran (on Windows, in WSL), since the checkpoints are in ~/iles_ckpt. It copies the outputs of
the parent up to the checkpoint, and the checkpoint itself, to the folders of the child (such as RT_2D_cfl0.5_N1120),
which run_pyranda.sh then resumes with the new RT_CFL. The parent stays as it is, and child folders that hold files are
refused (exit 2).
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get('RTPINN_DATA') or CODE  # the folder that holds results/
OUT = os.environ.get('RT_OUT') or os.path.join(ROOT, 'results', 'pyranda')  # as in run_pyranda.sh
CKROOT = os.path.expanduser('~/iles_ckpt')
DT_TS = 0.5  # output interval of the deck


def runid(sig):
    """The deck's RUNID for a settings signature."""
    return hashlib.sha1(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:10]


def problem_name(sig):
    """The deck's output folder name for a settings signature (not for simulations with RT_MODES)."""
    tag = ('' if sig['case'] == 'single' else sig['case'] + '_') + \
        ('' if sig['ic_pressure'] == 'mean' else 'column_') + \
        ('' if sig['delta_n'] == 256.0 else 'd%g_' % sig['delta_n']) + \
        ('' if sig['cfl'] == 1.0 else 'cfl%g_' % sig['cfl'])
    return 'RT_2D_%sN%d' % (tag, sig['npts'])


def npz_check(path, need=()):
    """Stop unless path is a readable npz with the arrays `need` and correct CRC-32 values."""
    with zipfile.ZipFile(path) as z:
        miss = [n for n in need if n + '.npy' not in z.namelist()]
        if miss:
            raise SystemExit('%s: arrays %s missing' % (path, miss))
        bad = z.testzip()
        if bad is not None:
            raise SystemExit('%s: bad CRC in %s' % (path, bad))


def fsync_file(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def copy_checked(src, dst, need=None):
    shutil.copyfile(src, dst)
    fsync_file(dst)
    if os.path.getsize(src) != os.path.getsize(dst):
        raise SystemExit('copy of %s has %d bytes, not %d' % (src, os.path.getsize(dst), os.path.getsize(src)))
    if need is not None:
        npz_check(dst, need)


def write_json(path, obj):
    tmp = path + '.tmp%d' % os.getpid()
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--parent', required=True, help='output folder name of the parent, e.g. RT_2D_N1120')
    ap.add_argument('--k', type=int, required=True, help='output index of the parent checkpoint (t = k * 0.5)')
    ap.add_argument('--cfl', type=float, required=True, help='acoustic CFL of the child (RT_CFL)')
    ap.add_argument('--reason', default='', help='reason for the fork (recorded in fork.json)')
    ap.add_argument('--dry-run', action='store_true', help='check and print the plan; write nothing')
    a = ap.parse_args()

    pdir_ck = os.path.join(CKROOT, a.parent)
    pdir_out = os.path.join(OUT, a.parent)
    if not os.path.isdir(pdir_ck):
        raise SystemExit("no checkpoints of %s in %s: the fork needs the parent's checkpoint at output index %d "
                         "(t = %g), and the stored simulations keep none" % (a.parent, pdir_ck, a.k, a.k * DT_TS))
    cands = [nm for nm in os.listdir(pdir_ck) if nm.startswith('ckpt_') and nm.endswith('_k%05d' % a.k)]
    if len(cands) != 1:
        raise SystemExit('expected one checkpoint *_k%05d in %s, found %s' % (a.k, pdir_ck, cands))
    pck = os.path.join(pdir_ck, cands[0])
    with open(os.path.join(pck, 'meta.json')) as f:
        m = json.load(f)
    sig = m['sig']
    assert m.get('complete') is True and m['k_out'] == a.k, 'incomplete checkpoint or wrong index'
    assert runid(sig) == m['runid'], 'run id of the parent does not reproduce: %s vs %s' % (runid(sig), m['runid'])
    assert problem_name(sig) == sig['problem'] == a.parent, 'parent folder name does not reproduce'
    assert os.path.realpath(pdir_out) == sig['outdir'], 'parent outdir %s vs %s' % (pdir_out, sig['outdir'])
    assert a.cfl != sig['cfl'], 'the child must change the CFL'
    for fn, size in sorted(m['files'].items()):  # every file complete and readable
        q = os.path.join(pck, fn)
        assert os.path.getsize(q) == size, '%s: %d bytes, not %d' % (q, os.path.getsize(q), size)
        npz_check(q)

    csig = dict(sig)
    csig['cfl'] = float(a.cfl)
    csig['problem'] = problem_name(csig)
    csig['outdir'] = os.path.join(os.path.dirname(sig['outdir']), csig['problem'])
    crun = runid(csig)
    cdir_out = os.path.join(OUT, csig['problem'])
    cdir_ck = os.path.join(CKROOT, csig['problem'])
    name = 'ckpt_%s_k%05d' % (crun, a.k)

    # outputs of the parent up to output index k
    vid_every = int(round(sig['video_dt'] / DT_TS)) if sig['video_dt'] else 0
    outs = []
    for kk in range(a.k + 1):
        if kk % sig['field_every'] == 0:
            outs.append('fields_t%07.3f.npz' % (kk * DT_TS))
        if vid_every and kk % vid_every == 0:
            outs.append('video/video_t%07.3f.npz' % (kk * DT_TS))
    for nm in outs:
        if not os.path.isfile(os.path.join(pdir_out, nm)):
            raise SystemExit('parent output %s missing' % nm)
    pperf = json.load(open(os.path.join(pdir_out, 'perf.json'))) if os.path.isfile(os.path.join(pdir_out, 'perf.json')) else {}
    lost = (pperf.get('wall_total_s') - m['wall_end']) if pperf.get('wall_total_s') else None

    for d in (cdir_out, cdir_ck):
        if os.path.exists(d) and os.listdir(d):
            print('refuse: %s exists and is not empty' % d)
            sys.exit(2)
    print('parent  %s  run %s  checkpoint %s  t = %g  cycle %d  CFL %g  %d ranks %s'
          % (a.parent, m['runid'], cands[0], m['t'], m['cycle'], sig['cfl'], m['nprocs'], m['decomp']))
    print('child   %s  run %s  checkpoint %s  CFL %g' % (csig['problem'], crun, name, csig['cfl']))
    print('copies  %d outputs (%d fields, %d video frames), %.0f MB' % (
        len(outs), sum(o.startswith('fields') for o in outs), sum(o.startswith('video') for o in outs),
        sum(os.path.getsize(os.path.join(pdir_out, o)) for o in outs) / 1e6))
    if a.dry_run:
        print('dry run: nothing written')
        return

    now = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    fork = dict(parent=a.parent, parent_runid=m['runid'], parent_ckpt=cands[0], k=a.k, t=m['t'], cycle=m['cycle'],
                cfl_parent=sig['cfl'], cfl_child=csig['cfl'], child=csig['problem'], child_runid=crun,
                nprocs=m['nprocs'], decomp=m['decomp'], created=now,
                parent_status=pperf.get('status'), parent_t_end=pperf.get('t_end'),
                parent_wall_after_ckpt_s=lost, reason=a.reason,
                note='outputs with t <= %g are copies of the parent (CFL %g); later ones are the child (CFL %g). '
                     'The child resumes from the parent checkpoint bitwise (the deck checks every variable).'
                     % (m['t'], sig['cfl'], csig['cfl']),
                script='iles/fork_iles_ckpt.py')

    # output folder: outputs, meta.json, and fork.json
    os.makedirs(os.path.join(cdir_out, 'video'), exist_ok=True)
    for nm in outs:
        copy_checked(os.path.join(pdir_out, nm), os.path.join(cdir_out, nm), ('t', 'Yh'))
    mj = json.load(open(os.path.join(pdir_out, 'meta.json')))
    mj['CFL'] = csig['cfl']
    mj['cfl_history'] = [[0.0, sig['cfl']], [m['t'], csig['cfl']]]
    mj['fork'] = fork
    write_json(os.path.join(cdir_out, 'meta.json'), mj)
    write_json(os.path.join(cdir_out, 'fork.json'), fork)

    # checkpoint folder: meta.json last, then renamed into place, as in the deck
    os.makedirs(cdir_ck, exist_ok=True)
    tmp = os.path.join(cdir_ck, '.tmp_' + name)
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    for fn in sorted(m['files']):
        copy_checked(os.path.join(pck, fn), os.path.join(tmp, fn), ())
    cm = dict(m)
    cm['runid'] = crun
    cm['sig'] = csig
    cm['fork'] = fork
    write_json(os.path.join(tmp, 'meta.json'), cm)
    os.rename(tmp, os.path.join(cdir_ck, name))
    pseg = os.path.join(pdir_ck, 'segments_%s.json' % m['runid'])
    if os.path.isfile(pseg):
        shutil.copyfile(pseg, os.path.join(cdir_ck, 'segments_%s.json' % crun))
    fd = os.open(cdir_ck, os.O_RDONLY)
    os.fsync(fd)
    os.close(fd)
    print('written: %s and %s' % (cdir_out, os.path.join(cdir_ck, name)))


if __name__ == '__main__':
    main()
