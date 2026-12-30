"""Shared helpers of the programs in benchmarks/: folders, files, and the quality of a timing."""
import csv
import json
import os
import platform
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('RTPINN_DATA') or CODE).resolve()  # the folder that holds results/
BENCH = ROOT / 'results' / 'bench'
MACHINE = (f'{platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs, '
           f'{platform.platform(terse=True)}')
MAX_OTHER_CORES = 0.502  # a timing of a network counts only if other programs used fewer cores
DRIFT_MAX = 0.03  # largest relative change from the first to the last third of the times of a steady repeat


# ---- files ----
def read_json(path):
    """Content of a JSON file, None if it is missing or not readable."""
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def load(path, program):
    """Content of a JSON file that another program of this folder writes."""
    data = read_json(path)
    if data is None:
        raise SystemExit(f'cannot read {path}: run benchmarks/{program} first')
    return data


def write_json(path, **data):
    """Write the data and the time of writing, through a temporary file, so that an interrupted program leaves no torn
    file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(f'{path}.tmp', 'w', encoding='utf-8') as f:
        json.dump({'written': time.strftime('%Y-%m-%dT%H:%M:%S'), **data}, f, indent=1)
    os.replace(f'{path}.tmp', path)


def write_csv(path, columns, rows):
    """Write these columns of the rows (dicts), with an empty cell for a missing value."""
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def rel(path):
    """Path relative to ROOT, with forward slashes."""
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def rnd(x, nd=4):
    return None if x is None else round(float(x), nd)


# ---- quality of a timing ----
def check_others(cores):
    """Failed check of a repeat on the mean number of cores that other programs used, as a list."""
    if cores is not None and cores >= MAX_OTHER_CORES:
        return [f'other processes used {cores:.2f} cores (limit {MAX_OTHER_CORES:g})']
    return []


def judge(repeats, planned):
    """(repeats to use, 'clean' or 'flagged', reasons) of a timing, from the name, the drift, and the failed checks of
    each repeat. Repeats that failed a check are used only if none passed. A timing is flagged if fewer than `planned`
    repeats passed, or if one in use is not steady."""
    good = [r for r in repeats if not r['failed']]
    used, why = good or repeats, []
    if len(good) < planned:
        why = [f'{len(good)} good repeats of {planned} planned' if good else 'no repeat passed the checks']
        why += [f"{r['name']}: {'; '.join(r['failed'])}" for r in repeats if r['failed']]
    why += [f"{r['name']}: not steady: last third {100 * r['drift']:+.1f} % against the first" for r in used
            if abs(r['drift'] or 0.0) > DRIFT_MAX]
    return used, 'flagged' if why else 'clean', why
