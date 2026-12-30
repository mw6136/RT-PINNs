#!/usr/bin/env bash
# Run the iLES deck on one machine (Linux, macOS, or WSL2), one grid after another.
#
#   [RT_CASE=mm] [RT_...=...] bash iles/run_pyranda.sh [GRIDS] [MAX_RANKS] [TSTOP]
#     GRIDS      comma-separated list of NPTS (default 140,280,560,1120)
#     MAX_RANKS  upper bound on the MPI ranks (default: number of physical cores)
#     TSTOP      end time (default 100)
# Environment, besides the variables of the deck (see pyranda_rt_deck.py):
#   RT_OUT           folder of the outputs and solver logs (default results/pyranda in RTPINN_DATA or the repository)
#   PYRANDA_SRC      the pyranda build (default ~/pyranda-src)
#   RT_FORCE=1       overwrite the outputs and the log of an earlier simulation
#   RT_CHECK_ONLY=1  only check whether every grid may run (exit 0) or not (exit 3)
#
# The same command resumes an interrupted grid and skips a finished one, and a larger TSTOP continues it. A call that
# would start a grid from t = 0 over existing outputs or a solver log is refused before anything runs (exit 3).
# The script stops at the first grid that ends before TSTOP, as every simulation that reaches a wall does.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
DECK=$HERE/pyranda_rt_deck.py
GRIDS=${1:-140,280,560,1120}
TSTOP=${3:-100}
if [ -n "${2:-}" ]; then
    MAXR=$2
elif command -v lscpu > /dev/null 2>&1; then
    MAXR=$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l)
elif [ "$(uname)" = "Darwin" ]; then
    MAXR=$(sysctl -n hw.physicalcpu)
else
    MAXR=$(nproc)
fi

# valid rank counts: px divides nx, py divides ny, and a block has at least 16 points per direction
valid() {
    case $1 in
        140) echo "1 2 4 5 7 8 10 14 16 20 28 35 49" ;;
        280) echo "1 2 4 5 7 8 10 14 16 20 28 32 35 40 49 56 64 70 80 98 112 140 196" ;;
        560|1120) echo "1 2 4 5 7 8 10 14 16 20 28 32 35 40 49 56 64 70 80 98 112 128 140 160 196 224 245 256" ;;
        *) echo "unsupported Npts $1" >&2; exit 1 ;;
    esac
}

# with the default stack of 8 MB, the Fortran setup of pyranda crashes at NPTS = 1120 on 1 or 2 ranks
ulimit -s unlimited 2> /dev/null || ulimit -s "$(ulimit -H -s)" 2> /dev/null || true
SRC=${PYRANDA_SRC:-$HOME/pyranda-src}  # built by setup_pyranda.sh
export PYTHONPATH="$SRC:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg OMP_NUM_THREADS=1
python -c "import pyranda" 2> /dev/null || { echo "pyranda not importable from $SRC: run setup_pyranda.sh, then conda activate pyranda" >&2; exit 1; }
OUT=${RT_OUT:-${RTPINN_DATA:-$ROOT}/results/pyranda}

ranks() {  # MPI ranks for grid $1: the largest valid count up to MAXR
    local np=1 c
    for c in $(valid "$1"); do
        if [ "$c" -le "$MAXR" ]; then np=$c; fi
    done
    echo "$np"
}

logname() {  # solver log of grid $1 in OUT, the same name for every RT_DELTA_N, RT_CFL, and RT_MODES
    echo "log_${RT_CASE:-single}_${RT_IC_PRESSURE:-mean}_N$1.txt"
}

# Prints 'ckpt-query: <action> <reason>', the query of the deck (without MPI and without writing), and then
# 'ckpt-outputs: yes|no <folder>', whether the run folder holds outputs of a simulation.
QUERY_PY='
import os, sys
deck = os.path.abspath(sys.argv[1])
sys.argv = [deck] + sys.argv[2:]
sys.path[0] = os.path.dirname(deck)
g = {"__name__": "__main__", "__file__": deck}
try:
    exec(compile(open(deck, "rb").read(), deck, "exec"), g)
except SystemExit:
    pass
print("ckpt-outputs: %s %s" % ("yes" if g["outputs_any"]() else "no", g["OUTDIR_ABS"]))
'
guard() {  # GRID RANKS: status 0 if the grid may run, 1 (with the reason on stderr) if it is refused
    local out q dir has log
    out=$(cd "$OUT" && RT_CKPT_QUERY=1 RT_CKPT_NPROCS="$2" python -B -c "$QUERY_PY" "$DECK" "$1" "$TSTOP" 2>&1) || true
    q=$(printf '%s\n' "$out" | grep '^ckpt-query:' | tail -n 1 || true)
    dir=$(printf '%s\n' "$out" | grep '^ckpt-outputs:' | tail -n 1 || true)
    case $dir in
        "ckpt-outputs: yes "*) has=yes ;;
        "ckpt-outputs: no "*) has=no ;;
        *) has=unknown ;;
    esac
    dir=${dir#ckpt-outputs: * }
    log=$(logname "$1")
    if [ "${RT_CHECK_ONLY:-}" = 1 ]; then echo "=== Npts = $1 on $2 ranks: ${q:-the query failed}"; fi
    case $q in
        "ckpt-query: fresh"*|"ckpt-query: off"*)  # a start from t = 0 with a new log
            if [ "$has" = no ] && [ ! -s "$OUT/$log" ]; then return 0; fi ;;
        "ckpt-query: refuse"*|"ckpt-query: busy"*)  # the deck itself refuses and overwrites nothing
            if [ "${RT_CHECK_ONLY:-}" != 1 ]; then return 0; fi
            echo "run_pyranda.sh: refused: the deck would not run Npts = $1 (${q#ckpt-query: }). Nothing was" \
                 "started or written. RT_FORCE=1 does not pass it: the deck would still refuse." >&2
            return 1 ;;
        "ckpt-query: "*) return 0 ;;  # done or resume, nothing is overwritten
    esac
    if [ "${RT_FORCE:-}" = 1 ]; then
        echo "=== RT_FORCE=1: Npts = $1 passes the guard, although it may overwrite earlier outputs or its solver" \
             "log (${q:-the query failed})"
        return 0
    fi
    if [ "$has" = yes ]; then
        echo "run_pyranda.sh: refused: $dir holds the outputs of a simulation, and the deck would start Npts = $1 over" \
             "from t = 0 there, overwriting them and the solver log (${q#ckpt-query: }). Nothing was started or" \
             "written. Set RT_OUT to another folder to run it there, or RT_FORCE=1 to overwrite." >&2
    elif [ "$has" = no ] && [ -n "$q" ]; then
        echo "run_pyranda.sh: refused: the deck would start Npts = $1 from t = 0 in $dir (${q#ckpt-query: })," \
             "and its solver log $OUT/$log already exists and is not empty, so the simulation would overwrite it. The" \
             "log name does not carry RT_DELTA_N, RT_CFL, or RT_MODES, so it may be the log of another simulation. Nothing" \
             "was started or written. Set RT_OUT to another folder to run it there, or RT_FORCE=1 to overwrite." >&2
    else
        echo "run_pyranda.sh: refused: the deck's query for Npts = $1 failed, so whether it would overwrite" \
             "outputs in $OUT is not known. Nothing was started or written. Fix the error below, or set RT_FORCE=1" \
             "to run anyway." >&2
        printf '%s\n' "$out" | grep -v '^ckpt-' | tail -n 5 >&2
    fi
    return 1
}

# every grid must pass the guard before the first one runs
if [ -d "$OUT" ]; then
    for N in ${GRIDS//,/ }; do
        guard "$N" "$(ranks "$N")" || exit 3
    done
fi
if [ "${RT_CHECK_ONLY:-}" = 1 ]; then
    [ -d "$OUT" ] || echo "=== $OUT does not exist yet: nothing there to overwrite"
    echo "=== RT_CHECK_ONLY=1: every grid of this call ($GRIDS) may run in $OUT; nothing was started or written"
    exit 0
fi
mkdir -p "$OUT"
cd "$OUT"
for N in ${GRIDS//,/ }; do
    NP=$(ranks "$N")
    LOG=$(logname "$N")
    # what the deck will do with this grid: done, resume, fresh, refuse, busy, or off
    Q=$(RT_CKPT_QUERY=1 RT_CKPT_NPROCS="$NP" python "$DECK" "$N" "$TSTOP" 2> /dev/null | grep '^ckpt-query:' | tail -n 1 || true)
    [ -n "$Q" ] || Q="ckpt-query: unknown"
    echo "=== case ${RT_CASE:-single}, Npts = $N on $NP ranks (max $MAXR), tstop = $TSTOP; log: $OUT/$LOG"
    echo "=== $Q"
    case $Q in
        "ckpt-query: done"*) echo "=== Npts = $N has ended at this tstop: skipped"; continue ;;
        "ckpt-query: fresh"*|"ckpt-query: off"*) TEE_APPEND= ;;  # new log
        *) TEE_APPEND=-a; echo "=== $(date -Is) $Q" >> "$LOG" ;;  # append to the log
    esac
    start=$(date +%s)
    mpirun -np "$NP" python "$DECK" "$N" "$TSTOP" 2>&1 | tee $TEE_APPEND "$LOG"
    echo "=== Npts = $N finished in $(( $(date +%s) - start )) s"
done
