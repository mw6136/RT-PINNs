#!/usr/bin/env bash
# One repeat of an iLES (pyranda) cost benchmark, on Linux or in WSL, with Miniforge in ~/miniforge3.
#
#   bash benchmarks/iles_bench.sh NPTS RANKS CASE START CYCLES OUTDIR
#     NPTS    140 | 280 | 560 | 1120
#     RANKS   MPI ranks (the stored simulations used 1 at 140 and 280, 2 at 560, 4 at 1120)
#     CASE    single | mm
#     START   fresh (t = 0), t<T> (the stored fields dump at time T, for example t30), or the path of a fields_t*.npz
#     CYCLES  timed solver cycles after the warm-up
#     OUTDIR  new or empty folder under results/bench/
#   Environment, with the defaults in parentheses:
#     RT_BENCH_WARMUP (5)       least number of warm-up cycles
#     RT_BENCH_WARMUP_S (0)     least time in s from the start to the end of the warm-up (120 gives sustained clocks)
#     RT_BENCH_PROBES (2)       timed dumps per kind of output
#     BENCH_TIMEOUT_S (0)       time limit of mpirun in s, 0 for none
#     KEEP_DUMPS (0)            1 keeps the fields and video dumps
#     WINPROBE (1)              load probes on Windows: 1 all, cpu the CPU % alone, 0 none
#     MPIRUN_OPTS, TASKSET      options of mpirun, vCPU list for taskset (both empty, as for the stored simulations)
#     ALLOW_SHARED_BINDING (0)  1 allows the default binding while another simulation runs
#     RT_DELTA_N                interface thickness 2 Lx / RT_DELTA_N (212 at 140, else 256)
#
# Writes to OUTDIR: log.txt, run.json (command, exit code, wall time, load before and after), and the timings in
# BENCH_RT_2D_*/bench.json. Stored simulations are only read. Exit status: that of the deck, or 2 for a usage error.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="$(cd "$HERE/.." && pwd)"
DATA="${RTPINN_DATA:-$PROJ}"  # the folder that holds results/
DECK="$HERE/iles_bench_deck.py"
usage() { sed -n '2,23p' "${BASH_SOURCE[0]}" >&2; exit 2; }
[ $# -eq 6 ] || usage
NPTS=$1; RANKS=$2; CASE=$3; START=$4; CYCLES=$5; OUTDIR=$6
case $NPTS in 140|280|560|1120) ;; *) echo "iles_bench: NPTS must be 140, 280, 560, or 1120" >&2; exit 2 ;; esac
case $CASE in single|mm) ;; *) echo "iles_bench: CASE must be single or mm" >&2; exit 2 ;; esac
[[ $RANKS =~ ^[0-9]+$ ]] && [ "$RANKS" -ge 1 ] || { echo "iles_bench: RANKS must be a positive integer" >&2; exit 2; }
[[ $CYCLES =~ ^[0-9]+$ ]] && [ "$CYCLES" -ge 1 ] || { echo "iles_bench: CYCLES must be a positive integer" >&2; exit 2; }
[[ ${BENCH_TIMEOUT_S:-0} =~ ^[0-9]+$ ]] || { echo "iles_bench: BENCH_TIMEOUT_S must be a whole number of seconds" >&2; exit 2; }
[[ ${RT_BENCH_WARMUP_S:-0} =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "iles_bench: RT_BENCH_WARMUP_S must be >= 0" >&2; exit 2; }
# OUTDIR must lie under results/bench/, as written and with the symbolic links resolved
case "/$OUTDIR/" in */../*|*/./*) echo "iles_bench: OUTDIR must not contain '.' or '..' components" >&2; exit 2 ;; esac
case $OUTDIR in /*) ;; *) OUTDIR="$DATA/$OUTDIR" ;; esac
case "$OUTDIR/" in
    "$DATA/results/bench/"*) ;;
    *) echo "iles_bench: OUTDIR must lie under $DATA/results/bench/" >&2; exit 2 ;;
esac
BENCHROOT_P="$(cd "$DATA/results/bench" 2> /dev/null && pwd -P)" || { echo "iles_bench: no $DATA/results/bench" >&2; exit 2; }
mkdir -p "$OUTDIR" || exit 2
OUTDIR="$(cd "$OUTDIR" && pwd -P)"
case "$OUTDIR/" in
    "$BENCHROOT_P/"?*) ;;
    *) echo "iles_bench: $OUTDIR (resolved) does not lie under $BENCHROOT_P/" >&2; rmdir "$OUTDIR" 2> /dev/null; exit 2 ;;
esac
if [ -n "$(ls -A "$OUTDIR")" ]; then echo "iles_bench: $OUTDIR is not empty (one folder per repeat)" >&2; exit 2; fi
# the default binding puts rank r on vCPUs 2r and 2r+1, which a running simulation also uses
if [ -z "${TASKSET:-}" ] && [ "${ALLOW_SHARED_BINDING:-0}" != 1 ] && pgrep -f pyranda_rt_deck > /dev/null 2>&1; then
    echo "iles_bench: production pyranda ranks are running and TASKSET is empty: the default binding would share their" \
         "vCPUs (TASKSET=8-13 MPIRUN_OPTS='--bind-to none' for a test beside production, or ALLOW_SHARED_BINDING=1)" >&2
    rmdir "$OUTDIR" 2> /dev/null
    exit 2
fi

# the stored simulations at 140 have a thicker interface
if [ -z "${RT_DELTA_N:-}" ] && [ "$NPTS" = 140 ]; then RT_DELTA_N=212; fi
DN=${RT_DELTA_N:-256}
# start state: a fields dump of the stored simulation of this grid and case
FROM=
case $START in
    fresh) ;;
    t[0-9]*)
        T=${START#t}
        TAG=""
        [ "$CASE" = mm ] && TAG="mm_"
        [ "$DN" != 256 ] && TAG="${TAG}d${DN}_"
        FN=$(printf 'fields_t%07.3f.npz' "$T")
        FROM="$DATA/results/pyranda/RT_2D_${TAG}N$NPTS/$FN"
        if [ ! -f "$FROM" ] && [ "$NPTS" = 1120 ] && [ "$CASE" = single ]; then
            # the continuation at CFL 0.5 (from t = 36) holds the dumps of all times
            FROM="$DATA/results/pyranda/RT_2D_cfl0.5_N1120/$FN"
        fi ;;
    *) FROM=$START ;;
esac
if [ -n "$FROM" ] && [ ! -f "$FROM" ]; then echo "iles_bench: no production dump $FROM" >&2; exit 2; fi

# environment as in iles/run_pyranda.sh, with every other setting of the deck cleared
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate pyranda || { echo "iles_bench: conda env pyranda missing" >&2; exit 2; }
ulimit -s unlimited 2> /dev/null || ulimit -s "$(ulimit -H -s)" 2> /dev/null || true
SRC=${PYRANDA_SRC:-$HOME/pyranda-src}
export PYTHONPATH="$SRC:$PROJ" MPLBACKEND=Agg OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset RT_CKPT_DT RT_CKPT_DIR RT_CKPT_KEEP RT_CKPT_RESUME RT_CKPT_VERIFY RT_CKPT_QUERY RT_CKPT_NPROCS \
      RT_MODES RT_IC_PRESSURE RT_CFL RT_VIDEO_DT RT_BENCH_FROM
export RT_CASE=$CASE RT_DELTA_N=$DN RT_BENCH_CYCLES=$CYCLES RT_BENCH_WARMUP=${RT_BENCH_WARMUP:-5} \
       RT_BENCH_PROBES=${RT_BENCH_PROBES:-2} RT_BENCH_WARMUP_S=${RT_BENCH_WARMUP_S:-0} BENCH_TIMEOUT_S=${BENCH_TIMEOUT_S:-0}
[ -z "$FROM" ] || export RT_BENCH_FROM="$(realpath "$FROM")"  # absolute, as the deck starts in OUTDIR
python -c "import pyranda" > /dev/null 2>&1 || { echo "iles_bench: pyranda not importable from $SRC" >&2; exit 2; }
if [ -n "$FROM" ]; then  # check that the dump holds the arrays the deck needs
    python -c "
import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    miss = [n for n in ('t', 'cycle', 'rho', 'u', 'v', 'p', 'Yh') if n + '.npy' not in z.namelist()]
sys.exit('iles_bench: %s lacks %s' % (sys.argv[1], miss) if miss else 0)
" "$FROM" || exit 2
fi

# load probes (OUTDIR/probe_<when>.txt, key=value lines)
busy_vcpus() {  # mean busy vCPUs of the WSL VM over $1 s (/proc/stat: user nice system idle iowait irq softirq steal)
    local a b tot=0 idle i
    read -ra a < /proc/stat; sleep "$1"; read -ra b < /proc/stat
    for i in 1 2 3 4 5 6 7 8; do tot=$((tot + b[i] - a[i])); done
    idle=$(( (b[4] - a[4]) + (b[5] - a[5]) ))
    # getconf instead of nproc, which returns OMP_NUM_THREADS (1 here)
    awk -v t="$tot" -v i="$idle" -v n="$(getconf _NPROCESSORS_ONLN)" 'BEGIN { printf "%.3f", (t > 0 ? (t - i) / t * n : 0) }'
}
probe() {  # $1 = before | after
    local f="$OUTDIR/probe_$1.txt" W=/mnt/c/Windows/System32
    {
        echo "when=$(date -Is)"
        echo "loadavg=$(cut -d' ' -f1-3 /proc/loadavg)"
        echo "busy_vcpus_3s=$(busy_vcpus 3)"
        echo "wsl_top=$(ps -eo pcpu=,pid=,args= --sort=-pcpu | head -6 | cut -c1-140 | tr '\n' '|')"
        echo "wsl_pyranda=$(pgrep -fa 'pyranda_rt_deck|iles_bench_deck' | cut -c1-120 | tr '\n' '|')"
        if [ "${WINPROBE:-1}" != 0 ] && [ -x "$W/typeperf.exe" ]; then
            echo "win_cpu_pct=$("$W/typeperf.exe" '\Processor(_Total)\% Processor Time' -sc 3 2> /dev/null | tr -d '\r' |
                awk -F'","' 'NR > 2 && NF == 2 { gsub(/"/, "", $2); s += $2; n++ } END { if (n) printf "%.1f", s / n }')"
        fi
        if [ "${WINPROBE:-1}" = 1 ] && [ -x "$W/tasklist.exe" ]; then
            echo "win_python=$("$W/tasklist.exe" /FI 'IMAGENAME eq python.exe' /FO CSV /NH 2> /dev/null |
                tr -d '\r' | grep -i '^"python' | cut -d, -f1,2 | tr '\n' '|')"
            echo "win_power_battery_status=$("$W/WindowsPowerShell/v1.0/powershell.exe" -NoProfile -NonInteractive \
                -Command '(Get-CimInstance Win32_Battery | Select-Object -First 1).BatteryStatus' 2> /dev/null | tr -d '\r\n')"
        fi
    } > "$f"
}

probe before
echo "iles_bench: N$NPTS $CASE dN $DN on $RANKS rank(s), start $START, $RT_BENCH_WARMUP + $CYCLES cycles" \
     "(warm-up at least $RT_BENCH_WARMUP_S s, limit ${BENCH_TIMEOUT_S} s) -> $OUTDIR"
cd "$OUTDIR" || exit 2
LAUNCH=()
[ -z "${TASKSET:-}" ] || LAUNCH=(taskset -c "$TASKSET")
TMO=()  # time limit: TERM, then KILL 60 s later
[ "$BENCH_TIMEOUT_S" = 0 ] || TMO=(timeout --signal=TERM --kill-after=60 "$BENCH_TIMEOUT_S")
read -ra MPIOPTS <<< "${MPIRUN_OPTS:-}"
echo "launch: ${TMO[*]} ${LAUNCH[*]} mpirun ${MPIOPTS[*]} -np $RANKS python $DECK $NPTS" > launch.txt
T0=$(date +%s.%N)
"${TMO[@]}" "${LAUNCH[@]}" mpirun "${MPIOPTS[@]}" -np "$RANKS" python "$DECK" "$NPTS" > log.txt 2>&1
RC=$?
if [ "$BENCH_TIMEOUT_S" != 0 ] && { [ "$RC" = 124 ] || [ "$RC" = 137 ]; }; then
    echo "iles_bench: stopped after the limit of $BENCH_TIMEOUT_S s (exit $RC)" | tee -a log.txt
fi
T1=$(date +%s.%N)
probe after
cd "$PROJ" || exit 2
BJ=$(ls "$OUTDIR"/BENCH_RT_2D_*/bench.json 2> /dev/null | head -n 1)
if [ "${KEEP_DUMPS:-0}" != 1 ]; then
    rm -f "$OUTDIR"/BENCH_RT_2D_*/fields_t*.npz
    rm -rf "$OUTDIR"/BENCH_RT_2D_*/video
fi
python "$HERE/iles_bench_record.py" "$OUTDIR" "$RC" "$T0" "$T1" "$NPTS" "$RANKS" "$CASE" "$START" "$CYCLES" "$DN" \
    "${FROM:-}" "${BJ:-}"
exit "$RC"
