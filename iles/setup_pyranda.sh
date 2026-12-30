#!/usr/bin/env bash
# Build pyranda from pyranda-main/ and create the conda environment for it (Linux, macOS, or WSL2 with Ubuntu).
#
#   bash iles/setup_pyranda.sh [ENV_NAME]        (default pyranda)
#
# Needs conda or mamba, for example Miniforge (https://github.com/conda-forge/miniforge), installed inside WSL2 on
# Windows. The build is a copy with LF line endings in $PYRANDA_SRC (default ~/pyranda-src, deleted first if it exists),
# because the Linux file system is much faster than /mnt/c. All packages come from conda-forge, so that mpi4py, mpif90,
# and the compiled parcop module use the same MPI. pyranda needs numpy < 2 and Python <= 3.12.
set -euo pipefail
ENV=${1:-pyranda}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORIG="$(cd "$HERE/../pyranda-main" && pwd)"
SRC=${PYRANDA_SRC:-$HOME/pyranda-src}
CONDA=$(command -v mamba || command -v conda || true)
if [ -z "$CONDA" ]; then
    echo "conda/mamba not found: install Miniforge first (https://github.com/conda-forge/miniforge)" >&2
    exit 1
fi

echo "copying $ORIG -> $SRC"
rm -rf "$SRC"
mkdir -p "$SRC"
cp -R "$ORIG"/. "$SRC"/
find "$SRC" -type f \( -name '*.py' -o -name '*.f90' -o -name '*.f' -o -name '*.sh' -o -name 'makefile' \
    -o -name 'Makefile' -o -name '*.c' -o -name '*.h' -o -name '*.txt' -o -name '*.cfg' -o -name '*.in' \) \
    -exec sed -i.crlf 's/\r$//' {} + && find "$SRC" -name '*.crlf' -delete
chmod +x "$SRC/pyranda/parcop/vendor.sh"

"$CONDA" create -y -n "$ENV" -c conda-forge python=3.11 "numpy<2" scipy matplotlib openmpi mpi4py compilers make
eval "$(conda shell.bash hook)"
conda activate "$ENV"
echo "python: $(which python)  mpif90: $(which mpif90)  mpicc: $(which mpicc)"
make -C "$SRC/pyranda/parcop" compiler=gnu python="$(which python)" mpif90="$(which mpif90)" mpicc="$(which mpicc)" info parcop.so
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}"
python -c "import pyranda; print('pyranda imports from', pyranda.__file__)"
mpirun -np 2 python -c "from mpi4py import MPI; c = MPI.COMM_WORLD; print('rank', c.rank, 'of', c.size, MPI.Get_library_version()[:24])"
echo
echo "Done. In each new shell:  conda activate $ENV"
echo "Then:                     RT_DELTA_N=212 bash iles/run_pyranda.sh 140 1"
echo "                          (a few minutes on 1 rank, checks the build)"
echo "Or, in another folder:    RT_OUT=<folder> RT_DELTA_N=212 bash iles/run_pyranda.sh 140 1"
echo "                          (the first call does not repeat a simulation that results/pyranda already holds)"
