# `RT-PINNs`
## Turbulent Transition, Mesoscale Behavior, and Layer Growth in Compressible Rayleigh–Taylor Mixing with Mesh-Free Neural Solvers

> Michael D. Walker, S. Trevor Fush, and Michael E. Mueller\
> Department of Mechanical and Aerospace Engineering, Princeton University\
> Submitted to *Physica D: Nonlinear Phenomena*, December 2026

## Overview
This repository holds the code, the derived data, and the text of the paper. The neural solver, `RT-PINN`, uses physics-informed neural networks (PINNs) to solve the two-dimensional, compressible Navier–Stokes equations for a heavy gas above a light gas. It is written in `Python` with `PyTorch`. The solutions are compared with implicit large eddy simulations (iLES) by the high-order finite difference code [`pyranda`](https://github.com/LLNL/pyranda).

* **Forward Problem:** The growth of a single-mode or multi-mode interface, with one network for the whole time or one network per time window.
* **Inverse Problem:** The recovery of the initial interface from later snapshots of the mixing layer.
* **iLES:** The reference solutions by `pyranda`, on grids of up to 1568 × 1120 points.

![Schematic of the neural solver](paper/figures/fig_schematic.png)

The MAE557 class project from which the paper grew is in `class_project/`.

## Folder Structure
* `rtpinn/`: Neural solver, with the equations, networks, losses, sampling, training, time marching, inverse problem, and diagnostics. The figures and videos of the paper are drawn in `rtpinn/figs/`.
* `iles/`: `pyranda` input file of the iLES, with the `Bash` scripts that build `pyranda` and start the simulations.
* `scripts/`: Figure driver, and analyses of the growth, the vortex roll-up, and the cost of an optimization loop.
* `benchmarks/`: Timing of both solvers, and the cost tables.
* `tests/`: Unit tests.
* `results/`: Settings and final losses of every training, recovered interfaces of the inverse problem, and cost tables.
* `paper/`: Manuscript, supplementary material, and figures, with the `LaTeX` source. The folder `IWPCTM19_documents/` holds the extended abstract and the poster for the 19th International Workshop on the Physics of Compressible Turbulent Mixing.
* `pyranda-main/`: Copy of `pyranda`.
* `class_project/`: Class project, with the `Jupyter` notebook, report, and figures.

## Getting Started

### Prerequisites
The code was tested on Windows 11, with the iLES in the Windows Subsystem for Linux. The commands below are written for `Bash` (on Windows, `Git Bash`, and the Linux shell for the iLES) and start in the top folder of the repository.

* **Neural Solver:** `Python` 3.12 with the libraries in `requirements.txt` (`PyTorch`, `NumPy`, `SciPy`, `Matplotlib`, `imageio-ffmpeg`, and `psutil`).
* **iLES:** Linux, macOS, or the Windows Subsystem for Linux, and `conda` from [`Miniforge`](https://github.com/conda-forge/miniforge).
* **Paper:** A `LaTeX` distribution with `pdfLaTeX` and `BibTeX`.

### Installation
The first two lines create the environment of the neural solver. With an NVIDIA GPU, install the [`CUDA` build of `PyTorch`](https://pytorch.org/get-started/locally/) before the libraries in `requirements.txt`.

```bash
conda create -n rtpinn python=3.12 -y
conda activate rtpinn
pip install -r requirements.txt
```

The next script builds `pyranda` in `~/pyranda-src` and creates the `conda` environment `pyranda`. It is needed for new iLES only.

```bash
bash iles/setup_pyranda.sh
```

### How to Run
1. **Check the installation:**
    ```bash
    python tests/run_tests.py test_physics
    ```
2. **Train a small network:** This takes less than a minute.
    ```bash
    python -m rtpinn train --preset enhanced --scale smoke --threads 2 --out results/examples/smoke
    ```
3. **List the configurations and options:** The commands are `train`, `chain`, `eval`, `study`, `bayesopt`, `inverse`, and `presets`.
    ```bash
    python -m rtpinn presets
    python -m rtpinn train --help
    ```
4. **Run all tests:** This takes about 15 minutes.
    ```bash
    python tests/run_tests.py
    ```

An interrupted training resumes from the last checkpoint when the command is repeated.

## Reproducing the Paper
Every training folder in `results/` keeps the full settings in `config.json`, which `train` and `chain` read with the option `--config`. The inverse problems have further settings in `inverse_config.json`, and `inverse` takes all of them as options. The folder names stand for the following solvers.

| Folder in `results/` | Solver of the Paper |
|---|---|
| `runs/baseline_local` | Baseline solver |
| `runs/enhanced_local`, `runs/mm_twin_local` | Soft-IC solver (single mode, multi-mode) |
| `growth/nl05_hardp0_unif_t20`, `growth/mm_hardp0` | Hard-IC solver (single mode, multi-mode) |
| `growth/nl05_chain_w5`, `growth/mm_chain` | Marching solver (single mode, multi-mode) |
| `growth/*_to_wall` | Marching solver, continued until the mixing layer reaches a wall |
| `growth/nl05_chain_w20` | Marching solver with longer time windows |
| Other `growth/nl05_chain_w5_*`, `growth/nl05_chain_w20_*`, `growth/nl05_chain_iles_seeded_t15` | Experiments on the vortex roll-up |
| Other `growth/nl05_hard*` | Variants of the hard-IC solver |
| `growth/lin*`, `runs/linear_*_local` | Linear growth |
| `runs/c1_nondim_local` to `runs/c6_soap_local`, `runs/enhanced_lbfgs_local` | Enhancements of the baseline, added one at a time |
| `runs/adam_*_local`, `runs/soap_siren_local` | Optimizers and activation functions |
| `bayesopt/linear_enhanced_local_growth` | Bayesian optimization of the network size |
| `inverse/inv_*_twin-*`, `inverse/inv_*_pyranda-*` | Inverse problem, with observations from a neural solver or an iLES |

### Forward Problem
Each training below takes about one to six hours on two or three CPU threads. The hard-IC solver uses one network for the whole time.

```bash
python -m rtpinn train --config results/growth/nl05_hardp0_unif_t20/config.json \
    --out results/examples/hard_ic --eval --npts 140
```

The marching solver uses one network per time window. The windows and the epochs of each window are in `chain.json`.

```bash
python -m rtpinn chain --config results/growth/nl05_chain_w5/config.json \
    --windows 0,5,10,15,20,25,30 --epochs-per-window 1500 \
    --out results/examples/marching --eval --npts 140
```

Some experiments on the vortex roll-up start from copies of the first windows of another marching solver. The folders `nl05_chain_w20_retrain_*` share the window `w00` with `nl05_chain_w20`, and `nl05_chain_w5_cap_*` share `w00` to `w02` with `nl05_chain_w5`. To repeat such a training, copy the `chain.json` of the experiment and these windows into a new folder, put an empty file `done.json` into each copied window, and pass the settings listed under `later` in `chain.json`.

```bash
RTPINN_STRICT_RESUME=0 python -m rtpinn chain \
    --config results/growth/nl05_chain_w5_cap_epochs3x/config.json \
    --windows 0,5,10,15,17.5,20 --epochs-per-window 1500 \
    --later-set train.epochs=4500 train.lr_warmup=150 train.pde_band_warm=600 \
    --out results/examples/cap_epochs3x --eval --npts 140
```

Two of the experiments need a prepared window, which the programs in `scripts/vortex_rollup/` write. The wider second window of `nl05_chain_w20_retrain_width256` comes from `experiments_widen.py`, and the first window of `nl05_chain_iles_seeded_t15` comes from `diagnosis_fit_snapshot.py`.

The trainings in `results/runs/` come from named configurations.

```bash
python -m rtpinn train --preset baseline --threads 2 \
    --out results/examples/baseline --eval --npts 140
```

### Inverse Problem
This example recovers the multi-mode interface from four snapshots of the heavy-fluid mass fraction of an iLES, which must be performed first with `RT_CASE=mm bash iles/run_pyranda.sh 560 2` (see the next section). The recovered amplitudes (`a_rec`), cosine and sine coefficients (`c_rec` and `s_rec`), and thickness (`delta_rec`) are written to `inverse_report.json`.

```bash
python -m rtpinn inverse --truth results/pyranda/RT_2D_mm_N560 --truth-kind pyranda \
    --data field --times 5,10,15,20 --ansatz hard --inv-set reg=0 --threads 2 \
    --out results/examples/inverse_multimode
```

### iLES
The script `iles/run_pyranda.sh` takes the grid and the number of `MPI` ranks. With `RT_CASE=mm` in front, the same commands start from the multi-mode interface.

```bash
conda activate pyranda
RT_DELTA_N=212 bash iles/run_pyranda.sh 140 1
bash iles/run_pyranda.sh 280 1
bash iles/run_pyranda.sh 560 2
bash iles/run_pyranda.sh 1120 4
```

The coarsest grid takes a few minutes, and the finest grid takes about a day. Each simulation ends with the message `invalid dt` when the mixing layer reaches a wall, and the same command resumes an interrupted simulation. On the finest grid, the single-mode simulation needs half the time step at late times. It stops at `t = 36` and continues from the last checkpoint in a new folder.

```bash
bash iles/run_pyranda.sh 1120 4 36
python3 iles/fork_iles_ckpt.py --parent RT_2D_N1120 --k 72 --cfl 0.5
RT_CFL=0.5 bash iles/run_pyranda.sh 1120 4
```

After `export RT_OUT=${RTPINN_DATA:-$PWD}/results/pyranda/control`, the same three commands with `280` in place of `1120` and one rank in place of four repeat the control simulation, which tests the effect of the smaller time step on a coarser grid.

### Figures, Videos, and Tables
A figure or video is skipped with a message when the simulation or the trained network behind it is missing. The figures read the stored folders, so a repeated training appears in them only if `--out` names the stored folder (for `inverse`, with `--redo`). The figures go to `results/figures/` and the videos to `results/videos/`. The figure `main/growth` is `fig_growth.pdf` in the paper, and `supp/mixing` is `figS_mixing.pdf`. The figures on the vortex roll-up come from `diagnosis_figure.py` and `experiments_figure.py` in `scripts/vortex_rollup/`, which read the results of other programs there. The docstrings give the order.

```bash
python scripts/make_figures.py
python scripts/make_figures.py --only main/growth
python -m rtpinn.figs.videos
```

The numbers in the tables come from the following programs. A table with an S is one of the full supplement.

| Table | Program |
|---|---|
| 4 | `benchmarks/` |
| 5, S5 | `python -m rtpinn eval --npts 140`, `python -m rtpinn.figs.cache --all`, `scripts/growth_probe.py`, `scripts/vortex_rollup/` |
| 6, S2 | `scripts/vortex_rollup/`, `scripts/growth_probe.py` |
| 7, S3 | `python -m rtpinn inverse`, `iles/make_derived_truth.py` (snapshots of case E1) |
| S1 | `scripts/iles_growth.py`, `benchmarks/iles_counts.py` |
| S4 | `scripts/inverse_loop_count.py`, `benchmarks/` |

### Cost Tables
The programs in `benchmarks/` count the cycles and epochs of the stored simulations and trainings, plan and time the benchmarks, and combine the results. The timings to make, with the command of each, are listed in the two files `plan.json` that `iles_plan.py` and `nn_plan.py` write.

```bash
python benchmarks/iles_counts.py && python benchmarks/iles_plan.py
python benchmarks/nn_counts.py && python benchmarks/nn_plan.py
# after the timings
python benchmarks/iles_bench_summary.py && python benchmarks/nn_cost_table.py
python benchmarks/cost_table.py
```

### Manuscript
The manuscript and the short supplement compile in `paper/submission/`, and the full supplement compiles in `paper/`. The extended abstract is `main.tex` in `paper/IWPCTM19_documents/`.

```bash
cd paper/submission
pdflatex Physica_D_PINNs_Manuscript && bibtex Physica_D_PINNs_Manuscript
pdflatex Physica_D_PINNs_Manuscript && pdflatex Physica_D_PINNs_Manuscript
```

## Data
The repository holds the small text files of `results/` only. The iLES fields and the trained networks take several gigabytes and are available from the corresponding author on reasonable request. They may be stored outside the repository, in which case the environment variable `RTPINN_DATA` names the folder that holds `results/`. Paths to these data in a command, for example after `--truth`, must then be given in full.

## Citation
```bibtex
@article{Walker2026,
  author  = {Walker, Michael D. and Fush, S. Trevor and Mueller, Michael E.},
  title   = {Turbulent Transition, Mesoscale Behavior, and Layer Growth in Compressible
             {R}ayleigh--{T}aylor Mixing with Mesh-Free Neural Solvers},
  journal = {Physica D: Nonlinear Phenomena},
  year    = {2026},
  note    = {Submitted}
}
```

## Acknowledgments
The iLES use [`pyranda`](https://github.com/LLNL/pyranda), written by B. J. Olson at Lawrence Livermore National Laboratory and distributed under the GNU Lesser General Public License, version 2.1 (`pyranda-main/LICENSE`).
