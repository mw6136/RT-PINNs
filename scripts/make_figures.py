"""Build the figures into results/figures/ as PDF and PNG files.

    python scripts/make_figures.py [--only NAME ...] [--list] [--skip-cache-check] [--threads 2]

The figure functions are in the modules of rtpinn/figs. Messages also go to results/figures/make_figures.log.
"""
from __future__ import annotations

import argparse
import fnmatch
import importlib
import os
import sys
import time
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
MODULES = ("forward", "evolution", "multimode", "study", "mixing_figs", "inverse_figs", "collocation",
           "profile_evolution", "perf")


def load_figures():
    """({name: figure function}, {name: [jobs of rtpinn/figs/cache.py it needs]}) of all modules."""
    figures, caches = {}, {}
    for m in MODULES:
        mod = importlib.import_module(f"rtpinn.figs.{m}")
        figures.update(mod.FIGURES)
        caches.update(getattr(mod, "CACHES", {}))
    return figures, caches


def draw(name, fn, log):
    """Draw and save one figure. Returns 'drawn', 'skipped' (data are missing), or 'failed'."""
    import matplotlib.pyplot as plt

    from rtpinn.figs import common as C
    t0 = time.time()
    try:
        C.use_style()
        C.save_fig(fn(C.FigContext(log)), name, log=log)
        log(f"[figures] {name}: drawn in {time.time() - t0:.0f} s")
        return "drawn"
    except (C.NeedsData, FileNotFoundError) as exc:
        log(f"[figures] {name}: skipped, needs {getattr(exc, 'what', None) or exc.filename or exc}")
        return "skipped"
    except Exception:
        log(f"[figures] {name}: failed\n{traceback.format_exc()}")
        return "failed"
    finally:
        plt.close("all")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", nargs="+", metavar="NAME", default=["*"],
                    help="names or patterns of the figures to build, such as main/growth or 'supp/*' (default all)")
    ap.add_argument("--list", action="store_true", help="list the figures and exit")
    ap.add_argument("--skip-cache-check", action="store_true", help="do not fill missing or outdated caches first")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads (default 2)")
    a = ap.parse_args()
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # read when numpy and torch are imported
        os.environ[k] = str(a.threads)
    sys.path.insert(0, str(CODE))
    import torch
    torch.set_num_threads(a.threads)
    from rtpinn.figs import cache
    from rtpinn.figs import common as C
    os.chdir(C.ROOT)
    figures, caches = load_figures()
    if a.list:
        for name, fn in figures.items():
            print(f"{name:34s} {fn.__doc__.strip().splitlines()[0]}")
        return 0
    unknown = [p for p in a.only if not fnmatch.filter(figures, p)]
    if unknown:
        ap.error(f"no figure matches {', '.join(unknown)} (see --list)")
    names = [n for n in figures if any(fnmatch.fnmatch(n, p) for p in a.only)]
    C.FIG_ROOT.mkdir(parents=True, exist_ok=True)
    with open(C.FIG_ROOT / "make_figures.log", "w", encoding="utf-8") as f:
        def log(msg):
            print(msg, flush=True)
            print(msg, file=f, flush=True)

        if not a.skip_cache_check:
            cache.ensure(list(dict.fromkeys(c for n in names for c in caches.get(n, []))), log=log)
        result = [draw(n, figures[n], log) for n in names]
        log("[figures] " + ", ".join(f"{result.count(k)} {k}" for k in ("drawn", "skipped", "failed")))
    return 1 if "failed" in result else 0


if __name__ == "__main__":
    sys.exit(main())
