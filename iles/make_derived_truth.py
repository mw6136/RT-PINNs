"""Build a truth folder with denser observation times for `python -m rtpinn inverse --truth-kind pyranda`.

    python iles/make_derived_truth.py SRC_RUN_DIR OUT_DIR 5:20:1        (start:stop:step, stop included)

Each fields_tTTT.TTT.npz (t, x, y, Yh) comes from the float64 fields file of that time, or else from the float16 video
frame. The source is only read, and OUT_DIR must not exist yet.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np


def main(src, out, spec):
    src, out = Path(src), Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new folder")
    a, b, s = (float(v) for v in spec.split(":"))
    times = [round(a + k * s, 6) for k in range(int(round((b - a) / s)) + 1)]
    out.mkdir(parents=True)
    shutil.copy2(src / "meta.json", out / "meta.json")
    rows = []
    for t in times:
        f = src / f"fields_t{t:07.3f}.npz"
        kind = "dump"
        if not f.exists():
            f, kind = src / "video" / f"video_t{t:07.3f}.npz", "video"
        if not f.exists():
            raise SystemExit(f"no dump or video frame at t = {t} in {src}")
        with np.load(f) as z:
            if abs(float(z["t"]) - t) > 1e-6:
                raise SystemExit(f"{f} holds t = {float(z['t'])}, not {t}")
            np.savez(out / f"fields_t{t:07.3f}.npz", t=np.float64(t), x=z["x"].astype(np.float64),
                     y=z["y"].astype(np.float64), Yh=z["Yh"].astype(np.float64))
        rows.append({"t": t, "source": kind, "file": f.name})
    (out / "derived.json").write_text(json.dumps({"source_run": str(src), "times": times, "files": rows}, indent=1))
    print(f"{len(times)} snapshots written to {out}: " + ", ".join(f"{r['t']:g} ({r['source']})" for r in rows))


if __name__ == "__main__":
    main(*sys.argv[1:4])
