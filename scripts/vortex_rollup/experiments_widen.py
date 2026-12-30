"""Start of the second window of nl05_chain_w20_retrain_width256, whose network is wider than that of the first window.

    python scripts/vortex_rollup/experiments_widen.py CHAIN_DIR

CHAIN_DIR holds the trained window w00, chain.json, and config.json with the new model.width. The script writes w01 at
epoch 0, and python -m rtpinn chain goes on from there (with RTPINN_STRICT_RESUME=0, because w00 has another width).
The first units of each layer take the weights of w00. The weights from the new units to the old ones and to the output
are zero, so the wider network starts from the end state of w00, as rtpinn.chain.warm_start does for equal widths.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch  # noqa: E402

from rtpinn.chain import _check_start, load_window, window_configs  # noqa: E402
from rtpinn.config import RunCfg  # noqa: E402
from rtpinn.train import Trainer  # noqa: E402


@torch.no_grad()
def widen(model, prev, out_init):
    """Copy the parameters and buffers of prev into the wider model, and scale the output layer by out_init."""
    old = dict(prev.named_parameters())
    for name, p in model.named_parameters():
        q = old[name]
        if name == "out.weight":
            p.zero_()
            p[:, :q.shape[1]] = q
        elif name.endswith(".weight"):
            p[:q.shape[0], :q.shape[1]] = q
            p[:q.shape[0], q.shape[1]:] = 0.0
        else:
            p[:q.shape[0]] = q
        if name.startswith("out."):
            p.mul_(float(out_init))
    old = dict(prev.named_buffers())
    for name, b in model.named_buffers():
        if name not in ("lo", "hi"):  # input normalization of the window
            b.copy_(old[name])
    model.clear_start_cache()


def main(chain_dir):
    d = Path(chain_dir)
    w01 = d / "w01"
    if w01.exists():
        raise SystemExit(f"{w01} exists")
    chain = json.loads((d / "chain.json").read_text())
    cfg = window_configs(RunCfg.load(d / "config.json"), chain["windows"], chain["epochs_per_window"][1],
                         chain["later"])[1]
    _, prev, _ = load_window(d / "w00")
    _check_start(w01, 1, prev)  # writes start.json
    trainer = Trainer(cfg, run_dir=w01, device="cpu", verbose=False, start=prev)
    widen(trainer.model, prev, cfg.model.out_init)
    trainer.cfg.save(w01 / "config.json")
    trainer.save()
    print(f"[saved] {w01 / 'ckpt.pt'} ({trainer.model.n_params()} parameters)")


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    main(sys.argv[1])
