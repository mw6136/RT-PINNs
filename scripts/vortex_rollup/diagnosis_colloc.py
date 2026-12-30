"""Collocation points late in the training of the first window of the marching solver nl05_chain_w20.

    python scripts/vortex_rollup/diagnosis_colloc.py OUT.npz

OUT.npz holds the last draw of the training (ckpt.pt), the draws of epochs 1200, 1240, ..., 1480 repeated with the final
network in place of the network of that epoch, and Y_h of the final network at every point. diagnosis_measures.py
reads results/figures/cache/vortex_rollup_diag/scratch/colloc_w00.npz.
"""
import os
import sys
import tempfile

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ROOT = os.environ.get("RTPINN_DATA") or CODE  # the folder that holds results/
sys.path.insert(0, CODE)
from rtpinn.config import RunCfg  # noqa: E402
from rtpinn.train import Trainer  # noqa: E402

W00 = os.path.join(ROOT, "results", "growth", "nl05_chain_w20", "w00")
EPOCHS = tuple(range(1200, 1500, 40))  # last resampling epochs of the training


def main():
    out = sys.argv[1]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    cfg = RunCfg.load(os.path.join(W00, "config.json"))
    cfg.train.threads = 1
    with tempfile.TemporaryDirectory() as scratch:  # the Trainer creates a run folder, which stays empty here
        tr = Trainer(cfg, run_dir=scratch, device="cpu", verbose=False)
    torch.set_num_threads(1)
    state = torch.load(os.path.join(W00, "model_final.pt"), map_location="cpu", weights_only=True)
    tr.model.load_state_dict(state)
    tr.model.eval()
    ck = torch.load(os.path.join(W00, "ckpt.pt"), map_location="cpu", weights_only=False)
    X_ck = ck["X_pde"].detach().double().numpy()
    print(f"ckpt epoch {ck['epoch']}, X_pde {X_ck.shape}, band_net {ck.get('band_net')}", flush=True)
    draws = []
    for e in EPOCHS:
        X = tr._draw_pde(e)
        draws.append(X.detach().double().numpy())
        print(f"redraw epoch {e}: {X.shape[0]} points, band_net {tr.band_net:.3f}", flush=True)
    allX = np.concatenate([X_ck] + draws, 0)
    with torch.no_grad():
        Yn = torch.cat([tr.model.mass_fraction(torch.tensor(allX[i:i + 16384])) for i in range(0, len(allX), 16384)])
    Yn = Yn[:, 0].double().numpy()
    n0 = X_ck.shape[0]
    np.savez_compressed(out, X_ckpt=X_ck, Y_ckpt=Yn[:n0], epochs=np.array(EPOCHS), X_redraw=np.stack(draws),
                        Y_redraw=Yn[n0:].reshape(len(EPOCHS), -1))
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
