"""R10, step 1 on Imagewoof: src/r10_headroom.py (DINOv2 ViT-S/14, transformer recipe) on the data of src/r9_headroom.py.

usage: python -I src/r10w_headroom.py train | measure      (SMOKE=1: random data)

Exploratory design calibration. On Flowers102 the fine-tuned DINOv2 reaches 99% clean accuracy on
val and no change qualifies (nearest at 15 degrees costs 1.18 points, the reference 0.08). This
asks whether that is the model or the easy data: Imagewoof is harder (R9's ResNet-50: 94%).
- Data: the arrays of src/r9_headroom.py prepare (official train folder split 80/20, the val
  folder never decoded), linked from data/imagewoof/r10.
- Learning rate: the one chosen on Flowers102 (1e-5), not chosen again.
- Training images stay in host memory; indexing copies a batch to the GPU.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_headroom as h
import r9_headroom  # noqa: F401  (switches r8_headroom to Imagewoof)
import r10_headroom  # noqa: F401  (DINOv2 and its recipe)

from paths import RESULTS, ROOT

h.W = h.D / ("smoke" if h.SMOKE else "r10")
h.CKPT = ROOT / "ckpt" / ("r10w_smoke" if h.SMOKE else "r10w_headroom")
h.OUT = RESULTS / f"r10w_headroom{'_smoke' if h.SMOKE else ''}.npz"
h.LR = 1e-5


def train():
    import torch

    d = np.load(h.W / "train.npz")
    x = torch.from_numpy(d["x"])
    y = torch.from_numpy(d["y"]).long().cuda()
    h.CKPT.mkdir(parents=True, exist_ok=True)
    for seed in h.SEEDS:
        f = h.CKPT / f"none_s{seed}.pt"
        if not f.exists():
            h.fit(x, y, seed, lambda x, j, g: h.crops(x[j.cpu()].cuda(non_blocking=True), g), f)  # fmt: skip


if __name__ == "__main__":
    {"train": train, "measure": h.measure}[sys.argv[1]]()
