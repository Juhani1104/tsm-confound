"""R10, step 1: the R8 questions with a second pretrained architecture, a vision transformer.

usage: python -I src/r10_headroom.py lr | train | measure      (SMOKE=1: random data)

Exploratory design calibration. R8 and R9 used one model (ResNet-50). Here everything is as in
src/r8_headroom.py (Flowers102, the same 448 px arrays and splits, 224 px input, disc mask, the
same changes and the same decision rule), except the network:

- DINOv2 ViT-S/14 (facebookresearch/dinov2 at commit 7764ea0f912e53c92e82eb78a2a1631e92725fc8,
  zip sha256 04276715cddb29d45d05bff3a6fc132224dc27749b279ac98ad2ce4620e20d48, unpacked in
  ext/dinov2; weights dinov2_vits14_pretrain.pth, sha256
  b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9). Self-supervised on
  LVD-142M with crops, flips, colour jitter, grayscale, blur and solarization: no rotation.
  The torchvision transformers (ViT, Swin) and ConvNeXt were trained with RandAugment or
  TrivialAugment, whose rotations would already expose them to the interpolations tested here.
- A linear layer on the class token; all layers fine-tuned. R8's data pipeline (batch 32, 30
  epochs, label smoothing 0.1, crops, flips, light colour changes), but the usual recipe for
  vision transformers: AdamW (weight decay 0.05), learning rate 1e-3 for the linear layer and
  LR for the transformer, one epoch of linear warm-up, then cosine; gradients clipped at norm 1.
- LR: 1e-5, 3e-5 or 1e-4, whichever gives the highest clean accuracy on val for a network
  without rotation, seed 0 (`lr`, ties: the smaller). Only clean accuracy is looked at.

First attempt, 2026-12-24, reported here: R8's recipe unchanged (SGD, learning rate 0.001, 0.003
or 0.01). Clean val accuracy was 39.0, 35.7 and 23.8: fine-tuning destroyed the features (the
frozen network with a logistic-regression probe gets 99.3). Its damage table
(results/summary_r10_headroom_sgd_failed.txt, no damage anywhere) says nothing about rotation and
was not used for any choice below.

The arrays are those of src/r8_headroom.py prepare (data/flowers102/v1), linked from
data/flowers102/r10 so that this step writes its own decision.json.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_headroom as h

from paths import EXT, RESULTS, ROOT

DINO = EXT / "dinov2"
WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth"
LRS = (1e-5, 3e-5, 1e-4)
HEAD_LR = 1e-3

h.W = h.D / ("smoke" if h.SMOKE else "r10")
h.CKPT = ROOT / "ckpt" / ("r10_smoke" if h.SMOKE else "r10_headroom")
h.OUT = RESULTS / f"r10_headroom{'_smoke' if h.SMOKE else ''}.npz"
if (h.W / "lr.json").exists():
    h.LR = json.load(open(h.W / "lr.json"))["lr"]


def network():
    import torch
    from torch import nn

    sys.path.insert(0, str(DINO))
    warnings.filterwarnings("ignore", message="xFormers is not available")
    from dinov2.hub.backbones import dinov2_vits14

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = dinov2_vits14(pretrained=False)
            self.body.load_state_dict(torch.load(WEIGHTS, weights_only=True))
            self.head = nn.Linear(384, h.CLASSES)
            g = torch.arange(h.SMALL) + 0.5 - h.SMALL / 2
            self.register_buffer("disc", ((g[:, None] ** 2 + g[None] ** 2) <= h.RADIUS**2).float())  # fmt: skip
            self.register_buffer("mean", torch.tensor(h.MEAN, dtype=torch.float32)[:, None, None])  # fmt: skip
            self.register_buffer("std", torch.tensor(h.STD, dtype=torch.float32)[:, None, None])  # fmt: skip

        def forward(self, x):
            """x: (n, 3, 224, 224) on the 0..255 scale."""
            return self.head(self.body((x.float() - self.mean) / self.std * self.disc))

    return Net().cuda().to(memory_format=torch.channels_last)


h.network = network


def fit(x, y, seed, make_batch, f):
    """Fine-tune one network and save it to f, as h.fit but with the transformer recipe above."""
    import math
    import time

    import torch
    from torch.nn import functional as F

    torch.manual_seed(seed)
    g = torch.Generator("cuda").manual_seed(seed)
    net = network()
    groups = [
        {"params": list(net.body.parameters()), "lr": h.LR},
        {"params": list(net.head.parameters()), "lr": HEAD_LR},
    ]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    steps = len(x) // h.BATCH
    total_steps, warm = h.EPOCHS * steps, steps

    def factor(i):
        return (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / (total_steps - warm)))  # fmt: skip

    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.time()
    for ep in range(h.EPOCHS):
        net.train()
        order = torch.randperm(len(x), device="cuda", generator=g)
        total = torch.zeros((), device="cuda")
        for i in range(steps):
            j = order[i * h.BATCH : (i + 1) * h.BATCH]
            xb = make_batch(x, j, g).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda"):
                loss = F.cross_entropy(net(xb), y[j], label_smoothing=0.1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.detach()
        if ep in (0, 4, h.EPOCHS - 1):
            print(f"{f.stem} epoch {ep + 1}/{h.EPOCHS} loss {float(total) / steps:.3f}  {time.time() - t0:.0f} s", flush=True)  # fmt: skip
    assert np.isfinite(float(total))
    tmp = f.with_suffix(".tmp")
    torch.save(net.state_dict(), tmp)
    tmp.rename(f)


h.fit = fit


def lr():
    """Pick the learning rate from clean val accuracy alone (seed 0, no rotation)."""
    import torch

    d = np.load(h.W / "train.npz")
    x = torch.from_numpy(d["x"]).cuda()
    y = torch.from_numpy(d["y"]).long().cuda()
    v = np.load(h.W / "val.npz")
    small = h.shrink(v["x"])
    acc = {}
    for rate in LRS:
        h.LR = rate
        f = h.CKPT / f"lr{rate}_s0.pt"
        h.CKPT.mkdir(parents=True, exist_ok=True)
        if not f.exists():
            h.fit(x, y, 0, lambda x, j, g: h.crops(x[j], g), f)
        acc[rate] = float(100 * h.predict(h.load([f]), small, v["y"])[0].mean())
        print(f"lr {rate}: clean val accuracy {acc[rate]:.2f}", flush=True)
    best = max(LRS, key=lambda r: (acc[r], -r))
    json.dump({"lr": best, "acc": acc}, open(h.W / "lr.json", "w"))
    print(f"learning rate {best}")


if __name__ == "__main__":
    {"lr": lr, "train": h.train, "measure": h.measure}[sys.argv[1]]()
