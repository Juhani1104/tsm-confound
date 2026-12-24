"""R11, registered run: experiment 24 (R9) with torchvision's TrivialAugmentWide in place of rotation.

usage: python -I src/r11_train.py check | train | test | report      (SMOKE=1: random data)

Rules: experiments/26-r11-trivialaugment.md. Everything is src/r9_train.py (data, seeds, test
changes, contrasts), with the training images of src/r11_headroom.py: one TrivialAugmentWide
operation per image, the arms differing only in how the five geometric operations are
interpolated. The arms keep the names of experiment 24, so that its report applies unchanged:
none (no TrivialAugmentWide), nearest (torchvision's default), bilinear, reference.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_headroom as h
import r8_train as t
import r9_headroom  # noqa: F401  (switches r8_headroom to Imagewoof)
import r9_train as w
import r11_headroom as a

from paths import RESULTS, ROOT

t.CKPT = ROOT / "ckpt" / ("r11_train_smoke" if h.SMOKE else "r11_train")
t.OUT = RESULTS / f"r11_test{'_smoke' if h.SMOKE else ''}.npz"


def train():
    import torch

    parts = [h.W / f"{k}.npz" for k in ("train", "val")]
    x = w.Host(torch.from_numpy(w.stream(parts)))
    y = torch.from_numpy(np.concatenate([np.load(f)["y"] for f in parts])).long().cuda()
    print(f"{len(x)} training images", flush=True)
    t.CKPT.mkdir(parents=True, exist_ok=True)
    for seed in t.SEEDS:
        for arm in t.ARMS:
            f = t.CKPT / f"{arm}_s{seed}.pt"
            if f.exists():
                continue
            # the same operations, in the same order, in every arm of a seed
            g2 = torch.Generator("cuda").manual_seed(1000 + seed)
            ta = arm if arm == "none" else f"ta_{arm}"
            h.fit(x, y, seed, lambda x, j, g, ta=ta, g2=g2: a.batch(x, j, g, g2, ta), f)


if __name__ == "__main__":
    steps = {"check": t.check, "train": train, "test": w.test, "report": t.report}
    steps[sys.argv[1]]()
