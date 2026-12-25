"""R13, registered run: experiment 26 (R11) on ImageNet-100.

usage: modal run src/r13_modal.py --step check | train | test | report    (run/28_r13_imagenet100.sh)
       SMOKE=1 python -I src/r13_train.py smoke     the same on random images, locally

Rules: experiments/28-r13-imagenet100.md. Data, storage, training and the TrivialAugmentWide arms
are those of src/r13_imagenet100.py (step 1), with the learning rate step 1 chose. Seeds, test
changes, tools, measure and contrasts are those of experiment 26 (src/r11_train.py, which reuses
src/r9_train.py and src/r8_train.py). Training uses all official train images of the 100 classes;
the official validation images (the test images) are decoded once, by `test`.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_train as t
import r9_train as w
import r13_imagenet100 as r

from paths import RESULTS, ROOT

h, a = r.h, r.a
LR = 0.01  # chosen in step 1 (lr.json: 93.62 at 0.01, 92.42 at 0.02, 90.52 at 0.04)
t.CKPT = ROOT / "ckpt" / ("r13_train_smoke" if h.SMOKE else "r13_train")
t.OUT = RESULTS / f"r13_test{'_smoke' if h.SMOKE else ''}.npz"


def fit(arm, seed):
    """One registered network: arm of r8_train.ARMS, seed of r8_train.SEEDS."""
    import torch

    assert arm in t.ARMS and seed in t.SEEDS
    f = t.CKPT / f"{arm}_s{seed}.pt"
    if f.exists():
        return
    x = r.Jpeg("train")
    y = torch.from_numpy(x.y).long().cuda()
    print(f"{arm} seed {seed}: {len(x)} training images, lr {LR}", flush=True)
    t.CKPT.mkdir(parents=True, exist_ok=True)
    h.LR = LR
    # the same operations, in the same order, in every arm of a seed
    g2 = torch.Generator("cuda").manual_seed(1000 + seed)
    ta = arm if arm == "none" else f"ta_{arm}"
    h.fit(x, y, seed, lambda x, j, g: a.batch(x, j, g, g2, ta), f)


def read_test():
    """The official validation images of the 100 classes: decoded here for the first time.

    They go through the storage of the training images (central square, 448 px, JPEG quality
    95) and the same decoder.
    """
    import torch
    from torchvision.io import ImageReadMode, decode_jpeg

    m = np.load(h.W / "test.npz")
    data = np.load(h.W / "test_data.npy")
    off = m["off"]
    raw = [data[off[i] : off[i + 1]].tobytes() for i in range(len(off) - 1)]
    x = [
        decode_jpeg(
            torch.frombuffer(bytearray(r.square_jpeg(b)), dtype=torch.uint8),
            ImageReadMode.RGB,
        )  # fmt: skip
        for b in raw
    ]
    return torch.stack(x).permute(0, 2, 3, 1).numpy(), m["y"]


w.read_test = read_test


def smoke():
    """Random images through check, train, test and report, on the local GPU."""
    assert h.SMOKE
    import io

    from PIL import Image

    if not (h.W / "train.npz").exists():
        r.smoke()  # also makes the stored training images of step 1
    if not (h.W / "test.npz").exists():
        rng = np.random.default_rng(2)
        y = np.repeat(np.arange(100), 2)
        x = rng.integers(0, 256, (len(y), 30, 40, 3), np.uint8).repeat(16, 1).repeat(16, 2)  # fmt: skip
        blobs = []
        for im in x:
            buf = io.BytesIO()
            Image.fromarray(im).save(buf, "JPEG", quality=90)
            blobs.append(buf.getvalue())
        data, off = r.pack(blobs)
        np.save(h.W / "test_data.npy", data)
        np.savez(h.W / "test.npz", off=off, y=y, name=np.arange(len(y)).astype(str))
    t.check()
    for seed in t.SEEDS:
        for arm in t.ARMS:
            fit(arm, seed)
    w.test()
    t.report()


if __name__ == "__main__":
    {"smoke": smoke, "report": t.report}[sys.argv[1]]()
