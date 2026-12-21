"""R9, step 1: the R8 questions on Imagewoof, where real rotation matters.

usage: python -I src/r9_headroom.py prepare | train | measure      (SMOKE=1: random data)

Exploratory design calibration, written while experiment 23 (R8) waits for registration.
Step 1 of R8 showed that Flowers102 cannot test the reference side: real rotation costs those
networks at most 1 point. Imagewoof (10 dog breeds, full size) is photographed upright.

Everything is as in src/r8_headroom.py (pretrained ResNet-50 V1, 448 px storage, 224 px input,
disc mask, the same changes and the same decision rule), except the data:
- Imagewoof full size (imagewoof2.tgz, md5 9aafe18bcdb1632c4249a76c458465ba, 1,343,715,595
  bytes). fastai lists md5 2cc1c1e36e20cb6fd24ffb978edcb487 for the same size; our download
  matches the server's multipart ETag (1c73e9aeef9bd7be3e4160ab7ae593d6-161, last modified
  2021-02-06), so the file was replaced after fastai recorded its md5.
  Training images come from ImageNet's training set, which the V1 weights saw; the official
  val folder comes from ImageNet's validation set. It is counted and never decoded here.
- The official train folder is split 80/20 per class (seed 20261221) into training and
  validation; step 1 fine-tunes on the 80% and measures on the 20%.
- Training images stay in host memory (they do not fit on the GPU with the network).
"""

import sys
import tarfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_headroom as h

from paths import DATA, RESULTS, ROOT

h.CLASSES = 10
h.D = DATA / "imagewoof"
h.W = h.D / ("smoke" if h.SMOKE else "v1")
h.CKPT = ROOT / "ckpt" / ("r9_smoke" if h.SMOKE else "r9_headroom")
h.OUT = RESULTS / f"r9_headroom{'_smoke' if h.SMOKE else ''}.npz"


def prepare():
    h.W.mkdir(parents=True, exist_ok=True)
    if h.SMOKE:
        rng = np.random.default_rng(1)
        for name, n in (("train", 200), ("val", 100)):
            x = rng.integers(0, 256, (n, 28, 28, 3), np.uint8).repeat(16, 1).repeat(16, 2)  # fmt: skip
            y = np.arange(n) % 10
            x[..., 0] = (y * 25)[:, None, None]
            np.savez(h.W / f"{name}.npz", x=x, y=y)
        return
    files, test = {}, 0
    with tarfile.open(h.D / "imagewoof2.tgz", "r|gz") as tar:
        for m in tar:
            if not m.isfile() or not m.name.endswith(".JPEG"):
                continue
            _, part, cls, name = m.name.split("/")
            if part == "val":
                test += 1
            else:
                files[cls, name] = tar.extractfile(m).read()
    classes = sorted({c for c, _ in files})
    assert len(classes) == 10
    print(f"{len(files)} training files, {test} test files left undecoded", flush=True)
    rng = np.random.default_rng(20261221)
    split = {"train": [], "val": []}
    for c in classes:
        k = sorted(k for k in files if k[0] == c)
        p = rng.permutation(len(k))
        cut = round(0.2 * len(k))
        split["val"] += [k[i] for i in sorted(p[:cut])]
        split["train"] += [k[i] for i in sorted(p[cut:])]
    with Pool(8) as pool:
        for name, keys in split.items():
            x = np.stack(pool.map(h._decode, [files.pop(k) for k in keys], 16))
            y = np.array([classes.index(c) for c, _ in keys])
            np.savez(h.W / f"{name}.npz", x=x, y=y, name=np.array([n for _, n in keys]))
            print(name, x.shape, np.bincount(y), flush=True)


def train():
    import torch

    d = np.load(h.W / "train.npz")
    x = torch.from_numpy(d["x"]).pin_memory()
    y = torch.from_numpy(d["y"]).long().cuda()
    h.CKPT.mkdir(parents=True, exist_ok=True)
    for seed in h.SEEDS:
        f = h.CKPT / f"none_s{seed}.pt"
        if not f.exists():
            h.fit(x, y, seed, lambda x, j, g: h.crops(x[j.cpu()].cuda(non_blocking=True), g), f)  # fmt: skip


if __name__ == "__main__":
    {"prepare": prepare, "train": train, "measure": h.measure}[sys.argv[1]]()
