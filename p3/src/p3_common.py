"""Shared pieces of P3: paths, the CIFAR-10 training images, and the pixel metrics.

Only the five training batches are ever opened. The archive's test_batch is not
extracted (src/p3_fetch.py) and no function here takes a path to it.

Images are uint8, RGB channel order, shape (N, 32, 32, 3), values 0..255. Every metric
is computed on the 0..255 scale after casting to float64, so a float output from a
library is first multiplied by 255 and never rounded unless the variant says so.
"""

import json
import os
import pickle
from pathlib import Path

import numpy as np

P3 = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("P3_DATA", P3 / "data"))
BATCHES = DATA / "cifar-10-batches-py"
RESULTS = P3 / "results"
DOCS = P3 / "docs"
INDEX = P3 / "index" / "cifar10_p3.json"
CONFIG = json.load(open(P3 / "config.json"))
TRAIN_FILES = [f"data_batch_{i}" for i in range(1, 6)]
METRICS = ("mae", "rmse", "maxabs", "psnr", "changed_pct")


def load_train():
    """All 50000 training images (N, 32, 32, 3) uint8 RGB and their labels."""
    xs, ys = [], []
    for name in TRAIN_FILES:
        with open(BATCHES / name, "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs.append(d[b"data"])
        ys.append(np.asarray(d[b"labels"]))
    x = np.concatenate(xs).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(x), np.concatenate(ys)


def load_sample(smoke=False):
    """The fixed sample: its images and its indices into the training set."""
    index = json.load(open(INDEX))
    idx = np.asarray(index["smoke" if smoke else "full"])
    x, _ = load_train()
    return x[idx], idx


def metrics(a, b, tol=0.0):
    """Per-image metrics between two image stacks on the 0..255 scale.

    changed_pct is the share of the 3072 channel values whose difference exceeds tol
    (0 for uint8 against uint8; 1e-6 when one side is a float image). PSNR uses a peak
    of 255 and is inf where the two images are identical.
    """
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    d = d.reshape(len(d), -1)
    ad = np.abs(d)
    rmse = np.sqrt((d * d).mean(1))
    with np.errstate(divide="ignore"):
        psnr = 20 * np.log10(255.0 / rmse)
    return {
        "mae": ad.mean(1),
        "rmse": rmse,
        "maxabs": ad.max(1),
        "psnr": psnr,
        "changed_pct": 100.0 * (ad > tol).mean(1),
    }


class Rows:
    """Collects per-image rows and writes them as one gzip-compressed CSV."""

    COLS = ("perturbation", "setting", "strength", "a", "b", "idx", *METRICS)

    def __init__(self):
        self.parts = []

    def add(self, pert, setting, strength, a, b, idx, m):
        for i, k in enumerate(idx):
            self.parts.append(
                f"{pert},{setting},{strength},{a},{b},{k},"
                + ",".join(f"{m[c][i]:.5g}" for c in METRICS)
            )

    def write(self, path):
        import gzip

        with gzip.open(path, "wt", compresslevel=9) as f:
            f.write(",".join(self.COLS) + "\n")
            f.write("\n".join(self.parts) + "\n")
        print("wrote", path, len(self.parts), "rows", flush=True)
