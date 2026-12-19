"""Paths, configuration and data loaders shared by the cifar_c_noise_bias scripts."""

import json
import pathlib
import pickle

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent  # p3/cifar_c_noise_bias
REPO = HERE.parent.parent
CONFIG = json.load(open(HERE / "config.json"))
DATA = HERE / "data"
DL = DATA / "dl"
C10C = DATA / "CIFAR-10-C"
C10 = DATA / "cifar-10-batches-py"
OFFICIAL = DATA / "official" / "robustness"
RESULTS = HERE / "results"
DOCS = HERE / "docs"
FETCH_RECORD = DATA / "fetch_record.json"
N = CONFIG["n_images"]
SEVERITIES = CONFIG["severities"]
SIGMA = dict(zip(SEVERITIES, CONFIG["severity_sigma_0_1_scale"]))


def load_test():
    """CIFAR-10 test images as uint8 (10000, 32, 32, 3) RGB, and labels (10000,) int64.

    The pickled rows are 3072 values: 1024 red, 1024 green, 1024 blue, each row-major.
    torchvision's CIFAR10 reads the same file the same way (reshape (-1, 3, 32, 32),
    transpose to HWC), so test_data.data[i] in make_cifar_c.py is x[i] here.
    """
    with open(C10 / "test_batch", "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
    return x.transpose(0, 2, 3, 1).copy(), np.asarray(d[b"labels"], dtype=np.int64)


def load_c10c(name="gaussian_noise", mmap=True):
    """An array of CIFAR-10-C as stored: (50000, 32, 32, 3) uint8 for a corruption."""
    return np.load(C10C / f"{name}.npy", mmap_mode="r" if mmap else None)


def severity_block(arr, s):
    """Rows of severity s (1..5): make_cifar_c.py loops severity outside, images inside."""
    return arr[(s - 1) * N : s * N]
