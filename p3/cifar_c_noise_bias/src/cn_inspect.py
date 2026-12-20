"""Structure of the downloaded files: shapes, dtypes, labels. No pixel statistic is computed.

usage: python -I src/cn_inspect.py     writes results/structure.json

Allowed before the pre-registration is pushed: it reads .npy headers, the labels and the
CIFAR-10 test labels, and nothing about pixel values beyond the array shapes.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cn_common import C10C, RESULTS, SEVERITIES, N, load_test, severity_block  # noqa: E402

HEADER_READERS = {
    (1, 0): np.lib.format.read_array_header_1_0,
    (2, 0): np.lib.format.read_array_header_2_0,
}


def header(path):
    """Shape, order and dtype from the .npy header, with numpy's public reader for its version."""
    with open(path, "rb") as f:
        version = tuple(np.lib.format.read_magic(f))
        if version not in HEADER_READERS:
            sys.exit(f"{path.name}: unsupported .npy format version {version}: stop")
        shape, fortran, dtype = HEADER_READERS[version](f)
    return {"npy_version": list(version), "shape": list(shape), "fortran_order": fortran,
            "dtype": str(dtype), "bytes": path.stat().st_size}  # fmt: skip


def main():
    out = {name: header(C10C / f"{name}.npy") for name in ("gaussian_noise", "labels")}
    x, y = load_test()
    out["cifar10_test"] = {"shape": list(x.shape), "dtype": str(x.dtype),
                           "labels": len(y), "per_class": np.bincount(y).tolist()}  # fmt: skip
    lab = np.load(C10C / "labels.npy")
    out["labels_per_severity_equal_test_labels"] = {
        str(s): bool(np.array_equal(severity_block(lab, s).astype(np.int64), y))
        for s in SEVERITIES
    }
    out["labels_blocks_identical"] = bool(
        all(
            np.array_equal(severity_block(lab, 1), severity_block(lab, s))
            for s in SEVERITIES
        )
    )
    out["rows_expected"] = len(SEVERITIES) * N
    RESULTS.mkdir(exist_ok=True)
    json.dump(out, open(RESULTS / "structure.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
