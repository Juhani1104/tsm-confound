"""Experiment 31: the registered report, from the six score files of the registered run.

usage: python -I src/r16_report.py > results/summary_r16_test.txt
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r16_analysis as A

from paths import RESULTS

DATASETS = ("food101", "dtd", "caltech256")
NETS = ("resnet50", "dinov2")
# from stage 2 (experiments/31-grid.md), fixed before the test images were decoded
MATCHED = [
    ("food101", "lowres", 0.5, "nearest", "reference"),
    ("food101", "lowres", 0.5, "bilinear", "reference"),
    ("food101", "lowres", 0.375, "nearest", "reference"),
    ("food101", "lowres", 0.25, "nearest", "bilinear"),
    ("dtd", "rotate", 5, "bilinear", "reference"),
    ("dtd", "lowres", 0.5, "bilinear", "reference"),
    ("dtd", "lowres", 0.375, "nearest", "bilinear"),
    ("dtd", "lowres", 0.25, "nearest", "reference"),
    ("caltech256", "rotate", 5, "bilinear", "reference"),
    ("caltech256", "rotate", 30, "bilinear", "reference"),
    ("caltech256", "lowres", 0.5, "nearest", "bilinear"),
    ("caltech256", "lowres", 0.5, "nearest", "reference"),
    ("caltech256", "lowres", 0.5, "bilinear", "reference"),
    ("caltech256", "lowres", 0.375, "bilinear", "reference"),
    ("caltech256", "lowres", 0.25, "nearest", "reference"),
    ("caltech256", "lowres", 0.25, "bilinear", "reference"),
]


def main():
    scores = {}
    for d in DATASETS:
        for n in NETS:
            scores |= dict(np.load(RESULTS / f"r16_test_{d}_{n}.npz"))
    A.report(scores, DATASETS, NETS, 5, MATCHED)


if __name__ == "__main__":
    main()
