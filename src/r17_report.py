"""Experiment 32: the registered report, from the six score files of the registered run.

usage: python -I src/r17_report.py > results/summary_r17_test.txt

The test lists' SHA-256 and sizes come from stage 2's summaries, which read the lists as names
only; `validate` refuses scores made on any other list.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r17_analysis as A

from paths import RESULTS

DATASETS = ("food101", "dtd", "caltech256")
NETS = ("resnet50", "dinov2")


def main(draws=A.DRAWS):
    scores = {}
    for d in DATASETS:
        for n in NETS:
            scores |= dict(np.load(RESULTS / f"r17_test_{d}_{n}.npz"))
    st2 = {d: json.loads((RESULTS / f"summary_r17_stage2_{d}.txt").read_text()) for d in DATASETS}  # fmt: skip
    sha = {d: st2[d]["test_sha256"] for d in DATASETS}
    n_images = {d: st2[d]["n_test"] for d in DATASETS}
    print(A.report(scores, DATASETS, NETS, 5, n_images, sha, draws=draws))


if __name__ == "__main__":
    main()
