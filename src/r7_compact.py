"""Write the published file of the R7 test scores: results/confirmatory/r7_test_compact.npz.

usage: python -I src/r7_compact.py write results/r7_test.npz   from the output of src/r7_train.py test
       python -I src/r7_compact.py report                      the registered report, from the small file

The output of src/r7_train.py (16 MB) is too large for git. The small file keeps, for every
change and tool, whether each network is correct on each image (seed, arm, image), as in the
original. Axes: seeds 10-14; arms none, nearest, bilinear, reference; test images in sorted
file order. The primary measure is accuracy, so the report from this file is identical to the
accuracy part of results/confirmatory/summary_r7_test.txt. The probabilities of the correct
class (a secondary sensitivity check) are only in that summary.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r7_train as r7

from paths import RESULTS

OUT = RESULTS / "confirmatory" / "r7_test_compact.npz"


def write(source):
    d = np.load(source)
    res = {"y": d["y"].astype(np.uint8)}
    for k in d.files:
        if k.startswith("right|"):
            res[k] = d[k]
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, **res)
    print(f"{OUT.name}: {OUT.stat().st_size / 1e6:.1f} MB")


def report():
    r7.OUT = OUT
    try:
        r7.report()
    except KeyError:  # the probability part needs the full file
        print("\n(probability contrasts: see results/confirmatory/summary_r7_test.txt)")


if __name__ == "__main__":
    write(sys.argv[2]) if sys.argv[1] == "write" else report()
