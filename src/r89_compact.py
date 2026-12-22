"""Write the published files of the R8 and R9 test scores: results/confirmatory/r{8,9}_test_compact.npz.

usage: python -I src/r89_compact.py write r8 results/r8_test.npz   from the output of src/r8_train.py test
       python -I src/r89_compact.py write r9 results/r9_test.npz   from the output of src/r9_train.py test
       python -I src/r89_compact.py report r8 | r9                 the registered report, from the small file

The outputs of the test runs (25 and 16 MB) are too large for git. The small files keep, for
every change and tool, whether each network is correct on each image (seed, arm, image), as in
the originals. Axes: seeds 10-14; arms none, nearest, bilinear, reference; test images in the
order of the official split (R8: Flowers102 test ids; R9: Imagewoof val files, sorted). The
primary measure is accuracy, so the report from these files is identical to the accuracy part
of results/confirmatory/summary_r{8,9}_test.txt. The probabilities of the correct class (a
secondary sensitivity check) are only in those summaries.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r8_train as t

from paths import RESULTS


def out(name):
    return RESULTS / "confirmatory" / f"{name}_test_compact.npz"


def write(name, source):
    d = np.load(source)
    res = {"y": d["y"].astype(np.uint8)}
    for k in d.files:
        if k.startswith("right|"):
            res[k] = d[k]
    f = out(name)
    f.parent.mkdir(exist_ok=True)
    np.savez_compressed(f, **res)
    print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


def report(name):
    t.OUT = out(name)
    try:
        t.report()
    except KeyError:  # the probability part needs the full file
        print(
            f"\n(probability contrasts: see results/confirmatory/summary_{name}_test.txt)"
        )


if __name__ == "__main__":
    write(sys.argv[2], sys.argv[3]) if sys.argv[1] == "write" else report(sys.argv[2])
