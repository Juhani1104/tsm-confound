"""Write the published files of the R8-R14 test scores: results/confirmatory/r{8,...,14}_test_compact.npz.

usage: python -I src/r89_compact.py write r8 results/r8_test.npz     from the output of src/r8_train.py test
       python -I src/r89_compact.py write r9 results/r9_test.npz     from the output of src/r9_train.py test
       python -I src/r89_compact.py write r10 results/r10_test.npz   from the output of src/r10_train.py test
       python -I src/r89_compact.py write r11 results/r11_test.npz   from the output of src/r11_train.py test
       python -I src/r89_compact.py write r12 results/r12_test.npz   from the output of src/r12_train.py test
       python -I src/r89_compact.py write r13 results/r13_test.npz   from the output of src/r13_train.py test
       python -I src/r89_compact.py write r14 results/r14_test.npz   from the output of src/r14_train.py test
       python -I src/r89_compact.py report r8 | ... | r14             the registered report, from the small file

The outputs of the test runs (25, 16, 15, 16 and 21 MB; R12 5 MB) are too large for git. The small files keep, for
every change and tool, whether each network is correct on each image (seed, arm, image), as in
the originals. Axes: seeds 10-14; arms none, nearest, bilinear, reference; test images in the
order of the official split (R8: Flowers102 test ids; R9-R12: Imagewoof val files, sorted;
R13: ImageNet validation files of the 100 classes, sorted by class and name).
R14 (experiment 29) has seven arms and only accuracies; its file is already small (0.9 MB), and
its report from the small file is the whole of results/confirmatory/summary_r14_test.txt.
The primary measure is accuracy, so the report from these files is identical to the accuracy
parts of results/confirmatory/summary_r{8,9,10,11,12,13}_test.txt (for R10 also the registered
prediction P and the excess damage). The probabilities of the correct class (a secondary
sensitivity check) are only in those summaries.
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
    full = t.report
    if name == "r12":
        import r12_train  # its own report: lower resolutions, not rotations

        full = r12_train.report

    def accuracy():
        try:
            full()
        except KeyError:  # the probability part needs the full file
            print(
                f"\n(probability contrasts: see results/confirmatory/summary_{name}_test.txt)"
            )

    if name == "r14":
        import r14_headroom

        r14_headroom.Analysis(dict(np.load(out(name)))).report()
        return
    if name == "r10":
        import r10_train  # its report calls t.report, then adds P and the excess damage

        t.OUT = out(name)
        t.report = accuracy
        r10_train.report()
    else:
        t.OUT = out(name)
        accuracy()


if __name__ == "__main__":
    write(sys.argv[2], sys.argv[3]) if sys.argv[1] == "write" else report(sys.argv[2])
