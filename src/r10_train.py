"""R10, registered run: experiment 24 (R9, Imagewoof) with a second architecture, DINOv2 ViT-S/14.

usage: python -I src/r10_train.py check | train | test | report      (SMOKE=1: random data)

Rules: experiments/25-r10-dinov2.md. Everything is src/r9_train.py (data, arms, seeds, training
rotations, test changes, contrasts), with the network and fine-tuning recipe of
src/r10_headroom.py and the learning rate chosen there on Flowers102 (1e-5).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_headroom as h
import r8_train as t
import r9_headroom  # noqa: F401  (switches r8_headroom to Imagewoof)
import r9_train as w
import r10_headroom  # noqa: F401  (DINOv2 and its recipe)
from r7_train import Table

from paths import RESULTS, ROOT

h.W = h.D / ("smoke" if h.SMOKE else "r10")  # links to the arrays of src/r9_headroom.py
h.LR = 1e-5
t.CKPT = ROOT / "ckpt" / ("r10_train_smoke" if h.SMOKE else "r10_train")
t.OUT = RESULTS / f"r10_test{'_smoke' if h.SMOKE else ''}.npz"

# Step 1, Imagewoof val: damage of nearest minus damage of the reference at 15 degrees.
EXCESS_VAL = 3.56
PREDICTED = (1.8, 4.3)  # 0.5 to 1.2 times EXCESS_VAL


def report():
    import numpy as np

    t.report()
    d = np.load(t.OUT)
    d = {k: d[k] for k in d.files}
    tab = Table(d, "right")
    print("\nREGISTERED PREDICTION, points of accuracy")
    n = tab.stat(tab.inflation("nearest", v=15))
    lo, hi = PREDICTED
    inside = lo <= n["mean"] <= hi
    print(f"  P  N predicted in [{lo}, {hi}] from step 1; observed {n['mean']:+.2f}: {'INSIDE' if inside else 'OUTSIDE'}")  # fmt: skip
    print("\nSECONDARY, inflation against excess damage on the test images")
    for v in t.ROTATIONS:
        for arm in ("nearest", "bilinear"):
            ex = tab.acc("none", "reference", v=v) - tab.acc("none", arm, v=v)
            tab.line(f"rotation +-{v}: excess damage {arm}", ex)
            tab.line(f"rotation +-{v}: inflation {arm} - excess damage", tab.inflation(arm, v=v) - ex)  # fmt: skip


if __name__ == "__main__":
    steps = {"check": t.check, "train": w.train, "test": w.test, "report": report}
    steps[sys.argv[1]]()
