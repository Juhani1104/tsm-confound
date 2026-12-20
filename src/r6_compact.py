"""Write the published file of the R6 test scores: results/confirmatory/r6_test_compact.npz.

usage: python -I src/r6_compact.py write r6_test.npz   from the output of src/r6_train.py test
       python -I src/r6_compact.py report              every accuracy contrast, from the small file

The output of src/r6_train.py (25 MB) is too large for git. The small file keeps, for every
shift:
- right|...  whether each network is correct on each clip (seed, arm, clip);
- prob|...   the probability of the correct word, summed over the clips of each speaker
             (seed, arm, speaker). The intervals resample speakers, so these sums are enough.
Axes: seeds 10-14; arms none, librosa2048, librosa512, resample; speakers in sorted order.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r6_train as r6

from paths import RESULTS

OUT = RESULTS / "confirmatory" / "r6_test_compact.npz"


def write(source):
    d = np.load(source)
    speakers, inv = np.unique(d["speaker"], return_inverse=True)
    res = {"y": d["y"].astype(np.uint8), "speaker": d["speaker"]}
    for k in d.files:
        if k.startswith("right|"):
            res[k] = d[k]
        elif k.startswith("prob|"):
            p = d[k].astype(np.float64)
            s = np.zeros((*p.shape[:2], len(speakers)))
            np.add.at(s, (slice(None), slice(None), inv), p)
            res[k] = s.astype(np.float32)
    np.savez_compressed(OUT, **res)
    print(f"{OUT.name}: {OUT.stat().st_size / 1e6:.1f} MB")


def report():
    d = np.load(OUT)
    d = {k: d[k] for k in d.files}
    n = np.unique(d["speaker"], return_counts=True)[1]
    acc, prob = r6.Table(d, "right"), {k: v.sum(2) / n.sum() for k, v in d.items() if k[:4] == "prob"}  # fmt: skip
    print("accuracy, points (arm: clean, then mean of +-100 cents per tool)")
    for arm in r6.ARMS:
        v = [acc.acc(arm, "clean", 0).mean()] + [acc.acc(arm, t, 100).mean() for t in r6.h.TOOLS]  # fmt: skip
        print(f"  {arm:12s}", np.round(v, 2))
    acc.line("B  inflation librosa2048", acc.inflation("librosa2048"))
    acc.line(
        "F  inflation librosa2048 - librosa512",
        acc.inflation("librosa2048") - acc.inflation("librosa512"),
    )

    def gain(arm, tool):
        a = r6.ARMS.index(arm)
        m = (prob[f"prob|{tool}|+100"] + prob[f"prob|{tool}|-100"]) / 2
        return 100 * (m[:, a] - m[:, 0]).mean()

    b, c = (gain(a, a) - gain(a, "resample") for a in ("librosa2048", "librosa512"))
    print(f"probability of the correct word: B {b:+.2f}, F {b - c:+.2f}")


if __name__ == "__main__":
    write(sys.argv[2]) if sys.argv[1] == "write" else report()
