"""Exploratory, planned after R14's registered result (28 December 2026), not registered.

Question: in R14 the held-out implementations picked the arm trained with the reference. They
share antialiasing with it, so they may have picked it only because it resembles the truth.
Do they still pick the better arm when the reference arm is not a candidate?

Plan, written and committed before computing anything below:
- Data: R14's test scores (results/confirmatory/r14_test_compact.npz) and step 1's val scores
  (results/r14_headroom.npz).
- Candidates: the arms trained with the two training tools only, ta_nearest and ta_bilinear
  for rotation (5, 15, 30 degrees), ds_nearest and ds_bilinear for lower resolution (0.75, 0.5,
  0.375, 0.25). Seven settings.
- Tests: nearest and bilinear (the training tools: each is one candidate's own tool) and the
  two held-out implementations (bicubic and spline; antialias and area).
- As in R14: each test picks the candidate with the higher accuracy (mean of seeds) on the even
  positions, a tie going to the nearest arm. On the odd positions, under the reference, the
  regret is the accuracy of the better candidate there minus that of the picked one, per seed
  and image, with R14's intervals (bootstrap over images, t over seeds).
- Reported: every setting, every test's pick and regret, how much the two candidates differ
  under the reference, and each test's mean regret over the seven settings, for the test and
  the val images separately.
- Reading: the held-out implementations still help if their mean regret on the test images is
  lower than that of nearest and of bilinear. This is a description, with no threshold and
  no test.

usage: python -I src/r14_noref.py > results/summary_r14_noref.txt
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r14_headroom as a

from paths import RESULTS

SETTINGS = [("rotate", v) for v in a.ROTATIONS] + [("lowres", v) for v in a.FACTORS]
PAIR = {
    "rotate": ("ta_nearest", "ta_bilinear"),
    "lowres": ("ds_nearest", "ds_bilinear"),
}


def run(label, path):
    an = a.Analysis(dict(np.load(path)))
    pick_half, judge_half = an.half
    tests = ("nearest", "bilinear", "held-out 1", "held-out 2")
    regrets = {t: [] for t in tests}
    print(
        f"\n{label}: {len(an.d['y'])} images, {an.d['right|clean'].shape[0]} seeds; points"
    )
    for op, v in SETTINGS:
        cands = PAIR[op]
        tools = ("nearest", "bilinear") + a.HELD[op]
        ref = {c: an.acc(c, op, v, "reference")[:, judge_half] for c in cands}
        best = max(cands, key=lambda c: ref[c].mean())
        print(f" {op} {v}: better under the reference on the judging half: {best}")
        an.line(
            f"{cands[1]} - {cands[0]}, reference, judging half",
            ref[cands[1]] - ref[cands[0]],
        )
        for name, t in zip(tests, tools):
            acc = [an.acc(c, op, v, t)[:, pick_half].mean() for c in cands]
            pick = cands[int(np.argmax(acc))]
            r = an.line(f"pick with {t:9s} -> {pick:11s} regret", ref[best] - ref[pick])
            regrets[name].append(r["mean"])
    print(" mean regret over the seven settings")
    for name, t in zip(
        tests, ("nearest", "bilinear", "bicubic / antialias", "spline / area")
    ):
        print(f"  {t:20s} {np.mean(regrets[name]):+.2f}")


if __name__ == "__main__":
    run("TEST (R14 registered run)", RESULTS / "confirmatory" / "r14_test_compact.npz")
    run("VAL (R14 step 1)", RESULTS / "r14_headroom.npz")
