"""Experiment 31, exploratory (planned after the registered result, committed before computing):
does the excess damage of the network trained without augmentation predict the inflation?

usage: python -I src/r16_excess.py > results/summary_r16_excess.txt

By the identity of experiment 31, inflation(a, t) = excess_none(t) - excess_left(a, t). So the
excess damage of `none` predicts the inflation exactly when the arm trained with t repairs t's
extra damage (excess_left near 0). excess_none needs no augmented network: only the network
without augmentation, tested with t and with the truth.

Points: every cell (3 datasets x 2 networks x 2 changes), every tested strength (3), and each
implementation that has an arm trained with it (nearest, bilinear): the inflation of that arm
under the implementation it was trained with. 72 points per truth (reference, orig_box).

Predictors of the inflation:
  P1  excess_none on the even-position test images, mean of the 5 seeds; the inflation is taken
      on the odd-position images, so predictor and target share no image. Primary.
  P2  excess_none of stage 2 (ResNet-50, seed 0, on the calibration split of the training data),
      read from results/summary_r16_stage2_*.txt and used for both networks.

Reported for each truth and predictor:
  - share not repaired: mean excess_left / mean excess_none;
  - the rule "inflation = excess_none": mean absolute error, and the share of points within 1 point;
  - a line through the origin, inflation = b x excess_none, fitted on two datasets and tested on the
    third (leave one dataset out): b per fold and the mean absolute error;
  - Spearman's rank correlation over the points;
  - the same split by change and by network.

Reading, fixed before computing: excess_none predicts the inflation if, under both truths and with
P1, Spearman's correlation is at least 0.8 and the leave-one-dataset-out error is at most 1 point.
Otherwise we report what it does and does not predict. P2 is reported, not read.
Secondary, not read: every arm under every implementation, as the share not repaired.
No intervals: these are descriptions of 72 fixed points from 12 cells.
"""

import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r16_analysis as A
import r16_report as R

from paths import RESULTS

TRAINED = ("nearest", "bilinear")  # implementations that have an arm trained with them


def stage2(name):
    """{(change, strength, tool, truth): excess damage of none} from a stage 2 summary."""
    out = {}
    line = re.compile(r"^\s+(rotate|lowres) ([\d.]+): reference ([+-][\d.]+) \| (.*)$")
    pair = re.compile(r"(\w+) ([+-][\d.]+) \(([+-][\d.]+)\)")
    for row in (RESULTS / f"summary_r16_stage2_{name}.txt").read_text().splitlines():
        m = line.match(row)
        if not m:
            continue
        change, v = m.group(1), float(m.group(2))
        v = int(v) if change == "rotate" else v
        dmg = {"reference": float(m.group(3))}
        dmg |= {t: float(d) for t, d, _ in pair.findall(m.group(4))}
        for t in A.TOOLS[change]:
            for truth in A.TRUTHS:
                out[change, v, t, truth] = dmg[t] - dmg[truth]
    return out


def points(scores):
    """One row per (cell, strength, implementation), under each truth."""
    rows = []
    s2 = {d: stage2(d) for d in R.DATASETS}
    for c in A.cells(scores, R.DATASETS, R.NETS):
        n = scores[f"{c.d}|{c.n}|{c.c}|0|+1|clean"].shape[2]
        even, odd = np.arange(0, n, 2), np.arange(1, n, 2)
        for v in A.STRENGTHS[c.c]:
            for t in TRAINED:
                for truth in A.TRUTHS:
                    rows.append({
                        "d": c.d, "n": c.n, "c": c.c, "v": v, "t": t, "truth": truth,
                        "p1": c.excess_none(t, truth, v)[:, even].mean(),
                        "p2": s2[c.d][c.c, v, t, truth],
                        "infl": c.inflation(t, t, truth, v)[:, odd].mean(),
                        "none": c.excess_none(t, truth, v)[:, odd].mean(),
                        "left": c.excess_left(t, t, truth, v)[:, odd].mean(),
                    })  # fmt: skip
    return rows


def describe(rows, key, p):
    x = np.array([r[key] for r in rows])
    y = np.array([r["infl"] for r in rows])
    err = y - x
    pred = np.empty_like(y)
    bs = []
    for d in R.DATASETS:
        te = np.array([r["d"] == d for r in rows])
        b = (x[~te] * y[~te]).sum() / (x[~te] ** 2).sum()
        bs.append(b)
        pred[te] = b * x[te]
    rho = stats.spearmanr(x, y)[0]
    loo = np.abs(y - pred).mean()
    share = np.mean([r["left"] for r in rows]) / np.mean([r["none"] for r in rows])
    p(f"      n {len(rows):2d}  Spearman {rho:+.2f}  rule infl=excess: MAE {np.abs(err).mean():.2f}, within 1 point {np.mean(np.abs(err) <= 1):.0%}  LODO b {' '.join(f'{b:.2f}' for b in bs)}, MAE {loo:.2f}  share not repaired {share:+.2f}")  # fmt: skip
    return rho, loo


def main():
    scores = {}
    for d in R.DATASETS:
        for n in R.NETS:
            scores |= dict(np.load(RESULTS / f"r16_test_{d}_{n}.npz"))
    A.validate(scores, R.DATASETS, R.NETS, 5, {d: scores[f"{d}|resnet50|rotate|0|+1|clean"].shape[2] for d in R.DATASETS})  # fmt: skip
    rows = points(scores)
    out = []
    p = out.append
    p("EXPLORATORY (planned after the registered result; src/r16_excess.py was committed before computing).")  # fmt: skip
    p("Does the excess damage of the network without augmentation predict the inflation of the arm trained")  # fmt: skip
    p("with the implementation it is tested with? Points: 3 datasets x 2 networks x 2 changes x 3 strengths")  # fmt: skip
    p("x {nearest, bilinear}. P1: excess_none on even test images, inflation on odd ones. P2: stage 2 (ResNet-50")  # fmt: skip
    p("seed 0, calibration split of the training data). Points of accuracy.")
    verdict = []
    for truth in A.TRUTHS:
        sub = [r for r in rows if r["truth"] == truth]
        p(f"\ntruth {truth}")
        for key in ("p1", "p2"):
            p(f"  predictor {key.upper()}, all points")
            rho, loo = describe(sub, key, p)
            if key == "p1":
                verdict.append(rho >= 0.8 and loo <= 1)
            for name, f in (("change", "c"), ("network", "n")):
                for val in sorted({r[f] for r in sub}):
                    p(f"    {name} {val}")
                    describe([r for r in sub if r[f] == val], key, p)
    p(f"\nREADING (fixed before computing; P1, both truths, Spearman >= 0.8 and LODO MAE <= 1): {'PREDICTS' if all(verdict) else 'DOES NOT PREDICT by this rule'}")  # fmt: skip
    p("\nEVERY POINT (truth reference | orig_box): P1, P2, inflation, excess_none - excess_left (odd images)")  # fmt: skip
    for r0, r1 in zip(rows[0::2], rows[1::2]):
        p(f"  {r0['d']:10s} {r0['n']:8s} {r0['c']:6s} {r0['v']:>5} {r0['t']:8s}  " + "  |  ".join(f"{r['p1']:+6.2f} {r['p2']:+6.2f} {r['infl']:+6.2f} = {r['none']:+6.2f} - {r['left']:+6.2f}" for r in (r0, r1)))  # fmt: skip
    p("\nSECONDARY: share not repaired (mean excess_left / mean excess_none), every arm under every implementation,")  # fmt: skip
    p("mean over cells and strengths, truth reference | orig_box")
    cs = A.cells(scores, R.DATASETS, R.NETS)
    for change in A.CHANGES:
        for a in A.CANDIDATES:
            parts = []
            for t in A.TOOLS[change]:
                sh = []
                for truth in A.TRUTHS:
                    el = np.mean([c.excess_left(a, t, truth, v).mean() for c in cs if c.c == change for v in A.STRENGTHS[change]])  # fmt: skip
                    en = np.mean([c.excess_none(t, truth, v).mean() for c in cs if c.c == change for v in A.STRENGTHS[change]])  # fmt: skip
                    sh.append(el / en)
                parts.append(f"{t} {sh[0]:+.2f} | {sh[1]:+.2f}")
            p(f"  {change:6s} arm {a:9s} " + ";  ".join(parts))
    print("\n".join(out))


if __name__ == "__main__":
    main()
