"""Experiment 31, exploratory (planned after the registered result, committed before computing):
when does the inflation of H1 make a choice wrong (H2)? One analysis, in three parts, on
experiment 31 and on the score files of experiments 23-30.

usage: python -I src/r16_mechanism.py [--r15 PATH/r15_test.npz] > results/summary_r16_mechanism.txt

A point is a setting (cell or experiment, change, strength), an implementation t that has an arm
trained with it (nearest or bilinear), and a truth T. a is the arm trained with t; r is the arm
trained with the reference. S(arm, x) is accuracy in points, mean over seeds and images; for
rotation, over both directions too.

  infl(arm)  = [S(arm, t) - S(none, t)] - [S(arm, T) - S(none, T)]   inflation (H1's quantity)
  D          = infl(a) - infl(r)                                     differential inflation
  cost       = S(r, T) - S(a, T)        what training with t instead of the reference costs under T
  margin     = S(a, t) - S(r, t)        how much t prefers a over r

Part 1, identity (algebra; checked on every point): margin = D - cost. S(none, .) cancels. So t
prefers a exactly when D > cost, and then choosing between a and r with t loses exactly cost. A
large inflation that is the same for every arm cannot change a choice; a differential inflation
changes it, but it costs something only where cost > 0.

Part 2, cost by change. From experiment 31 (seen): cost is small for rotation and large for lower
resolution. Stated now, before computing them, for experiments 23-30 (truth: reference):
  2a. rotation: cost < 1 point in at least 80% of the points of experiments 23-26, 28 and 29;
  2b. lower resolution at factor 0.25, nearest arm: cost >= 1 point in experiments 27, 29 and 30.

Part 3, predictors of cost that need only the network without augmentation (none), so that they
could be measured before training any augmented arm:
  X1 = S(none, T) - S(none, t)                    excess damage of t (does t damage more than T?)
  X2 = P(none right under t | none right on clean and wrong under T), over seeds, images and
       directions: the share of T's failures that t does not reproduce.
Cases: the number of (seed, image, direction) with none right on clean and wrong under T. Points
with fewer than 100 cases are left out of Part 3 (listed).
For each predictor: Spearman's correlation with cost on experiment 31 (72 points per truth) and on
experiments 23-30; within each change too. A threshold on the predictor is fitted on experiment 31
(truth reference) to separate cost >= 1 from cost < 1 (best balanced accuracy, direction free)
and applied unchanged to experiments 23-30 (balanced accuracy).
Expected directions: X1 negative (t damaging more than T leaves less cost), X2 positive (t not
reproducing T's failures leaves more cost).
Rule, fixed now: a predictor is carried into a registration of H3 if its Spearman correlation, in
its expected direction, is at least 0.6 on experiment 31 (both truths) and on experiments 23-30,
and its balanced accuracy on experiments 23-30 is at least 0.8. If both qualify, the higher balanced accuracy wins. If neither,
H3 is registered without a predictor.

Experiments 23-30 were seen before (exploratory); these quantities were not computed on them.
Experiment 30's score file is not in the repository yet; without --r15 it is skipped.

Correction (2027-01-01, after computing; the plan above is kept as it was committed). Between two
candidates, choosing with t loses max(cost, 0) when t prefers a and max(-cost, 0) when it prefers
r: zero when t's ranking agrees with the truth's, and the accuracy gap between the two arms when it
does not. "Loses exactly cost" above holds only when cost >= 0. The computed loss (column loss)
has always used this rule.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r16_analysis as A
import r16_report as R

from paths import RESULTS

ARMS4 = ("none", "nearest", "bilinear", "reference")
TOOLS = ("nearest", "bilinear")
MIN_CASES = 100
EXPECTED = {"X1": -1, "X2": +1}  # sign of the expected correlation with cost


class Old:
    """A compact score file of experiments 23-30: right|change|strength|sign|tool (seed, arm, image)."""

    def __init__(self, name, exp, path, change, idx, truths=("reference",)):
        self.name, self.exp, self.change, self.idx, self.truths = (
            name,
            exp,
            change,
            idx,
            truths,
        )
        with np.load(path) as f:
            self.z = {k: f[k] for k in f.files if k.startswith("right|")}
        self.signs = ("+1", "-1") if change == "rotate" else ("+1",)
        self.strengths = sorted({k.split("|")[2] for k in self.z if k.startswith(f"right|{change}|") and k.endswith("|nearest")}, key=float)  # fmt: skip

    def right(self, v, tool):
        """(direction, seed, arm, image) bool, arms in ARMS4 order; v None: clean."""
        if v is None:
            return self.z["right|clean"][None][:, :, list(self.idx)]
        return np.stack([self.z[f"right|{self.change}|{v}|{s}|{tool}"][:, list(self.idx)] for s in self.signs])  # fmt: skip


class New:
    """One cell of experiment 31."""

    def __init__(self, scores, d, n, c):
        self.name, self.exp, self.change, self.truths = f"31 {d} {n}", 31, c, A.TRUTHS
        self.s, self.key = scores, f"{d}|{n}|{c}"
        self.signs = [f"{s:+d}" for s in A.SIGNS[c]]
        self.strengths = [str(v) for v in A.STRENGTHS[c]]

    def right(self, v, tool):
        if v is None:
            return self.s[f"{self.key}|0|+1|clean"][None]
        return np.stack([self.s[f"{self.key}|{v}|{s}|{tool}"] for s in self.signs])


def point(src, v, t, truth):
    rt, rT, rc = src.right(v, t), src.right(v, truth), src.right(None, None)
    acc = {(a, x): 100 * m[:, :, i].mean() for i, a in enumerate(ARMS4) for x, m in ((t, rt), (truth, rT))}  # fmt: skip

    def infl(arm):
        return (acc[arm, t] - acc["none", t]) - (acc[arm, truth] - acc["none", truth])

    d = infl(t) - infl("reference")
    cost = acc["reference", truth] - acc[t, truth]
    margin = acc[t, t] - acc["reference", t]
    assert abs(margin - (d - cost)) < 1e-9, "identity broken"
    n0c, n0T, n0t = (
        rc[:, :, 0],
        rT[:, :, 0],
        rt[:, :, 0],
    )  # none: (direction, seed, image)
    case = n0c & ~n0T
    return {
        "src": src.name, "exp": src.exp, "change": src.change, "v": v, "t": t, "truth": truth,
        "infl": infl(t), "D": d, "cost": cost, "margin": margin,
        "loss": max(acc["reference", truth], acc[t, truth]) - (acc[t, truth] if margin > 0 else acc["reference", truth]),
        "X1": acc["none", truth] - acc["none", t],
        "X2": (case & n0t).sum() / max(case.sum(), 1), "cases": int(case.sum()),
    }  # fmt: skip


def fit_threshold(x, y):
    """Threshold and direction on x separating y (bool), best balanced accuracy."""
    best = (-1, None, None)
    for th in np.unique(x):
        for sign in (1, -1):
            pred = sign * x >= sign * th
            ba = balanced(pred, y)
            if ba > best[0]:
                best = (ba, th, sign)
    return best


def balanced(pred, y):
    parts = [np.mean(pred[y] == 1) if y.any() else np.nan, np.mean(pred[~y] == 0) if (~y).any() else np.nan]  # fmt: skip
    return float(np.nanmean(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r15", type=Path, default=None)
    args = ap.parse_args()
    conf = RESULTS / "confirmatory"
    olds = [
        Old("23 Flowers102 ResNet-50", 23, conf / "r8_test_compact.npz", "rotate", (0, 1, 2, 3)),
        Old("24 Imagewoof ResNet-50", 24, conf / "r9_test_compact.npz", "rotate", (0, 1, 2, 3)),
        Old("25 Imagewoof DINOv2", 25, conf / "r10_test_compact.npz", "rotate", (0, 1, 2, 3)),
        Old("26 Imagewoof ResNet-50 TA", 26, conf / "r11_test_compact.npz", "rotate", (0, 1, 2, 3)),
        Old("27 Imagewoof ResNet-50", 27, conf / "r12_test_compact.npz", "lowres", (0, 1, 2, 3)),
        Old("28 ImageNet-100 ResNet-50 TA", 28, conf / "r13_test_compact.npz", "rotate", (0, 1, 2, 3)),
        Old("29 FGVC-Aircraft ResNet-50 TA", 29, conf / "r14_test_compact.npz", "rotate", (0, 1, 2, 3)),
        Old("29 FGVC-Aircraft ResNet-50", 29, conf / "r14_test_compact.npz", "lowres", (0, 4, 5, 6)),
    ]  # fmt: skip
    if args.r15:
        olds.append(Old("30 Oxford-IIIT Pet ResNet-50", 30, args.r15, "lowres", (0, 1, 2, 3), A.TRUTHS))  # fmt: skip
    scores = {}
    for d in R.DATASETS:
        for n in R.NETS:
            scores |= dict(np.load(RESULTS / f"r16_test_{d}_{n}.npz"))
    news = [New(scores, d, n, c) for d in R.DATASETS for n in R.NETS for c in A.CHANGES]
    pts = [point(s, v, t, truth) for s in news + olds for v in s.strengths for t in TOOLS for truth in s.truths]  # fmt: skip
    out = []
    p = out.append
    p("EXPLORATORY (planned after the registered result; src/r16_mechanism.py was committed before computing).")  # fmt: skip
    p(f"Experiment 30 included: {'yes' if args.r15 else 'no (no --r15)'}. Points of accuracy. a = arm trained with t; r = reference arm.")  # fmt: skip

    p("\nPART 1. margin = D - cost on every point (checked). Between two candidates, choosing with t loses nothing when its ranking agrees with the truth's, and the accuracy gap |cost| when it does not.")  # fmt: skip
    for grp, sel in (
        ("31", lambda q: q["exp"] == 31),
        ("23-30", lambda q: q["exp"] != 31),
    ):
        for ch in A.CHANGES:
            for truth in A.TRUTHS:
                q = [
                    x
                    for x in pts
                    if sel(x) and x["change"] == ch and x["truth"] == truth
                ]
                if not q:
                    continue
                pref = [x for x in q if x["margin"] > 0]
                p(f"  {grp:5s} {ch:6s} truth {truth:9s} n {len(q):3d}  mean infl(a) {np.mean([x['infl'] for x in q]):+5.2f}  D {np.mean([x['D'] for x in q]):+5.2f}  cost {np.mean([x['cost'] for x in q]):+5.2f}  t prefers a in {len(pref)}/{len(q)}  mean loss {np.mean([x['loss'] for x in q]):.2f}")  # fmt: skip

    p("\nPART 2. cost by change, experiments 23-30 (truth reference); predictions stated before computing")  # fmt: skip
    rot = [x for x in pts if x["exp"] != 31 and x["change"] == "rotate" and x["truth"] == "reference"]  # fmt: skip
    share = np.mean([x["cost"] < 1 for x in rot])
    p(f"  2a rotation: cost < 1 in {share:.0%} of {len(rot)} points -> {'HOLDS' if share >= 0.8 else 'FAILS'} (need >= 80%)")  # fmt: skip
    low = [x for x in pts if x["exp"] != 31 and x["change"] == "lowres" and x["truth"] == "reference" and float(x["v"]) == 0.25 and x["t"] == "nearest"]  # fmt: skip
    for x in low:
        p(
            f"  2b {x['src']}: cost {x['cost']:+.2f} -> {'holds' if x['cost'] >= 1 else 'fails'}"
        )
    if {x["exp"] for x in low} != {27, 29, 30}:
        p(
            f"  2b: INCOMPLETE ({len(low)} experiments; 27, 29 and 30 are needed, give --r15)"
        )
    else:
        p(f"  2b: {'HOLDS' if all(x['cost'] >= 1 for x in low) else 'FAILS'} ({len(low)} experiments)")  # fmt: skip

    p(f"\nPART 3. predictors of cost from none only; points with >= {MIN_CASES} cases")
    use = [x for x in pts if x["cases"] >= MIN_CASES]
    dropped = [x for x in pts if x["cases"] < MIN_CASES]
    p(f"  left out (fewer than {MIN_CASES} cases): {len(dropped)} of {len(pts)} points, e.g. {sorted({(x['src'], x['change'], x['v']) for x in dropped})[:6]}")  # fmt: skip
    verdict = {}
    for key in ("X1", "X2"):
        p(f"  {key}")
        rhos = []
        for truth in A.TRUTHS:
            q = [x for x in use if x["exp"] == 31 and x["truth"] == truth]
            rho = stats.spearmanr([x[key] for x in q], [x["cost"] for x in q])[0]
            rhos.append(rho)
            within = "  ".join(f"{ch} {stats.spearmanr([x[key] for x in q if x['change'] == ch], [x['cost'] for x in q if x['change'] == ch])[0]:+.2f}" for ch in A.CHANGES)  # fmt: skip
            p(f"    31, truth {truth:9s} n {len(q):3d}  Spearman {rho:+.2f}   within change: {within}")  # fmt: skip
        old = [x for x in use if x["exp"] != 31 and x["truth"] == "reference"]
        rho_old = stats.spearmanr([x[key] for x in old], [x["cost"] for x in old])[0]
        within = "  ".join(f"{ch} {stats.spearmanr([x[key] for x in old if x['change'] == ch], [x['cost'] for x in old if x['change'] == ch])[0]:+.2f}" for ch in A.CHANGES)  # fmt: skip
        p(f"    23-30, truth reference n {len(old):3d}  Spearman {rho_old:+.2f}   within change: {within}")  # fmt: skip
        fit = [x for x in use if x["exp"] == 31 and x["truth"] == "reference"]
        ba31, th, sign = fit_threshold(np.array([x[key] for x in fit]), np.array([x["cost"] >= 1 for x in fit]))  # fmt: skip
        ba_old = balanced(sign * np.array([x[key] for x in old]) >= sign * th, np.array([x["cost"] >= 1 for x in old]))  # fmt: skip
        p(f"    threshold fitted on 31: cost >= 1 predicted when {key} {'>=' if sign > 0 else '<='} {th:.3f} (balanced accuracy on 31: {ba31:.2f}); on 23-30: {ba_old:.2f}")  # fmt: skip
        e = EXPECTED[key]
        ok = min(e * r for r in rhos) >= 0.6 and e * rho_old >= 0.6 and ba_old >= 0.8
        verdict[key] = (ok, ba_old)
        p(f"    carried into H3 by the rule: {'yes' if ok else 'no'}")
    winners = [k for k, (ok, _) in verdict.items() if ok]
    best = max(winners, key=lambda k: verdict[k][1]) if winners else None
    p(f"  RULE (fixed before computing): {'predictor ' + best + ' is carried into H3' if best else 'no predictor qualifies; H3 is registered without one'}")  # fmt: skip

    p(
        "\nEVERY POINT: source, change, strength, t, truth | infl(a) D cost margin loss | X1 X2 cases"
    )
    for x in pts:
        p(f"  {x['src']:30s} {x['change']:6s} {x['v']:>5} {x['t']:8s} {x['truth']:9s} | {x['infl']:+6.2f} {x['D']:+6.2f} {x['cost']:+6.2f} {x['margin']:+6.2f} {x['loss']:5.2f} | {x['X1']:+6.2f} {x['X2']:.3f} {x['cases']:6d}")  # fmt: skip
    print("\n".join(out))


if __name__ == "__main__":
    main()
