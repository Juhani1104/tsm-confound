"""Exploratory: which decisions does a test with the training tool get wrong, and does a test with
an implementation that no candidate was trained with get them right?

usage: python -I src/decisions.py > results/summary_decisions.txt

Uses only the published test scores of R7-R13 (results/confirmatory/r{7..13}_test_compact.npz).
Written after those results were known; nothing here was registered.

Settings (22): rotation by 5, 15 and 30 degrees in R7, R8, R9, R10, R11 and R13, both directions
averaged; lower resolution at factors 0.75, 0.5, 0.375 and 0.25 in R12. Candidates are the four
training recipes (arms) of each experiment: none, nearest (the library default: torchvision's
rotation and TrivialAugmentWide, PyTorch's interpolate), bilinear, reference.

Test implementations ("evaluators"):
- own:      each arm is tested with the tool it was trained with (none: nearest), as when each
            method is evaluated with its own pipeline;
- nearest:  every arm tested with the default tool;
- bilinear: every arm tested with bilinear;
- held-out: every arm tested with an off-the-shelf implementation that no candidate was trained
            with: bicubic (Pillow) for rotation, bilinear with antialiasing (torchvision's Resize
            default) for lower resolution;
- reference: every arm tested with the reference (the change made on the 448 px image).
The truth is the reference.

Decision 1, how much does the default recipe help? The nearest arm's gain over the none arm,
estimated with nearest, with the held-out implementation and with the reference (all images, all
seeds).

Decision 2, which recipe to use? Three candidate sets: {none, nearest} (adopt the default?),
{nearest, bilinear, reference} (which implementation?) and all four. A practitioner trains one
network per recipe and tests it. We mimic this: the test images are split at random into two
halves A and B; for each seed s, the recipe with the highest accuracy under the change on A,
by the evaluator, is chosen. Its quality is the mean reference accuracy of that recipe's networks
of the other four seeds on B. Regret = best quality among the candidates minus that of the chosen
recipe, in points of accuracy, averaged over seeds and over 2,000 random splits. So the choice and
its evaluation share neither networks nor images, and choosing with the reference itself has some
regret from noise. Also reported: how often each evaluator chooses a recipe other than the one
with the best quality.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS

ARMS = ("none", "nearest", "bilinear", "reference")
SPLITS, SEED = 2000, 20261226
ROT = {"R7": "r7", "R8": "r8", "R9": "r9", "R10": "r10", "R11": "r11", "R13": "r13"}
SETS = {
    "adopt": ("none", "nearest"),
    "which": ("nearest", "bilinear", "reference"),
    "all": ARMS,
}
EVALS = ("own", "nearest", "bilinear", "held-out", "reference")


def settings():
    """(name, {evaluator: (seed, arm, image) accuracy in 0..1})."""
    out = []
    for name, f in ROT.items():
        d = np.load(RESULTS / "confirmatory" / f"{f}_test_compact.npz")

        def acc(v, tool, d=d):
            return np.mean([d[f"right|rotate|{v}|{s:+d}|{tool}"] for s in (1, -1)], 0)

        for v in (5, 15, 30):
            tools = {
                t: acc(v, t) for t in ("nearest", "bilinear", "bicubic", "reference")
            }
            out.append((f"{name} rotation {v}", tools, "bicubic"))
    d = np.load(RESULTS / "confirmatory" / "r12_test_compact.npz")
    for f in (0.75, 0.5, 0.375, 0.25):
        tools = {t: d[f"right|lowres|{f}|+1|{t}"].astype(float) for t in ("nearest", "bilinear", "antialias", "reference")}  # fmt: skip
        out.append((f"R12 resolution {f}", tools, "antialias"))
    res = []
    for name, tools, held in out:
        ev = {e: tools[e] for e in ("nearest", "bilinear", "reference")}
        ev["held-out"] = tools[held]
        own = tools["nearest"].copy()
        for a in (1, 2, 3):
            own[:, a] = tools[ARMS[a]][:, a]
        ev["own"] = own
        res.append((name, {e: v.astype(np.float32) for e, v in ev.items()}, held))
    return res


def gain(x):
    """Nearest arm minus none, all seeds and images, in points."""
    return 100 * (x[:, 1].mean() - x[:, 0].mean())


def regret(ev, cands, rng):
    """Mean regret (points) and share of choices that are not the best, per evaluator."""
    idx = [ARMS.index(a) for a in cands]
    n = ev["reference"].shape[-1]
    k = n // 2
    mask = np.zeros((SPLITS, n), np.float32)
    for b in range(SPLITS):
        mask[b, rng.permutation(n)[:k]] = 1
    a_half, b_half = mask / k, (1 - mask) / (n - k)
    seeds = ev["reference"].shape[0]
    shape = (SPLITS, seeds, len(idx))

    def on(half, x):  # (split, seed, cand) accuracy on one half of the images
        return (half @ x[:, idx].reshape(-1, n).T).reshape(shape)

    q = on(b_half, ev["reference"])  # quality on B, per seed network
    out = {}
    for e in EVALS:
        if e == "own" and "none" in cands and len(cands) == 2:
            continue
        pick = on(a_half, ev[e]).argmax(-1)  # chosen on A; ties: first candidate
        r, wrong = [], []
        for s in range(seeds):
            other = [t for t in range(seeds) if t != s]
            qual = q[:, other].mean(1)  # (split, cand)
            best = qual.max(-1)
            chosen = np.take_along_axis(qual, pick[:, s : s + 1], 1)[:, 0]
            r.append(best - chosen)
            wrong.append(pick[:, s] != qual.argmax(-1))
        out[e] = (100 * np.mean(r), 100 * np.mean(wrong))
    return out


def main():
    rng = np.random.default_rng(SEED)
    rows = settings()
    print(
        "Exploratory, not registered. Points of accuracy. See the docstring of src/decisions.py."
    )
    print("\nDECISION 1: gain of the default (nearest) recipe over none")
    print(
        f"  {'setting':24s} {'tested with nearest':>20s} {'held-out':>10s} {'reference':>10s}"
    )
    err_near, err_held = [], []
    for name, ev, held in rows:
        g = [gain(ev[e]) for e in ("nearest", "held-out", "reference")]
        err_near.append(abs(g[0] - g[2]))
        err_held.append(abs(g[1] - g[2]))
        print(f"  {name:24s} {g[0]:+20.2f} {g[1]:+10.2f} {g[2]:+10.2f}   ({held})")
    print(f"  mean absolute error against the reference: nearest {np.mean(err_near):.2f}, held-out {np.mean(err_held):.2f}")  # fmt: skip
    print(f"  the same without R7 (added after the first run): nearest {np.mean(err_near[3:]):.2f}, held-out {np.mean(err_held[3:]):.2f}")  # fmt: skip

    print(f"\nDECISION 2: regret of the chosen recipe (and % of choices not the best), {SPLITS} splits x 5 seeds")  # fmt: skip
    pooled = {}
    for cname, cands in SETS.items():
        print(f"\n candidates {cname}: {', '.join(cands)}")
        print(f"  {'setting':24s}" + "".join(f"{e:>17s}" for e in EVALS))
        for name, ev, _ in rows:
            r = regret(ev, cands, rng)
            cells = "".join(f"{r[e][0]:8.2f} ({r[e][1]:4.0f}%)" if e in r else f"{'-':>17s}" for e in EVALS)  # fmt: skip
            print(f"  {name:24s}{cells}")
            for e, v in r.items():
                pooled.setdefault((cname, e), []).append(v)
        means = {
            e: np.mean(pooled[(cname, e)], 0) for e in EVALS if (cname, e) in pooled
        }
        cells = "".join(f"{means[e][0]:8.2f} ({means[e][1]:4.0f}%)" if e in means else f"{'-':>17s}" for e in EVALS)  # fmt: skip
        print(f"  {'mean of the 22 settings':24s}{cells}")
        # added after the first run: R7 (from scratch, 64 px) dominates the means
        means = {
            e: np.mean(pooled[(cname, e)][3:], 0) for e in EVALS if (cname, e) in pooled
        }
        cells = "".join(f"{means[e][0]:8.2f} ({means[e][1]:4.0f}%)" if e in means else f"{'-':>17s}" for e in EVALS)  # fmt: skip
        print(f"  {'mean without R7 (19)':24s}{cells}")


if __name__ == "__main__":
    main()
