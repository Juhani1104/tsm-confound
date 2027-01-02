"""Experiment 32, design check (before registration): what would B's primary tests give if zoom
behaved like the changes of experiment 31? Numpy only; reads experiment 31's score files.

This uses data already seen (experiment 31). It chooses nothing that is tested on it; it only
shows what the tests can detect. Stand-ins, per cell, as (seed, image) arrays, for each truth T
and zoom-out strength v (0.25 for step 1, 0.375 for step 2):
  cost_out   zoom out v     ~ lower resolution v: S(reference arm, T) - S(nearest arm, T)
  infl_in    zoom in 1.5    ~ rotation 15: inflation of the nearest arm measured with nearest
  cost_in    zoom in 1.5    ~ rotation 15: S(reference arm, T) - S(nearest arm, T)
  diff       cost_out - cost_in, per seed and image
  alias_out  zoom out v     no stand-in: its spread is taken from lower resolution v,
                            S(bilinear arm, T) - S(nearest arm, T); its mean is set by scenario
  choice_out zoom out v     ~ lower resolution v: truth accuracy of antialias's pick minus nearest's
                            pick, cross-fitted (picks on even images judged on odd ones, and on odd
                            judged on even)
  gap_in     zoom in 1.5    ~ rotation 15: the truth's own pick minus nearest's pick (the same)
Choices are computed with picks fixed at the data's picks (boot) and redone in every draw
(redone); as registered, both versions must pass.

Resampling as registered for B: within a dataset, one draw of seeds and one of images, shared by
both networks, every quantity and both strengths. Datasets are independent. The same RNG seed is
used for every strength, so the draws at 0.25 and 0.375 are paired.

Power: estimates are drawn from a normal distribution with the bootstrap covariance of the
picks-fixed quantities. A picks-redone quantity is the estimate plus the shift of its mean on the
stand-ins, with its own SD. Tests as registered: one-sided 2.5% per component,
intersection-union within a family; step 1 is Holm over the three families at 0.25; step 2,
Holm over the three families at 0.375, is run only if all three pass step 1. The bootstrap's
covariance also serves as the sampling covariance, so power is understated where the bootstrap
is conservative.

usage: python -I src/r17_design.py > results/summary_r17_design.txt
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r16_analysis as A

from paths import RESULTS

DS, NETS = ("food101", "dtd", "caltech256"), ("resnet50", "dinov2")
STEPS = (0.25, 0.375)  # zoom-out primary strengths: step 1, step 2
OUT = ("cost_out", "diff", "alias_out", "choice_out")  # depend on the zoom-out strength
IN = ("infl_in", "cost_in", "gap_in")  # zoom in 1.5: the same in both steps
FAMILY = {
    "cost": ("cost_out", "infl_in", "cost_in", "diff"),
    "alias": ("alias_out",),
    "choice": ("choice_out", "gap_in"),
}
CHOICES = ("choice_out", "gap_in")
MARGIN = (
    1.0  # equivalence margin for cost_in, non-inferiority margin for gap_in (points)
)
HOLM_Z = (
    2.3940,
    2.2414,
    1.9600,
)  # one-sided normal quantiles for 0.025/3, 0.025/2, 0.025
DRAWS, SEED, CHUNK = 4000, 20270202, 250


def arrays(scores, d, n, truth, v):
    """{component: (seed, image) array} for one cell, truth and zoom-out strength."""
    lo, ro = A.Cell(scores, d, n, "lowres"), A.Cell(scores, d, n, "rotate")
    m = lo.acc("none", "clean").shape[1]
    even, odd = np.arange(0, m, 2), np.arange(1, m, 2)

    def judged(cell, w, held):
        """Cross-fitted: picks on even images judged on odd ones, and picks on odd images judged
        on even ones. Every image is judged once, never by picks made on it."""
        out = np.empty((cell.acc("none", "clean").shape[0], m))
        for pick_on, judge_on in ((even, odd), (odd, even)):
            p1 = cell.pick(held, pick_on, w) if held != "truth" else _truth_pick(cell, truth, pick_on, w)  # fmt: skip
            p0 = cell.pick("nearest", pick_on, w)
            out[:, judge_on] = cell.acc(p1, truth, w)[:, judge_on] - cell.acc(p0, truth, w)[:, judge_on]  # fmt: skip
        return out

    c_out = lo.acc("reference", truth, v) - lo.acc("nearest", truth, v)
    c_in = ro.acc("reference", truth, 15) - ro.acc("nearest", truth, 15)
    return {
        "cost_out": c_out,
        "infl_in": ro.inflation("nearest", "nearest", truth, 15),
        "cost_in": c_in,
        "diff": c_out - c_in,
        "alias_out": lo.acc("bilinear", truth, v) - lo.acc("nearest", truth, v),
        "choice_out": judged(lo, v, "antialias"),
        "gap_in": judged(ro, 15, "truth"),
    }


def _truth_pick(cell, truth, idx, v):
    m = [cell.acc(a, truth, v)[:, idx].mean() for a in A.CANDIDATES]
    return A.CANDIDATES[int(np.argmax(m))]


def _sums(arrs, cnt, w):
    """Weighted sums over seeds (w) and images (cnt) of each (seed, image) array: (len(arrs), k)."""
    return np.stack([np.einsum("sk,ks->k", a @ cnt.T, w) for a in arrs])


def boot(scores, v):
    """Point estimates and picks-fixed bootstrap draws of every (component, truth), pooled."""
    rng = np.random.default_rng(SEED)
    est, out = {}, {}
    comps = OUT + IN
    for t in A.TRUTHS:
        for c in comps:
            est[c, t], out[c, t] = 0.0, np.zeros(DRAWS)
    for d in DS:
        x = {(n, t): arrays(scores, d, n, t, v) for n in NETS for t in A.TRUTHS}
        s, m = next(iter(x.values()))["cost_out"].shape
        for (_n, t), comp in x.items():
            for c, a in comp.items():
                est[c, t] += a.mean() / 6
        for k0 in range(0, DRAWS, CHUNK):
            w = rng.multinomial(s, [1 / s] * s, CHUNK).astype(float)  # seeds, shared
            cnt = A._counts(rng, CHUNK, m)  # images, shared
            for (_n, t), comp in x.items():
                for c, a in comp.items():
                    out[c, t][k0 : k0 + CHUNK] += A._wmean(a, w, cnt) / 6
    return est, out


def redone(scores, v):
    """The choices with picks redone in every draw: each fold's picks are made on its resampled
    picking half and judged on the other half. Same draws as boot (same seed)."""
    rng = np.random.default_rng(SEED)
    cand = A.CANDIDATES
    out = {(c, t): np.zeros(DRAWS) for c in CHOICES for t in A.TRUTHS}
    for d in DS:
        prep = []
        for n in NETS:
            lo, ro = A.Cell(scores, d, n, "lowres"), A.Cell(scores, d, n, "rotate")
            for t in A.TRUTHS:
                prep.append(("choice_out", t, {p: [lo.acc(a, p, v) for a in cand] for p in ("antialias", "nearest", t)}, "antialias"))  # fmt: skip
                prep.append(("gap_in", t, {p: [ro.acc(a, p, 15) for a in cand] for p in ("nearest", t)}, t))  # fmt: skip
        s, m = prep[0][2]["nearest"][0].shape
        halves = (np.arange(m) % 2 == 0, np.arange(m) % 2 == 1)
        for k0 in range(0, DRAWS, CHUNK):
            w = rng.multinomial(s, [1 / s] * s, CHUNK).astype(float)
            cnt = A._counts(rng, CHUNK, m)
            k = np.arange(CHUNK)
            for c, t, x, held in prep:
                tot = np.zeros(CHUNK)
                for pick_on, judge_on in (
                    (halves[0], halves[1]),
                    (halves[1], halves[0]),
                ):
                    cp, cj = cnt * pick_on, cnt * judge_on
                    ph = _sums(x[held], cp, w).argmax(0)  # ties: first candidate
                    pb = _sums(x["nearest"], cp, w).argmax(0)
                    j = _sums(x[t], cj, w)
                    tot += j[ph, k] - j[pb, k]
                out[c, t][k0 : k0 + CHUNK] += tot / (w.sum(1) * cnt.sum(1)) / 6
    return out


def zscore(c, e, s):
    """Standardised distance from failing: a component passes at one-sided level a when z is at
    least the normal quantile of 1 - a (intersection-union: a family's z is its smallest)."""
    if c == "cost_in":
        return np.minimum((MARGIN - e) / s, (e + MARGIN) / s)
    if c == "gap_in":
        return (MARGIN - e) / s
    return e / s


def holm(zf):
    """(sims, 3) family z -> (sims, 3) confirmed, Holm at one-sided 0.025."""
    sims = len(zf)
    order = np.argsort(-zf, 1)
    ok = np.zeros(zf.shape, bool)
    going = np.ones(sims, bool)
    for step in range(zf.shape[1]):
        f = order[:, step]
        going &= zf[np.arange(sims), f] >= HOLM_Z[step]
        ok[np.arange(sims), f] = going
    return ok


def main():
    scores = {}
    for d in DS:
        for n in NETS:
            with np.load(RESULTS / f"r16_test_{d}_{n}.npz") as f:
                scores |= {k: f[k] for k in f.files}
    est, draws, shift = {}, {}, {}
    for v in STEPS:
        e, dr = boot(scores, v)
        red = redone(scores, v)
        for (c, t), x in dr.items():
            key = (c, t, v) if c in OUT else (c, t, None)
            if c in IN and key in draws:
                assert np.array_equal(draws[key], x), "draws at the two strengths are not paired"  # fmt: skip
            est[key], draws[key] = e[c, t], x
        for (c, t), r in red.items():
            key = (c, t, v) if c in OUT else (c, t, None)
            shift[key] = (r.mean() - est[key], r.std(), np.percentile(r, [2.5, 97.5]))
    keys = list(draws)
    cov = np.cov(np.stack([draws[k] for k in keys]))
    se = {k: float(np.sqrt(cov[i, i])) for i, k in enumerate(keys)}

    def iv(k):
        lo, hi = np.percentile(draws[k], [2.5, 97.5])
        return f"{est[k]:+6.2f} (SE {se[k]:.3f}, 95% [{lo:+.2f}, {hi:+.2f}])"

    print(__doc__.split("\n")[0])
    print("\nSTAND-INS from experiment 31 (points; pooled over 6 cells; bootstrap SE)")
    print(f"  {'':18s} {'reference':40s} orig_box")
    for v in STEPS:
        for c in OUT:
            print(f"  {c:10s} {v:<6} " + "  ".join(iv((c, t, v)) for t in A.TRUTHS))
    for c in IN:
        print(f"  {c:10s} {'1.5':6s} " + "  ".join(iv((c, t, None)) for t in A.TRUTHS))
    print("  (alias_out: bilinear minus nearest arm; only its spread is used below)")
    print(
        "\nCHOICES WITH PICKS REDONE IN EVERY DRAW (95% intervals; both versions must pass)"
    )
    for (c, t, v), (b, sd, (lo, hi)) in shift.items():
        print(f"  {c:10s} {str(v or 1.5):6s} {t:9s} [{lo:+.2f}, {hi:+.2f}]  mean shift {b:+.2f}, SD {sd:.3f}")  # fmt: skip

    def scen(filter_share, out_scale=1.0, nothing=False):
        mu = {k: est[k] for k in keys}
        for t in A.TRUTHS:
            for v in STEPS:
                for c in ("cost_out", "choice_out"):
                    mu[c, t, v] = 0.0 if nothing else out_scale * est[c, t, v]
                mu["alias_out", t, v] = filter_share * mu["cost_out", t, v]
            if nothing:
                for c in IN:
                    mu[c, t, None] = 0.0
            for v in STEPS:
                mu["diff", t, v] = mu["cost_out", t, v] - mu["cost_in", t, None]
        return mu

    rows = [
        ("stand-ins; filter removes all of the cost", scen(1.0)),
        ("stand-ins; filter removes half", scen(0.5)),
        ("stand-ins; filter removes a quarter", scen(0.25)),
        ("zoom out 40% as strong; filter removes half", scen(0.5, 0.4)),
        ("zoom out 30% as strong; filter removes half", scen(0.5, 0.3)),
        ("no effect anywhere (in-costs 0)", scen(0.0, nothing=True)),
    ]
    rng = np.random.default_rng(7)
    sims = 200000
    fams = list(FAMILY)
    idx = {k: i for i, k in enumerate(keys)}
    print("\nPOWER: share of simulated runs in which each family is confirmed")
    print("  step 1: Holm over the three families at 0.25; step 2: Holm at 0.375 if all pass step 1")  # fmt: skip
    print(f"  {'scenario':46s} | step 1 (0.25)        | step 2 (0.375)       | 0.375 alone, Holm")  # fmt: skip
    print(f"  {'':46s} | {'cost':>6s}{'alias':>7s}{'choice':>7s} | {'cost':>6s}{'alias':>7s}{'choice':>7s} | {'cost':>6s}{'alias':>7s}{'choice':>7s}")  # fmt: skip
    for name, mu in rows:
        e = rng.multivariate_normal([mu[k] for k in keys], cov, sims, method="eigh")

        def zf(v, e=e):
            cols = []
            for f in fams:
                zs = []
                for c in FAMILY[f]:
                    for t in A.TRUTHS:
                        k = (c, t, v) if c in OUT else (c, t, None)
                        zs.append(zscore(c, e[:, idx[k]], se[k]))
                        if c in CHOICES:
                            b, sd, _ = shift[k]
                            zs.append(zscore(c, e[:, idx[k]] + b, sd))
                cols.append(np.min(zs, 0))
            return np.stack(cols, 1)

        s1 = holm(zf(STEPS[0]))
        alone = holm(zf(STEPS[1]))
        s2 = alone & s1.all(1)[:, None]
        cells = [s1.mean(0), s2.mean(0), alone.mean(0)]
        print(f"  {name:46s} | " + " | ".join("".join(f"{x:6.1%} " for x in c) for c in cells))  # fmt: skip


if __name__ == "__main__":
    main()
