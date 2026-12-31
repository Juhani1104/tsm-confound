"""Experiment 31: the registered quantities, from a file of scores. Numpy only.

Scores: {key: (seed, arm, image) bool}, one entry per cell, change, implementation and strength.
  key = f"{dataset}|{net}|{change}|{strength}|{sign:+d}|{implementation}"; clean: strength 0.
Rotation is scored in both directions (sign +1, -1) and averaged per image; lower resolution has
sign +1 only. Arms are ARMS[change]. All accuracies are in points (0..100).

Definitions (experiments/31-grid.md):
  G(a, t)      = S(a, t) - S(none, t)                      gain of arm a measured with t
  infl(a, t)   = G(a, t) - G(a, truth)                     inflation
               = excess_none(t) - excess_left(a, t)        (identity, checked in every report)
  excess_none  = S(none, truth) - S(none, t)               extra damage of t to `none`
  excess_left  = S(a, truth) - S(a, t)                     extra damage of t left in arm a
  H1           = infl(nearest, nearest), pooled over cells
  H2           = truth accuracy of the arm picked with the held-out implementation minus that of
                 the arm picked with nearest; picks on even-position images, judged on odd ones.
"""

import numpy as np

CHANGES = ("rotate", "lowres")
ARMS = {
    "rotate": ("none", "nearest", "bilinear", "reference"),
    "lowres": ("none", "nearest", "bilinear", "reference"),
}
CANDIDATES = ("nearest", "bilinear", "reference")
PRIMARY = {"rotate": 15, "lowres": 0.25}
STRENGTHS = {"rotate": (5, 15, 30), "lowres": (0.5, 0.375, 0.25)}
TOOLS = {
    "rotate": ("nearest", "bilinear", "bicubic"),
    "lowres": ("nearest", "bilinear", "antialias", "bicubic_noaa"),
}
HELD_OUT = {"rotate": "bicubic", "lowres": "antialias"}
TRUTHS = ("reference", "orig_box")
SIGNS = {"rotate": (1, -1), "lowres": (1,)}


def expected_keys(datasets, nets):
    keys = []
    for d in datasets:
        for n in nets:
            for c in CHANGES:
                keys.append(f"{d}|{n}|{c}|0|+1|clean")
                for v in STRENGTHS[c]:
                    for s in SIGNS[c]:
                        for t in TOOLS[c] + TRUTHS:
                            keys.append(f"{d}|{n}|{c}|{v}|{s:+d}|{t}")
    return keys


def validate(scores, datasets, nets, n_seeds, n_images, unchanged_check=True):
    """Refuse incomplete or malformed results before any number is computed.

    unchanged_check=False only for smoke runs on random data, whose labels survive every change;
    there the changes are checked on pixels instead (r16_grid.check)."""
    want = expected_keys(datasets, nets)
    missing = [k for k in want if k not in scores]
    if missing:
        raise ValueError(f"{len(missing)} cells missing, e.g. {missing[:3]}")
    extra = sorted(set(scores) - set(want))
    if extra:
        raise ValueError(f"unexpected cells, e.g. {extra[:3]}")
    for k in want:
        d, _, c = k.split("|")[:3]
        x = scores[k]
        shape = (n_seeds, len(ARMS[c]), n_images[d])
        if x.shape != shape or x.dtype != bool:
            raise ValueError(
                f"{k}: shape {x.shape} dtype {x.dtype}, expected {shape} bool"
            )
    # a change that leaves every prediction as on clean images was probably not applied
    for d in datasets if unchanged_check else ():
        for n in nets:
            for c in CHANGES:
                clean = scores[f"{d}|{n}|{c}|0|+1|clean"]
                v = PRIMARY[c]
                for t in TOOLS[c] + TRUTHS:
                    if np.array_equal(scores[f"{d}|{n}|{c}|{v}|+1|{t}"], clean):
                        raise ValueError(f"{d} {n} {c} {v} {t}: identical to clean, change not applied?")  # fmt: skip


class Cell:
    """One dataset x network x change."""

    def __init__(self, scores, d, n, c):
        self.s, self.d, self.n, self.c = scores, d, n, c
        self.arms = ARMS[c]

    def acc(self, arm, tool, v=None):
        """(seed, image) accuracy in points; rotation averages the two directions."""
        v = PRIMARY[self.c] if v is None else v
        i = self.arms.index(arm)
        if tool == "clean":
            return 100.0 * self.s[f"{self.d}|{self.n}|{self.c}|0|+1|clean"][:, i]
        return np.mean([100.0 * self.s[f"{self.d}|{self.n}|{self.c}|{v}|{s:+d}|{tool}"][:, i] for s in SIGNS[self.c]], 0)  # fmt: skip

    def gain(self, arm, tool, v=None):
        return self.acc(arm, tool, v) - self.acc("none", tool, v)

    def inflation(self, arm, tool, truth, v=None):
        return self.gain(arm, tool, v) - self.gain(arm, truth, v)

    def excess_none(self, tool, truth, v=None):
        return self.acc("none", truth, v) - self.acc("none", tool, v)

    def excess_left(self, arm, tool, truth, v=None):
        return self.acc(arm, truth, v) - self.acc(arm, tool, v)

    def pick(self, tool, idx, v=None):
        """Arm among CANDIDATES with the highest mean accuracy over seeds on images idx; ties: first."""
        m = [self.acc(a, tool, v)[:, idx].mean() for a in CANDIDATES]
        return CANDIDATES[int(np.argmax(m))]

    def choice(self, truth, held=None, base="nearest", v=None):
        """(seed, judged image) truth accuracy of held's pick minus base's pick, and the picks."""
        held = HELD_OUT[self.c] if held is None else held
        n = self.s[f"{self.d}|{self.n}|{self.c}|0|+1|clean"].shape[2]
        even, odd = np.arange(0, n, 2), np.arange(1, n, 2)
        ph, pb = self.pick(held, even, v), self.pick(base, even, v)
        q = self.acc(ph, truth, v)[:, odd] - self.acc(pb, truth, v)[:, odd]
        return q, ph, pb


def cells(scores, datasets, nets):
    return [Cell(scores, d, n, c) for d in datasets for n in nets for c in CHANGES]


def intervals(per_cell, draws=20000, seed=20270103):
    """per_cell: list of (seed, image) arrays, pooled with equal weight over cells.

    Returns the pooled mean, a 95% bootstrap interval over images (seed means fixed, images
    resampled within each cell) and a 95% t interval over seeds (each seed's pooled value).
    """
    from scipy import stats

    rng = np.random.default_rng(seed)
    mean = float(np.mean([q.mean() for q in per_cell]))
    boot = np.zeros(draws)
    for q in per_cell:
        m = q.mean(0)
        boot += m[rng.integers(0, len(m), (draws, len(m)))].mean(1)
    boot /= len(per_cell)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    per_seed = np.mean([q.mean(1) for q in per_cell], 0)
    k = len(per_seed)
    se = per_seed.std(ddof=1) / np.sqrt(k)
    tq = stats.t.ppf(0.975, k - 1)
    return {"mean": mean, "img": (float(lo), float(hi)), "seed": (mean - tq * se, mean + tq * se), "per_seed": per_seed}  # fmt: skip


def passes(st):
    return st["img"][0] > 0 and st["seed"][0] > 0


def primary(scores, datasets, nets):
    """H1 and H2 under each truth, with the pass rule (both intervals above 0, under both truths)."""
    cs = cells(scores, datasets, nets)
    out = {}
    for truth in TRUTHS:
        h1 = [c.inflation("nearest", "nearest", truth) for c in cs]
        for c in cs:  # the identity of the definitions, on every cell
            lhs = c.inflation("nearest", "nearest", truth)
            rhs = c.excess_none("nearest", truth) - c.excess_left(
                "nearest", "nearest", truth
            )
            assert np.allclose(lhs, rhs), "inflation identity broken"
        out["H1", truth] = intervals(h1)
        out["H2", truth] = intervals([c.choice(truth)[0] for c in cs])
    for h in ("H1", "H2"):
        out[h, "pass"] = all(passes(out[h, t]) for t in TRUTHS)
    return out


def interaction(cell, a, b, v=None, truth="reference"):
    """[G(a, a) - G(b, a)] - [G(a, b) - G(b, b)] for arms trained with a and b, tested with each
    (the reference arm is tested with the truth). Equals the sum of the two directional losses."""
    t = {x: (truth if x == "reference" else x) for x in (a, b)}
    return (cell.gain(a, t[a], v) - cell.gain(b, t[a], v)) - (cell.gain(a, t[b], v) - cell.gain(b, t[b], v))  # fmt: skip


def report(scores, datasets, nets, n_seeds, matched=(), unchanged_check=True):
    """Everything registered: primary tests, then every secondary quantity. Prints and returns text."""
    n_img = {d: scores[f"{d}|{nets[0]}|rotate|0|+1|clean"].shape[2] for d in datasets}
    validate(scores, datasets, nets, n_seeds, n_img, unchanged_check)
    out = []

    def p(s=""):
        out.append(s)

    def fmt(st):
        return f"{st['mean']:+6.2f}  images [{st['img'][0]:+.2f}, {st['img'][1]:+.2f}]  seeds [{st['seed'][0]:+.2f}, {st['seed'][1]:+.2f}]"  # fmt: skip

    pr = primary(scores, datasets, nets)
    p(f"{len(datasets)} datasets x {len(nets)} networks x 2 changes = {len(datasets) * len(nets) * 2} cells; {n_seeds} seeds; test images {n_img}")  # fmt: skip
    p("PRIMARY (points; pooled over cells with equal weight; passes if both intervals lie above 0 under both truths)")  # fmt: skip
    for hyp, what in (("H1", "inflation of the nearest arm under nearest"), ("H2", "truth accuracy: held-out's pick minus nearest's pick")):  # fmt: skip
        for truth in TRUTHS:
            p(f"  {hyp} {what}, truth {truth:9s} {fmt(pr[hyp, truth])}")
        p(f"  {hyp}: {'PASS' if pr[hyp, 'pass'] else 'FAIL'}")
    cs = cells(scores, datasets, nets)
    p("\nPER CELL at the primary strength (reference | orig_box)")
    for c in cs:
        h1 = [c.inflation("nearest", "nearest", t).mean() for t in TRUTHS]
        h2 = [c.choice(t) for t in TRUTHS]
        p(f"  {c.d:10s} {c.n:8s} {c.c:6s}  H1 {h1[0]:+6.2f} | {h1[1]:+6.2f}   H2 {h2[0][0].mean():+6.2f} | {h2[1][0].mean():+6.2f}  (held-out picks {h2[0][1]}, nearest picks {h2[0][2]})")  # fmt: skip
    p("\nSPLIT of the inflation, truth reference: excess damage to none minus excess damage left in the arm")  # fmt: skip
    for c in cs:
        for v in STRENGTHS[c.c]:
            for arm in ("nearest", "bilinear"):
                e0, e1 = c.excess_none(arm, "reference", v).mean(), c.excess_left(arm, arm, "reference", v).mean()  # fmt: skip
                p(f"  {c.d:10s} {c.n:8s} {c.c:6s} {v:>5} {arm:8s} inflation {e0 - e1:+6.2f} = {e0:+6.2f} - {e1:+6.2f}")  # fmt: skip
    p("\nBOTH DIRECTIONS: loss nearest->bilinear = G(n,n) - G(n,b); loss bilinear->nearest = G(b,b) - G(b,n)")  # fmt: skip
    for c in cs:
        for v in STRENGTHS[c.c]:
            l1 = (
                c.gain("nearest", "nearest", v) - c.gain("nearest", "bilinear", v)
            ).mean()
            l2 = (
                c.gain("bilinear", "bilinear", v) - c.gain("bilinear", "nearest", v)
            ).mean()
            p(f"  {c.d:10s} {c.n:8s} {c.c:6s} {v:>5}  {l1:+6.2f}  {l2:+6.2f}  sum {l1 + l2:+6.2f}")  # fmt: skip
    p("\nALWAYS BILINEAR: truth accuracy of the held-out pick minus the bilinear pick (no direction predicted)")  # fmt: skip
    for truth in TRUTHS:
        st = intervals([c.choice(truth, base="bilinear")[0] for c in cs])
        p(f"  truth {truth:9s} {fmt(st)}")
    p(
        "\nNOT ANTIALIASED HELD-OUT (lower resolution): antialias's pick minus bicubic_noaa's pick"
    )
    low = [c for c in cs if c.c == "lowres"]
    for truth in TRUTHS:
        st = intervals([c.choice(truth, base="bicubic_noaa")[0] for c in low])
        p(f"  truth {truth:9s} {fmt(st)}  picks: {[c.choice(truth, base='bicubic_noaa')[2] for c in low]}")  # fmt: skip
    p(
        "\nDIFFICULTY-MATCHED PAIRS, listed in stage 2 before testing: interaction on the test images"
    )
    if not matched:
        p("  none listed")
    for d, change, v, a, b in matched:
        for n in nets:
            c = Cell(scores, d, n, change)
            p(
                f"  {d:10s} {n:8s} {change:6s} {v:>5} {a}/{b}: {interaction(c, a, b, v).mean():+6.2f}"
            )
    p("\nCLEAN ACCURACY per arm (mean of seeds)")
    for c in cs:
        p(f"  {c.d:10s} {c.n:8s} {c.c:6s} " + "  ".join(f"{a} {c.acc(a, 'clean').mean():.2f}" for a in c.arms))  # fmt: skip
    text = "\n".join(out)
    print(text)
    return text
