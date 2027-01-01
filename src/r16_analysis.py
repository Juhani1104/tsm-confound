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

    def regret(self, tool, truth, v=None):
        """(regret, pick): the truth's best arm minus tool's pick, on the judging half, seed means."""
        n = self.s[f"{self.d}|{self.n}|{self.c}|0|+1|clean"].shape[2]
        even, odd = np.arange(0, n, 2), np.arange(1, n, 2)
        pk = self.pick(tool, even, v)
        m = {a: self.acc(a, truth, v)[:, odd].mean() for a in CANDIDATES}
        return max(m.values()) - m[pk], pk


def cells(scores, datasets, nets):
    return [Cell(scores, d, n, c) for d in datasets for n in nets for c in CHANGES]


def _counts(rng, k, n):
    """(k, n): how often each of n images is drawn, in k draws of n with replacement."""
    idx = rng.integers(0, n, (k, n)) + (np.arange(k) * n)[:, None]
    return np.bincount(idx.ravel(), minlength=k * n).reshape(k, n).astype(float)


def _wmean(x, w, cnt):
    """x (..., seed, image) -> (..., k): means under seed counts w (k, seed) and image counts cnt."""
    return np.einsum("...sk,ks->...k", x @ cnt.T, w) / (w.sum(1) * cnt.sum(1))


def joint(cs, draws=20000, seed=20270103, chunk=500):
    """The registered bootstrap (experiments/31-grid.md, Primary tests): in each cell, seeds and
    images are resampled jointly with replacement; cells are pooled with equal weight.

    Returns {key: (draws,) pooled values}:
      ("H1", truth)                       inflation of nearest under nearest, all test images;
      ("choice", base, truth, repick)     truth accuracy of the held-out's pick minus base's pick on
                                          the resampled judging half. repick=True picks again on
                                          each draw's resampled picking half (the pick is part of
                                          the statistic); repick=False keeps the picks of the data.
    base is nearest (H2), bilinear, or bicubic_noaa (lower resolution only, 6 cells).
    """
    rng = np.random.default_rng(seed)
    bases = ("nearest", "bilinear", "bicubic_noaa")
    prep = []
    for c in cs:
        n = c.s[f"{c.d}|{c.n}|{c.c}|0|+1|clean"].shape[2]
        even, odd = np.arange(0, n, 2), np.arange(1, n, 2)
        held = HELD_OUT[c.c]
        tools = [held] + [b for b in bases if b in TOOLS[c.c]]
        prep.append({
            "n": (n, len(even), len(odd)),
            "h1": {t: c.inflation("nearest", "nearest", t) for t in TRUTHS},
            "pick": {u: np.stack([c.acc(a, u)[:, even] for a in CANDIDATES]) for u in tools},
            "judge": {t: np.stack([c.acc(a, t)[:, odd] for a in CANDIDATES]) for t in TRUTHS},
            "picks": {u: CANDIDATES.index(c.pick(u, even)) for u in tools},
            "held": held,
            "seeds": c.s[f"{c.d}|{c.n}|{c.c}|0|+1|clean"].shape[0],
        })  # fmt: skip
    out, cells_in = {}, {}
    for t in TRUTHS:
        out["H1", t] = np.zeros(draws)
        cells_in["H1", t] = len(cs)
        for b in bases:
            k = sum(b in p["pick"] for p in prep)
            if not k:  # e.g. bicubic_noaa among rotation cells only
                continue
            for r in (True, False):
                out["choice", b, t, r] = np.zeros(draws)
                cells_in["choice", b, t, r] = k
    for s0 in range(0, draws, chunk):
        k = min(chunk, draws - s0)
        sl, rows = slice(s0, s0 + k), np.arange(k)
        for p in prep:
            n_all, n_even, n_odd = p["n"]
            w = rng.multinomial(p["seeds"], [1 / p["seeds"]] * p["seeds"], k).astype(
                float
            )
            c_all, c_even, c_odd = _counts(rng, k, n_all), _counts(rng, k, n_even), _counts(rng, k, n_odd)  # fmt: skip
            for t in TRUTHS:
                out["H1", t][sl] += _wmean(p["h1"][t], w, c_all)
            judged = {
                t: _wmean(p["judge"][t], w, c_odd) for t in TRUTHS
            }  # (candidate, k)
            again = {u: _wmean(x, w, c_even).argmax(0) for u, x in p["pick"].items()}
            for b in bases:
                if b not in p["pick"]:
                    continue
                for t in TRUTHS:
                    j = judged[t]
                    out["choice", b, t, False][sl] += (
                        j[p["picks"][p["held"]]] - j[p["picks"][b]]
                    )
                    out["choice", b, t, True][sl] += (
                        j[again[p["held"]], rows] - j[again[b], rows]
                    )
    return {key: v / cells_in[key] for key, v in out.items()}


def ci(draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def intervals(per_cell, draws=20000, seed=20270103):
    """per_cell: list of (seed, image) arrays, pooled with equal weight over cells.

    Returns the pooled mean, a 95% bootstrap interval over images (seed means fixed, images
    resampled within each cell) and a 95% t interval over seeds (each seed's pooled value).
    These two intervals were the report's first version; the registered interval is joint().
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
    """The registered rule: the joint 95% interval lies above 0. For H2 this must hold with the
    picks redone in each draw and with the picks held fixed. A result without the joint interval
    is refused rather than passed."""
    keys = [k for k in ("joint", "joint_fixed") if k in st]
    if not keys:
        raise KeyError("no joint interval: passes() needs primary()'s output")
    return all(st[k][0] > 0 for k in keys)


def passes_separate(st):
    """The first version's rule: the image interval and the seed interval both lie above 0."""
    return st["img"][0] > 0 and st["seed"][0] > 0


def primary(scores, datasets, nets, draws=20000):
    """H1 and H2 under each truth, with the pass rule (above 0 under both truths). Also returns the
    joint bootstrap draws under "boot", for the secondary choices."""
    cs = cells(scores, datasets, nets)
    boot = joint(cs, draws)
    out = {"boot": boot}
    for truth in TRUTHS:
        h1 = [c.inflation("nearest", "nearest", truth) for c in cs]
        for c in cs:  # the identity of the definitions, on every cell
            lhs = c.inflation("nearest", "nearest", truth)
            rhs = c.excess_none("nearest", truth) - c.excess_left(
                "nearest", "nearest", truth
            )
            assert np.allclose(lhs, rhs), "inflation identity broken"
        out["H1", truth] = intervals(h1, draws) | {"joint": ci(boot["H1", truth])}
        out["H2", truth] = intervals([c.choice(truth)[0] for c in cs], draws) | {
            "joint": ci(boot["choice", "nearest", truth, True]),
            "joint_fixed": ci(boot["choice", "nearest", truth, False]),
        }
    for h in ("H1", "H2"):
        out[h, "pass"] = all(passes(out[h, t]) for t in TRUTHS)
        out[h, "pass_separate"] = all(passes_separate(out[h, t]) for t in TRUTHS)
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

    def iv(x):
        return f"[{x[0]:+.2f}, {x[1]:+.2f}]"

    def first(st):
        return f"first version: images {iv(st['img'])}, seeds {iv(st['seed'])}"

    pr = primary(scores, datasets, nets)
    boot = pr["boot"]
    cs = cells(scores, datasets, nets)
    p(f"{len(datasets)} datasets x {len(nets)} networks x 2 changes = {len(datasets) * len(nets) * 2} cells; {n_seeds} seeds; test images {n_img}")  # fmt: skip
    p("Accuracies in points. Rotation averages +/- the angle per image. Cells pooled with equal weight.")  # fmt: skip
    p("\nPRIMARY. Registered interval: 95%, seeds and images resampled jointly within each cell, 20,000 draws,")  # fmt: skip
    p("seed 20270103. A test passes if the interval lies above 0 under both truths; H2 must pass with the")  # fmt: skip
    p("picks redone in each draw and with the picks held fixed. The first version of this report gave two")  # fmt: skip
    p("separate intervals instead (images with seed means fixed; t over seeds); they are kept for comparison.")  # fmt: skip
    for truth in TRUTHS:
        st = pr["H1", truth]
        p(f"  H1 inflation of the nearest arm under nearest, truth {truth:9s} {st['mean']:+6.2f}  joint {iv(st['joint'])}   ({first(st)})")  # fmt: skip
    p(f"  H1: {'PASS' if pr['H1', 'pass'] else 'FAIL'}   (first version's rule: {'PASS' if pr['H1', 'pass_separate'] else 'FAIL'})")  # fmt: skip
    for truth in TRUTHS:
        st = pr["H2", truth]
        p(f"  H2 held-out's pick minus nearest's pick, truth {truth:9s} {st['mean']:+6.2f}  joint, picks redone {iv(st['joint'])}, picks fixed {iv(st['joint_fixed'])}   ({first(st)})")  # fmt: skip
    p(f"  H2: {'PASS' if pr['H2', 'pass'] else 'FAIL'}   (first version's rule: {'PASS' if pr['H2', 'pass_separate'] else 'FAIL'})")  # fmt: skip

    p("\nPER CELL at the primary strength (reference | orig_box)")
    for c in cs:
        h1 = [c.inflation("nearest", "nearest", t).mean() for t in TRUTHS]
        h2 = [c.choice(t) for t in TRUTHS]
        p(f"  {c.d:10s} {c.n:8s} {c.c:6s}  H1 {h1[0]:+6.2f} | {h1[1]:+6.2f}   H2 {h2[0][0].mean():+6.2f} | {h2[1][0].mean():+6.2f}  (held-out picks {h2[0][1]}, nearest picks {h2[0][2]})")  # fmt: skip
    p("\nSPREAD of the per-cell values over the 12 cells: mean, SD, min, max")
    for truth in TRUTHS:
        for name, f in (("H1", lambda c, t: c.inflation("nearest", "nearest", t).mean()), ("H2", lambda c, t: c.choice(t)[0].mean())):  # fmt: skip
            v = np.array([f(c, truth) for c in cs])
            p(f"  {name} truth {truth:9s} {v.mean():+6.2f}  SD {v.std(ddof=1):5.2f}  min {v.min():+6.2f}  max {v.max():+6.2f}  cells above 0: {int((v > 0).sum())} of {len(v)}")  # fmt: skip

    p("\nBY CHANGE: pooled over the 6 cells of each change, registered interval (H2: picks redone | fixed)")  # fmt: skip
    for ch in CHANGES:
        sub = [c for c in cs if c.c == ch]
        b = joint(sub)
        for truth in TRUTHS:
            h1 = np.mean([c.inflation("nearest", "nearest", truth).mean() for c in sub])
            h2 = np.mean([c.choice(truth)[0].mean() for c in sub])
            p(f"  {ch:6s} truth {truth:9s} H1 {h1:+6.2f} {iv(ci(b['H1', truth]))}   H2 {h2:+6.2f} {iv(ci(b['choice', 'nearest', truth, True]))} | {iv(ci(b['choice', 'nearest', truth, False]))}")  # fmt: skip

    p("\nPICKS AND REGRET per cell, primary strength: each implementation picks on the even half; regret =")  # fmt: skip
    p("truth's best arm minus the picked arm, on the odd half (reference | orig_box)")
    for c in cs:
        parts = []
        for u in (HELD_OUT[c.c], "nearest", "bilinear") + (("bicubic_noaa",) if c.c == "lowres" else ()):  # fmt: skip
            r = [c.regret(u, t) for t in TRUTHS]
            parts.append(f"{u} -> {r[0][1]} {r[0][0]:.2f} | {r[1][0]:.2f}")
        p(f"  {c.d:10s} {c.n:8s} {c.c:6s}  " + ";  ".join(parts))

    p("\nS MATRIX: accuracy of every arm (mean of seeds) under every implementation and truth, every strength")  # fmt: skip
    for c in cs:
        p(f"  {c.d} {c.n} {c.c}: clean " + "  ".join(f"{a} {c.acc(a, 'clean').mean():.2f}" for a in c.arms))  # fmt: skip
        for v in STRENGTHS[c.c]:
            cols = TOOLS[c.c] + TRUTHS
            p(f"    {v:>5}  " + "".join(f"{t:>14s}" for t in cols))
            for a in c.arms:
                p(
                    f"      {a:9s}"
                    + "".join(f"{c.acc(a, t, v).mean():14.2f}" for t in cols)
                )

    p(
        "\nINFLATION of every arm under every implementation, every strength, both truths:"
    )
    p(
        "inflation = excess damage to none - excess damage left in the arm. Negative values are kept."
    )
    for truth in TRUTHS:
        p(f"  truth {truth}")
        for c in cs:
            for v in STRENGTHS[c.c]:
                for a in CANDIDATES:
                    parts = []
                    for t in TOOLS[c.c]:
                        e0, e1 = c.excess_none(t, truth, v).mean(), c.excess_left(a, t, truth, v).mean()  # fmt: skip
                        parts.append(f"{t} {e0 - e1:+6.2f} = {e0:+6.2f} - {e1:+6.2f}")
                    p(f"    {c.d:10s} {c.n:8s} {c.c:6s} {v:>5} {a:9s} " + ";  ".join(parts))  # fmt: skip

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
        p(f"  truth {truth:9s} {st['mean']:+6.2f}  joint, picks redone {iv(ci(boot['choice', 'bilinear', truth, True]))}, picks fixed {iv(ci(boot['choice', 'bilinear', truth, False]))}   ({first(st)})")  # fmt: skip
    p("\nNOT ANTIALIASED HELD-OUT (lower resolution, 6 cells): antialias's pick minus bicubic_noaa's pick")  # fmt: skip
    low = [c for c in cs if c.c == "lowres"]
    for truth in TRUTHS:
        st = intervals([c.choice(truth, base="bicubic_noaa")[0] for c in low])
        p(f"  truth {truth:9s} {st['mean']:+6.2f}  joint, picks redone {iv(ci(boot['choice', 'bicubic_noaa', truth, True]))}, picks fixed {iv(ci(boot['choice', 'bicubic_noaa', truth, False]))}   ({first(st)})  picks: {[c.choice(truth, base='bicubic_noaa')[2] for c in low]}")  # fmt: skip

    p("\nDIFFICULTY-MATCHED PAIRS, listed in stage 2 before testing (none's damage within 1 point on cal,")  # fmt: skip
    p("ResNet-50 seed 0; the same list for both networks). Interaction on the test images, and none's damage")  # fmt: skip
    p("(clean minus changed) under each implementation of the pair on the test images.")
    if not matched:
        p("  none listed")
    held = 0
    for d, change, v, a, b in matched:
        for n in nets:
            c = Cell(scores, d, n, change)
            cl = c.acc("none", "clean").mean()
            da, db = cl - c.acc("none", a, v).mean(), cl - c.acc("none", b, v).mean()
            held += abs(da - db) < 1
            p(f"  {d:10s} {n:8s} {change:6s} {v:>5} {a}/{b}: interaction {interaction(c, a, b, v).mean():+6.2f}   none's damage {da:.2f} / {db:.2f} (difference {da - db:+.2f})")  # fmt: skip
    if matched:
        p(f"  none's damage still within 1 point on the test images: {held} of {len(matched) * len(nets)}")  # fmt: skip
    p("  Not estimable (no matched pair at that change and strength):")
    for d in datasets:
        for change in CHANGES:
            for v in STRENGTHS[change]:
                if not any(m[:3] == (d, change, v) for m in matched):
                    p(f"    {d} {change} {v}")

    p("\nCLEAN ACCURACY per arm (mean of seeds)")
    for c in cs:
        p(f"  {c.d:10s} {c.n:8s} {c.c:6s} " + "  ".join(f"{a} {c.acc(a, 'clean').mean():.2f}" for a in c.arms))  # fmt: skip
    text = "\n".join(out)
    print(text)
    return text
