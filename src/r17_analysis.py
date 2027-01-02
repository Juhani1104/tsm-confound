"""Experiment 32: the registered quantities and tests, from a file of scores. Numpy only.

Scores: {key: (seed, arm, image) bool}, key = f"{dataset}|{net}|zoom|{s:g}|{path}".
  s < 1 is zoom out, s > 1 zoom in; the clean image is s = 1, path "clean", and `orig_box` at
  s = 1 is that truth's own baseline. `lowpass` equals `nearest` at s >= 1 and is not scored there.
Meta: f"meta|{dataset}|test_sha256" (the SHA-256 of the test list's names, one per line) and
  f"meta|{dataset}|short_side" (the original's short side, per test image).
Arms are ARMS. Definitions and rules: experiments/32-zoom.md. With n = nearest, l = lowpass,
r = reference, T a truth, accuracies S in points:
  cost(a)      = S(r, T) - S(a, T)
  infl(a)      = [S(a, nearest) - S(none, nearest)] - [S(a, T) - S(none, T)]
  diff         = cost(n) at zoom out v - cost(n) at zoom in 1.5, per seed and image
  alias        = S(l, T) - S(n, T)
  choice(t, u) = truth accuracy of t's pick minus u's pick, cross-fitted among n, l, r
  gap(t)       = choice(T, t): the truth's own pick minus t's pick
Primary: two steps (zoom out 0.25, then 0.375 if all three families pass), Holm over the
families H3-cost, H3-alias and H3-choice at one-sided 0.025 in each step.
"""

import numpy as np

ARMS = ("none", "nearest", "lowpass", "reference")
CANDIDATES = ARMS[1:]  # picks: ties go to the first
OUT, IN = (0.5, 0.375, 0.25), (1.25, 1.5, 2.0)
STEPS, V_IN = (0.25, 0.375), 1.5
TOOLS_OUT = ("nearest", "lowpass", "bilinear", "antialias", "resize_noaa")
TOOLS_IN = ("nearest", "bilinear", "bicubic")
TRUTHS = ("reference", "orig_box")
HELD = {"out": "antialias", "in": "bicubic"}
FAMILIES = ("cost", "alias", "choice")
MARGIN, ALPHA = 1.0, 0.025
DRAWS, SEED = 20000, 20270201
KIND = {"cost_out": "pos", "diff": "pos", "alias": "pos", "choice": "pos", "infl_in": "pos", "cost_in": "equiv", "gap_in": "below"}  # fmt: skip


def key(d, n, s, path):
    return f"{d}|{n}|zoom|{s:g}|{path}"


def paths(s):
    return (TOOLS_OUT if s < 1 else TOOLS_IN) + TRUTHS


def expected_keys(datasets, nets):
    keys = []
    for d in datasets:
        for n in nets:
            keys += [key(d, n, 1, "clean"), key(d, n, 1, "orig_box")]
            keys += [key(d, n, s, p) for s in OUT + IN for p in paths(s)]
    return keys


def test_sha(names):
    """SHA-256 of a test list: its names, one per line, UTF-8."""
    import hashlib

    return hashlib.sha256("".join(f"{x}\n" for x in names).encode()).hexdigest()


def validate(scores, datasets, nets, n_seeds, n_images, sha=None, unchanged_check=True):
    """Refuse incomplete or malformed scores. n_images: {dataset: count}; sha: {dataset: SHA-256
    of the test list}, compared with the scores' meta key when given."""
    miss = [k for k in expected_keys(datasets, nets) if k not in scores]
    if miss:
        raise ValueError(f"{len(miss)} keys missing, e.g. {miss[:3]}")
    for k in expected_keys(datasets, nets):
        x, d = scores[k], k.split("|")[0]
        if x.dtype != bool or x.shape != (n_seeds, len(ARMS), n_images[d]):
            raise ValueError(f"{k}: {x.dtype} {x.shape}, expected bool {(n_seeds, len(ARMS), n_images[d])}")  # fmt: skip
    for d in datasets:
        if sha is not None and str(scores.get(f"meta|{d}|test_sha256")) != sha[d]:
            raise ValueError(f"{d}: the scores' test list does not match the registered list")  # fmt: skip
        k = np.asarray(scores.get(f"meta|{d}|short_side", []))
        if k.shape != (n_images[d],):
            raise ValueError(f"{d}: short sides missing or of the wrong length")
        if unchanged_check:
            for n in nets:
                clean = scores[key(d, n, 1, "clean")]
                same = [(s, p) for s in OUT + IN for p in paths(s) if np.array_equal(scores[key(d, n, s, p)], clean)]  # fmt: skip
                if same:
                    raise ValueError(
                        f"{d} {n}: scores identical to clean for {same[:3]}"
                    )


class Cell:
    """One dataset x network."""

    def __init__(self, scores, d, n):
        self.s, self.d, self.n = scores, d, n
        self.m = scores[key(d, n, 1, "clean")].shape[2]

    def acc(self, arm, path, s):
        """(seed, image) accuracy in points."""
        if path == "clean":
            s = 1
        if path == "lowpass" and s >= 1:
            path = "nearest"
        return 100.0 * self.s[key(self.d, self.n, s, path)][:, ARMS.index(arm)]

    def cost(self, arm, truth, s):
        return self.acc("reference", truth, s) - self.acc(arm, truth, s)

    def infl(self, arm, truth, s, tool="nearest"):
        g_tool = self.acc(arm, tool, s) - self.acc("none", tool, s)
        return g_tool - (self.acc(arm, truth, s) - self.acc("none", truth, s))

    def alias(self, truth, s):
        return self.acc("lowpass", truth, s) - self.acc("nearest", truth, s)

    def pick(self, path, idx, s):
        """Arm among CANDIDATES with the highest mean accuracy over seeds on images idx."""
        m = [self.acc(a, path, s)[:, idx].mean() for a in CANDIDATES]
        return CANDIDATES[int(np.argmax(m))]

    def crossfit(self, held, base, truth, s):
        """(seed, image) truth accuracy of held's pick minus base's pick, cross-fitted: picks on
        even-position images judged on odd ones, and the reverse. held == "truth": the truth
        picks. Returns the array and the picks {judged half: (held's, base's)}."""
        even, odd = np.arange(0, self.m, 2), np.arange(1, self.m, 2)
        out = np.empty((self.acc("none", "clean", 1).shape[0], self.m))
        picks = {}
        for name, pick_on, judge_on in (("odd", even, odd), ("even", odd, even)):
            ph = self.pick(truth if held == "truth" else held, pick_on, s)
            pb = self.pick(base, pick_on, s)
            out[:, judge_on] = self.acc(ph, truth, s)[:, judge_on] - self.acc(pb, truth, s)[:, judge_on]  # fmt: skip
            picks[name] = (ph, pb)
        return out, picks


def components(cell, truth):
    """{name: (seed, image) array}: the picks-fixed primary components of one cell and truth."""
    out = {}
    c_in = cell.cost("nearest", truth, V_IN)
    for v in STEPS:
        c = cell.cost("nearest", truth, v)
        out[f"cost_out@{v:g}"] = c
        out[f"diff@{v:g}"] = c - c_in
        out[f"alias@{v:g}"] = cell.alias(truth, v)
        out[f"choice@{v:g}"] = cell.crossfit(HELD["out"], "nearest", truth, v)[0]
    out["infl_in"] = cell.infl("nearest", truth, V_IN)
    out["cost_in"] = c_in
    out["gap_in"] = cell.crossfit("truth", "nearest", truth, V_IN)[0]
    return out


def _redone_inputs(cell, truth):
    """{name: (held, base, judge)}: candidates' (seed, image) accuracies for picks redone per draw."""
    arr = lambda p, s: np.stack([cell.acc(a, p, s) for a in CANDIDATES])  # noqa: E731
    out = {f"choice@{v:g}": (arr(HELD["out"], v), arr("nearest", v), arr(truth, v)) for v in STEPS}  # fmt: skip
    out["gap_in"] = (arr(truth, V_IN), arr("nearest", V_IN), arr(truth, V_IN))
    return out


def _draw(rng, s, m, k):
    """k draws: seed counts (k, s) and image counts (k, m), each with replacement."""
    w = rng.multinomial(s, [1 / s] * s, k).astype(float)
    idx = rng.integers(0, m, (k, m)) + (np.arange(k) * m)[:, None]
    cnt = np.bincount(idx.ravel(), minlength=k * m).reshape(k, m).astype(float)
    return w, cnt


def _wsum(x, w, cnt):
    """x (a, seed, image) -> (a, k): sums weighted by seed counts w (k, seed), image counts cnt."""
    a, s, m = x.shape
    y = (x.reshape(a * s, m) @ cnt.T).reshape(a, s, -1)
    return np.einsum("ask,ks->ak", y, w)


def joint(scores, datasets, nets, draws=DRAWS, seed=SEED, chunk=500, shared=True):
    """Bootstrap draws of every primary component, pooled over cells with equal weight.
    shared (registered): per dataset one draw of seeds and one of images, used by both networks,
    every component and both truths. shared=False: experiment 31's version, each cell its own.
    Returns {(name, truth): draws}; choices also as (name + "|redone", truth), picks redone."""
    rng = np.random.default_rng(seed)
    ncell = len(datasets) * len(nets)
    out = {}
    for d in datasets:
        prep = []
        for n in nets:
            cell = Cell(scores, d, n)
            for t in TRUTHS:
                comp = components(cell, t)
                prep.append((t, list(comp), np.stack(list(comp.values())), _redone_inputs(cell, t)))  # fmt: skip
        s, m = prep[0][2].shape[1:]
        halves = (np.arange(m) % 2 == 0, np.arange(m) % 2 == 1)
        for k0 in range(0, draws, chunk):
            k = min(chunk, draws - k0)
            if shared:
                w, cnt = _draw(rng, s, m, k)
            for i, (t, names, x, red) in enumerate(prep):
                if (
                    not shared and i % len(TRUTHS) == 0
                ):  # a new cell; its truths share a draw
                    w, cnt = _draw(rng, s, m, k)
                tot = w.sum(1) * cnt.sum(1)
                for name, row in zip(names, _wsum(x, w, cnt) / tot):
                    out.setdefault((name, t), np.zeros(draws))[k0 : k0 + k] += (
                        row / ncell
                    )
                for name, (held, base, judge) in red.items():
                    val = np.zeros(k)
                    for pick_on, judge_on in ((halves[0], halves[1]), (halves[1], halves[0])):  # fmt: skip
                        cp, cj = cnt * pick_on, cnt * judge_on
                        ph, pb = (
                            _wsum(held, w, cp).argmax(0),
                            _wsum(base, w, cp).argmax(0),
                        )
                        j = _wsum(judge, w, cj)
                        val += j[ph, np.arange(k)] - j[pb, np.arange(k)]
                    out.setdefault((name + "|redone", t), np.zeros(draws))[k0 : k0 + k] += val / tot / ncell  # fmt: skip
    return out


def estimates(scores, datasets, nets):
    """Point estimates {(name, truth): value}, equal weight over cells."""
    est = {}
    for d in datasets:
        for n in nets:
            cell = Cell(scores, d, n)
            for t in TRUTHS:
                for name, x in components(cell, t).items():
                    est[name, t] = est.get((name, t), 0.0) + x.mean() / (len(datasets) * len(nets))  # fmt: skip
    return est


def pval(kind, draws, margin=MARGIN):
    """One-sided bootstrap p-value: the share of draws on the failing side of the bound."""
    if kind == "pos":
        return float(np.mean(draws <= 0))
    if kind == "equiv":
        return float(max(np.mean(draws >= margin), np.mean(draws <= -margin)))
    if kind == "below":
        return float(np.mean(draws >= margin))
    raise ValueError(kind)


def kind_of(name):
    return KIND[name.split("@")[0].split("|")[0]]


def family_members(v):
    """{family: component names} at zoom-out strength v (the zoom-in ones are shared)."""
    return {
        "cost": [f"cost_out@{v:g}", "infl_in", "cost_in", f"diff@{v:g}"],
        "alias": [f"alias@{v:g}"],
        "choice": [f"choice@{v:g}", f"choice@{v:g}|redone", "gap_in", "gap_in|redone"],
    }


def family_p(draws, v, margin=MARGIN):
    """{family: largest component p-value} over components, truths and pick versions."""
    return {f: max(pval(kind_of(c), draws[c, t], margin) for c in cs for t in TRUTHS) for f, cs in family_members(v).items()}  # fmt: skip


def holm(p, alpha=ALPHA):
    """{family: p} -> the families confirmed by Holm (strict: p < alpha / remaining)."""
    ok = set()
    for i, (f, q) in enumerate(sorted(p.items(), key=lambda kv: (kv[1], kv[0]))):
        if not q < alpha / (len(p) - i):
            break
        ok.add(f)
    return ok


def two_step(p1, p2, alpha=ALPHA):
    """Step 1: Holm at 0.25. Step 2: Holm at 0.375, only if all families pass step 1.
    Returns (confirmed in step 1, confirmed in step 2 or None when step 2 is not tested)."""
    s1 = holm(p1, alpha)
    return s1, (holm(p2, alpha) if s1 == set(p1) else None)


def classify(name, draws, margin=MARGIN):
    """A component's verdict: pass, contradicted (the 95% interval wholly on the wrong side), or
    not shown."""
    k = kind_of(name)
    if pval(k, draws, margin) < ALPHA:
        return "pass"
    lo, hi = np.percentile(draws, [2.5, 97.5])
    wrong = {"pos": hi < 0, "equiv": lo > margin or hi < -margin, "below": lo > margin}[
        k
    ]
    return "contradicted" if wrong else "not shown"


def primary(scores, datasets, nets, draws=DRAWS, margin=MARGIN, shared=True, boot=None):
    """Everything the primary tests need: estimates, draws, p-values and both steps' verdicts."""
    est = estimates(scores, datasets, nets)
    boot = joint(scores, datasets, nets, draws, shared=shared) if boot is None else boot
    p = {v: family_p(boot, v, margin) for v in STEPS}
    s1, s2 = two_step(p[STEPS[0]], p[STEPS[1]])
    return {
        "est": est,
        "boot": boot,
        "p": p,
        "step1": s1,
        "step2": s2,
        "margin": margin,
    }


def family_status(res, f, v):
    """confirmed / meets every bound, not confirmed by Holm / not confirmed / not tested."""
    step = res["step1"] if v == STEPS[0] else res["step2"]
    if step is None:
        return "not tested (a family failed step 1)"
    if f in step:
        return "confirmed"
    if res["p"][v][f] < ALPHA:
        return "meets every bound, not confirmed by Holm"
    return "not confirmed"


# ---------------------------------------------------------------------------------------------
# report


def report(scores, datasets, nets, n_seeds, n_images, sha=None, draws=DRAWS, unchanged_check=True, secondary_draws=2000):  # fmt: skip
    """The full report: primary tests, then every registered secondary result."""
    validate(scores, datasets, nets, n_seeds, n_images, sha, unchanged_check)
    lines = []
    p = lines.append
    res = primary(scores, datasets, nets, draws)
    est, boot = res["est"], res["boot"]

    def iv(name, t):
        lo, hi = np.percentile(boot[name, t], [2.5, 97.5])
        return f"{est.get((name.split('|')[0], t), float('nan')):+6.2f} [{lo:+.2f}, {hi:+.2f}]"

    p(
        "EXPERIMENT 32: zoom. Points of accuracy; pooled over cells with equal weight; 95% intervals"
    )
    p(f"from {draws} bootstrap draws (seeds and images resampled per dataset, shared by both networks).")  # fmt: skip
    p(f"Cells: {len(datasets)} datasets x {len(nets)} networks, {n_seeds} seeds; test images {n_images}.")  # fmt: skip
    p(
        "\nPRIMARY (registered): two steps, Holm over three families at one-sided 0.025 in each"
    )
    for v in STEPS:
        p(f"\n  Step {STEPS.index(v) + 1}: zoom out {v:g}; zoom in {V_IN:g}")
        for f, cs in family_members(v).items():
            p(
                f"    H3-{f}: family p {res['p'][v][f]:.5f} -> {family_status(res, f, v).upper()}"
            )
            for c in cs:
                row = "  ".join(f"{t} {iv(c, t)} p {pval(kind_of(c), boot[c, t]):.5f} {classify(c, boot[c, t])}" for t in TRUTHS)  # fmt: skip
                p(f"      {c:22s} ({kind_of(c):5s}) {row}")
    p(f"\n  Confirmed in step 1 (0.25): {sorted(res['step1']) or 'none'}")
    p(f"  Confirmed in step 2 (0.375): {'not tested' if res['step2'] is None else (sorted(res['step2']) or 'none')}")  # fmt: skip
    for m in (0.5, 2.0):
        r2 = primary(scores, datasets, nets, draws, margin=m, boot=boot)
        p(f"  Margin sensitivity (does not count), margin {m:g}: step 1 {sorted(r2['step1']) or 'none'}; step 2 {'not tested' if r2['step2'] is None else sorted(r2['step2'])}")  # fmt: skip
    ind = primary(scores, datasets, nets, draws, shared=False)
    p(f"  Sensitivity, cells resampled independently (experiment 31's version): step 1 {sorted(ind['step1']) or 'none'}; step 2 {'not tested' if ind['step2'] is None else sorted(ind['step2'])}")  # fmt: skip
    for v in STEPS:
        p(f"    {v:g}: " + "  ".join(f"{f} p {ind['p'][v][f]:.5f}" for f in FAMILIES))

    cells = [Cell(scores, d, n) for d in datasets for n in nets]
    nc = len(cells)

    def pooled(fn):
        return sum(fn(c).mean() for c in cells) / nc

    p("\nSECONDARY (all registered; none counts for a primary test)")
    p("\nS: accuracy, pooled, for every arm (columns), implementation and strength")
    p(f"  {'':24s}" + "".join(f"{a:>10s}" for a in ARMS))
    p(f"  {'clean':24s}" + "".join(f"{pooled(lambda c, a=a: c.acc(a, 'clean', 1)):10.2f}" for a in ARMS))  # fmt: skip
    p(f"  {'orig_box at s=1':24s}" + "".join(f"{pooled(lambda c, a=a: c.acc(a, 'orig_box', 1)):10.2f}" for a in ARMS))  # fmt: skip
    for s in OUT + IN:
        for path in paths(s):
            p(f"  {f'{s:g} {path}':24s}" + "".join(f"{pooled(lambda c, a=a, path=path, s=s: c.acc(a, path, s)):10.2f}" for a in ARMS))  # fmt: skip
    for d in datasets:
        for kk in ("clean",) + TRUTHS:
            pix = scores.get(f"meta|{d}|s1_pixel|{kk}")
            if pix is not None:
                p(f"  s = 1 baseline, {d} {kk}: mean absolute pixel difference from clean {float(pix):.3f}")  # fmt: skip

    p(
        "\nCOST, INFLATION AND ALIAS at every strength (pooled; cost and alias: intervals from"
    )
    p(f"{secondary_draws} draws, resampled as the primary tests)")
    sec = _secondary_boot(scores, datasets, nets, secondary_draws)
    for t in TRUTHS:
        for s in OUT + IN:
            row = [f"cost(n) {_iv(sec, ('cost', 'nearest', t, s))}"]
            if s < 1:
                row += [f"cost(l) {_iv(sec, ('cost', 'lowpass', t, s))}", f"alias {_iv(sec, ('alias', '', t, s))}"]  # fmt: skip
            row += [f"infl(n) {pooled(lambda c, t=t, s=s: c.infl('nearest', t, s)):+.2f}", f"infl(r) {pooled(lambda c, t=t, s=s: c.infl('reference', t, s)):+.2f}"]  # fmt: skip
            if s < 1:
                row.append(f"infl(l) measured with lowpass {pooled(lambda c, t=t, s=s: c.infl('lowpass', t, s, 'lowpass')):+.2f}")  # fmt: skip
            p(f"  {t:9s} {s:<5g} " + "  ".join(row))
        for v in OUT:
            a_, c_ = (
                pooled(lambda c, t=t, v=v: c.alias(t, v)),
                pooled(lambda c, t=t, v=v: c.cost("nearest", t, v)),
            )
            p(f"  {t:9s} share of cost(n) the filter removes at {v:g}: alias {a_:+.2f} / cost {c_:+.2f}" + (f" = {a_ / c_:.2f}" if c_ > 0 else " (cost not positive: not a share)"))  # fmt: skip
        sym = pooled(
            lambda c, t=t: c.cost("nearest", t, 0.5) - c.cost("nearest", t, 2.0)
        )
        p(f"  {t:9s} symmetric pair: cost(n) at 0.5 minus cost(n) at 2 = {sym:+.2f}")

    p(
        "\nIDENTITY S(a, t) - S(r, t) = D - cost, D = infl(a) - infl(r), on every point; loss of"
    )
    p(
        "the two-arm choice: max(cost, 0) when t prefers a, max(-cost, 0) when it prefers r"
    )
    worst, rows = 0.0, []
    for c in cells:
        for t in TRUTHS:
            for s in OUT + IN:
                for tool in paths(s)[: -len(TRUTHS)]:
                    for a in ("nearest", "lowpass"):
                        if a == "lowpass" and s >= 1:
                            continue
                        margin_ = (
                            c.acc(a, tool, s) - c.acc("reference", tool, s)
                        ).mean()
                        dd = (
                            c.infl(a, t, s, tool) - c.infl("reference", t, s, tool)
                        ).mean()
                        cost = c.cost(a, t, s).mean()
                        worst = max(worst, abs(margin_ - (dd - cost)))
                        loss = max(cost, 0) if margin_ > 0 else max(-cost, 0)
                        rows.append((c.d, c.n, t, s, tool, a, margin_, dd, cost, loss))
    p(f"  largest violation of the identity: {worst:.2e}; points {len(rows)}")
    for t in TRUTHS:
        for s in OUT + IN:
            sel = [r for r in rows if r[2] == t and r[3] == s and r[4] == "nearest" and r[5] == "nearest"]  # fmt: skip
            pref = sum(r[6] > 0 for r in sel)
            p(f"  {t:9s} {s:<5g} nearest prefers the nearest arm in {pref} of {len(sel)} cells; mean loss {np.mean([r[9] for r in sel]):.2f}")  # fmt: skip

    p(
        "\nCHOICES at every strength (cross-fitted, picks from the data; picks listed per cell as"
    )
    p("held/base on the odd half, then on the even half)")
    for t in TRUTHS:
        for s in OUT + IN:
            pairs = [(HELD["out"], "nearest"), ("antialias", "resize_noaa"), (HELD["out"], "bilinear")] if s < 1 else [(HELD["in"], "nearest"), (HELD["in"], "bilinear")]  # fmt: skip
            for held, base in pairs:
                vals = [c.crossfit(held, base, t, s) for c in cells]
                pk = "; ".join(f"{c.d[:4]}-{c.n[:3]} {x[1]['odd'][0][:3]}/{x[1]['odd'][1][:3]},{x[1]['even'][0][:3]}/{x[1]['even'][1][:3]}" for c, x in zip(cells, vals))  # fmt: skip
                p(f"  {t:9s} {s:<5g} {held} minus {base}: {np.mean([x[0].mean() for x in vals]):+.2f} | {pk}")  # fmt: skip
            gaps = {tool: np.mean([c.crossfit("truth", tool, t, s)[0].mean() for c in cells]) for tool in paths(s)[: -len(TRUTHS)]}  # fmt: skip
            p(f"  {t:9s} {s:<5g} gap of each implementation's pick: " + "  ".join(f"{k} {v:+.2f}" for k, v in gaps.items()))  # fmt: skip

    p(
        "\nSTRATA by the original's short side k (zoom in: k < 224 s, 224 s <= k < 448, k >= 448;"
    )
    p(
        "zoom out: k < m, where orig_box enlarges). Pooled point estimates; n = images per stratum"
    )
    for s in IN:
        for t in TRUTHS:
            parts = []
            for lo_, hi_, lab in ((0, 224 * s, "k<224s"), (224 * s, 448, "224s<=k<448"), (448, 1e9, "k>=448")):  # fmt: skip
                sel = {d: (lambda k: (k >= lo_) & (k < hi_))(np.asarray(scores[f"meta|{d}|short_side"])) for d in datasets}  # fmt: skip
                nn = sum(int(v.sum()) for v in sel.values())
                if nn == 0:
                    parts.append(f"{lab} n 0")
                    continue
                cs = [c for c in cells if sel[c.d].any()]
                cst = np.mean([c.cost("nearest", t, s)[:, sel[c.d]].mean() for c in cs])
                inf = np.mean([c.infl("nearest", t, s)[:, sel[c.d]].mean() for c in cs])
                parts.append(f"{lab} n {nn}: cost(n) {cst:+.2f} infl(n) {inf:+.2f}")
            p(f"  zoom in {s:g} {t:9s} " + " | ".join(parts))
    for s in OUT:
        m_ = round(224 * s)
        nn = {
            d: int((np.asarray(scores[f"meta|{d}|short_side"]) < m_).sum())
            for d in datasets
        }
        p(f"  zoom out {s:g}: images with k < {m_}: {nn}")

    p("\nDIAGNOSTICS on `none` (as the exploratory analysis of experiment 31; no rule)")
    for t in TRUTHS:
        for s in OUT + IN:
            x1 = pooled(
                lambda c, t=t, s=s: c.acc("none", t, s) - c.acc("none", "nearest", s)
            )
            x2 = []
            for c in cells:
                clean, tr, tool = (
                    c.acc("none", pth, s) > 50 for pth in ("clean", t, "nearest")
                )
                case = clean & ~tr
                if case.sum():
                    x2.append((case & tool).sum() / case.sum())
            p(f"  {t:9s} {s:<5g} excess damage of none {x1:+.2f}; share of the truth's failures not reproduced by nearest {np.mean(x2):.3f}")  # fmt: skip

    p("\nPER CELL (primary components, point estimates)")
    for c in cells:
        for t in TRUTHS:
            comp = components(c, t)
            p(f"  {c.d:10s} {c.n:8s} {t:9s} " + "  ".join(f"{k} {v.mean():+.2f}" for k, v in comp.items()))  # fmt: skip
    p("\nSPREAD over cells (min, max)")
    for t in TRUTHS:
        for name in components(cells[0], t):
            vals = [components(c, t)[name].mean() for c in cells]
            p(f"  {t:9s} {name:14s} {min(vals):+.2f} .. {max(vals):+.2f}")
    return "\n".join(lines)


def _secondary_boot(scores, datasets, nets, draws, seed=SEED + 1, chunk=500):
    """Shared-resampling draws of cost(a) and alias at every strength (secondary intervals)."""
    rng = np.random.default_rng(seed)
    ncell = len(datasets) * len(nets)
    out = {}
    for d in datasets:
        specs, arrs = [], []
        for n in nets:
            c = Cell(scores, d, n)
            for t in TRUTHS:
                for s in OUT + IN:
                    specs.append(("cost", "nearest", t, s))
                    arrs.append(c.cost("nearest", t, s))
                    if s < 1:
                        specs += [("cost", "lowpass", t, s), ("alias", "", t, s)]
                        arrs += [c.cost("lowpass", t, s), c.alias(t, s)]
        x = np.stack(arrs)
        s_, m = x.shape[1:]
        for k0 in range(0, draws, chunk):
            k = min(chunk, draws - k0)
            w, cnt = _draw(rng, s_, m, k)
            v = _wsum(x, w, cnt) / (w.sum(1) * cnt.sum(1))
            for sp, row in zip(specs, v):
                out.setdefault(sp, np.zeros(draws))[k0 : k0 + k] += row / ncell
    return out


def _iv(sec, sp):
    lo, hi = np.percentile(sec[sp], [2.5, 97.5])
    return f"[{lo:+.2f}, {hi:+.2f}]"
