"""Experiment 32, stage 0: checks of the analysis on synthetic scores (local, no GPU).

usage: python -I src/r17_selftest.py          all checks
       python -I src/r17_selftest.py fast     without the design check's reproduction (about 1 min)
Each check prints PASS or raises. Rules: experiments/32-zoom.md, Validation, stage 0.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r17_analysis as A

from paths import RESULTS

DS, NETS = ("d1", "d2", "d3"), ("resnet50", "dinov2")


def synth(rng, prob, n_seeds=5, n=600, datasets=DS, nets=NETS):
    """Scores where P(correct | arm, path, s) = prob(arm, path, s). A per-image difficulty shared
    by every arm and path makes them correlated, as on real images; each path adds its own noise."""
    scores = {}
    for d in datasets:
        k = rng.integers(100, 900, n)
        scores[f"meta|{d}|short_side"] = k
        scores[f"meta|{d}|test_sha256"] = np.array(A.test_sha([f"{d}_{i}" for i in range(n)]))  # fmt: skip
        for net in nets:
            u = rng.random((n_seeds, 1, n))

            def draw(path, s, u=u):
                noise = rng.random((n_seeds, len(A.ARMS), n)) * 0.02
                p = np.array([prob(a, path, s) for a in A.ARMS])[None, :, None]
                return (u + noise - 0.01) < p

            scores[A.key(d, net, 1, "clean")] = draw("clean", 1)
            scores[A.key(d, net, 1, "orig_box")] = draw("orig_box", 1)
            for s in A.OUT + A.IN:
                for path in A.paths(s):
                    scores[A.key(d, net, s, path)] = draw(path, s)
    return scores


def planted(arm, path, s):
    """Every prediction holds: zoom out costs (7 points) and the filter recovers 5; the held-out
    test picks the reference arm; zoom in inflates (20) at no cost."""
    if path == "clean" or s == 1:
        return 0.80
    if s < 1:
        if path in A.TRUTHS + ("antialias",):
            return {"none": 0.50, "nearest": 0.55, "lowpass": 0.60, "reference": 0.62}[
                arm
            ]
        if path == "lowpass":
            return {"none": 0.45, "nearest": 0.55, "lowpass": 0.70, "reference": 0.58}[
                arm
            ]
        return {"none": 0.40, "nearest": 0.75, "lowpass": 0.60, "reference": 0.55}[arm]
    if path in A.TRUTHS:
        return {"none": 0.60, "nearest": 0.65, "lowpass": 0.65, "reference": 0.65}[arm]
    return {"none": 0.40, "nearest": 0.65, "lowpass": 0.65, "reference": 0.50}[arm]


def null(arm, path, s):
    """Nothing: every arm is alike under every path."""
    return 0.8 if path == "clean" or s == 1 else 0.6


def reversed_(arm, path, s):
    """Zoom out: the nearest arm is better under the truth (negative cost)."""
    if s < 1 and path in A.TRUTHS:
        return {"none": 0.50, "nearest": 0.65, "lowpass": 0.55, "reference": 0.55}[arm]
    return planted(arm, path, s)


def check_exact():
    """Quantities by hand on 4 images, 1 seed, 1 cell."""
    n = 4
    s = {"meta|d|short_side": np.full(n, 500), "meta|d|test_sha256": np.array("x")}

    def put(s_, path, rows):  # rows: per arm, per image, correct?
        s[A.key("d", "r", s_, path)] = np.array(rows, bool)[None]

    base = [[1, 1, 1, 1]] * 4
    put(1, "clean", base)
    put(1, "orig_box", base)
    for s_ in A.OUT + A.IN:
        for path in A.paths(s_):
            put(s_, path, base)
    # zoom out 0.25 under the reference truth: none 1/4, nearest 1/4, lowpass 2/4, reference 3/4
    put(0.25, "reference", [[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0]])
    # held out (antialias): reference beats lowpass on both halves (2 to 1); nearest prefers nearest
    put(0.25, "antialias", [[0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]])
    put(0.25, "nearest", [[0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]])
    c = A.Cell(s, "d", "r")
    assert c.cost("nearest", "reference", 0.25).mean() == 50.0  # 75 - 25
    assert c.alias("reference", 0.25).mean() == 25.0  # 50 - 25
    x, picks = c.crossfit("antialias", "nearest", "reference", 0.25)
    assert picks == {
        "odd": ("reference", "nearest"),
        "even": ("reference", "nearest"),
    }, picks
    assert x.mean() == 50.0, x
    # inflation: nearest under nearest gains 100 over none (0); under the truth 25 - 25 = 0
    assert c.infl("nearest", "reference", 0.25).mean() == 100.0
    print(
        "PASS exact: cost 50, alias 25, cross-fitted choice 50, inflation 100, by hand"
    )


def check_validate(rng):
    s = synth(rng, planted, n=40)
    n_img = {d: 40 for d in DS}
    sha = {d: A.test_sha([f"{d}_{i}" for i in range(40)]) for d in DS}
    A.validate(s, DS, NETS, 5, n_img, sha)
    bad = []
    for name, broken in (
        (
            "a missing key",
            {
                k: v
                for k, v in s.items()
                if k != A.key("d2", "dinov2", 0.25, "antialias")
            },
        ),  # fmt: skip
        (
            "a missing seed",
            {
                k: (v[:4] if k == A.key("d1", "resnet50", 1.5, "nearest") else v)
                for k, v in s.items()
            },
        ),  # fmt: skip
        ("another test list", {**s, "meta|d3|test_sha256": np.array("0" * 64)}),
        (
            "an unchanged path",
            {
                **s,
                A.key("d1", "resnet50", 0.5, "bilinear"): s[
                    A.key("d1", "resnet50", 1, "clean")
                ],
            },
        ),  # fmt: skip
    ):
        try:
            A.validate(broken, DS, NETS, 5, n_img, sha)
            bad.append(name)
        except ValueError:
            pass
    assert not bad, f"accepted: {bad}"
    print("PASS validate: complete scores accepted; a missing key, a missing seed, another test list and an unchanged path refused")  # fmt: skip


def check_planted(rng):
    s = synth(rng, planted, n=800)
    res = A.primary(s, DS, NETS, draws=1000)
    e = res["est"]
    want = {("cost_out@0.25", "reference"): 7, ("alias@0.25", "reference"): 5, ("choice@0.25", "reference"): 7, ("infl_in", "reference"): 20, ("cost_in", "reference"): 0}  # fmt: skip
    for k, v in want.items():
        assert abs(e[k] - v) < 1.0, (k, e[k], v)
    assert res["step1"] == set(A.FAMILIES) and res["step2"] == set(A.FAMILIES), res
    print(f"PASS planted: cost 7 -> {e['cost_out@0.25', 'reference']:.2f}, alias 5 -> {e['alias@0.25', 'reference']:.2f}, choice 7 -> {e['choice@0.25', 'reference']:.2f}, inflation 20 -> {e['infl_in', 'reference']:.2f}, cost in 0 -> {e['cost_in', 'reference']:+.2f}; all three families confirmed in both steps")  # fmt: skip


def check_null(rng, sims=30):
    hits = {f: 0 for f in A.FAMILIES}
    for _ in range(sims):
        s = synth(rng, null, n=300)
        res = A.primary(s, DS, NETS, draws=600)
        for f in res["step1"]:
            hits[f] += 1
    assert all(h <= max(2, 0.1 * sims) for h in hits.values()), hits
    print(f"PASS null: with no effect, families confirmed in step 1 in {hits} of {sims} synthetic runs")  # fmt: skip


def at_margin(arm, path, s):
    """Everything as planted, except that zoom in costs exactly 1 point: the reference arm is one
    point better under the truth (so cost in and gap sit on the margin)."""
    if s > 1 and path in A.TRUTHS:
        return {"none": 0.60, "nearest": 0.65, "lowpass": 0.65, "reference": 0.66}[arm]
    return planted(arm, path, s)


def check_margin_null(rng, sims=20):
    """With cost in and gap on the margin (+1), H3-cost and H3-choice must rarely be confirmed."""
    hits = {"cost": 0, "choice": 0}
    est = []
    for _ in range(sims):
        s = synth(rng, at_margin, n=600)
        res = A.primary(s, DS, NETS, draws=600)
        est.append(res["est"]["cost_in", "reference"])
        for f in hits:
            hits[f] += f in res["step1"]
    assert all(h <= max(2, 0.1 * sims) for h in hits.values()), hits
    print(f"PASS margin null: with zoom-in cost on the margin (mean estimate {np.mean(est):+.2f}), H3-cost and H3-choice confirmed in {hits} of {sims} runs")  # fmt: skip


def check_reversed(rng):
    s = synth(rng, reversed_, n=800)
    res = A.primary(s, DS, NETS, draws=1000)
    assert "cost" not in res["step1"] and res["step2"] is None, res
    verdict = A.classify("cost_out@0.25", res["boot"]["cost_out@0.25", "reference"])
    assert verdict == "contradicted", verdict
    print("PASS reversed: a negative zoom-out cost fails H3-cost, is classed as contradicted, and step 2 is not tested")  # fmt: skip


def check_boundaries(rng):
    """The decision rules on draws placed at the margins (tiny spread)."""
    z = rng.normal(0, 0.001, 20000)
    cases = [("cost_in", 0.99, "pass"), ("cost_in", 1.01, "contradicted"), ("cost_in", -0.99, "pass"), ("cost_in", -1.01, "contradicted"),  # fmt: skip
             ("gap_in", 0.99, "pass"), ("gap_in", 1.01, "contradicted"), ("gap_in", -0.5, "pass"),  # fmt: skip
             ("cost_out@0.25", 0.01, "pass"), ("cost_out@0.25", -0.01, "contradicted")]  # fmt: skip
    for name, mu, want in cases:
        got = A.classify(name, mu + z)
        assert got == want, (name, mu, got, want)
    # an interval crossing the margin but not wholly beyond it is "not shown"; wholly beyond: contradicted
    assert A.classify("cost_in", 1.2 + rng.normal(0, 0.05, 20000)) == "contradicted"
    assert A.classify("cost_in", 1.0 + rng.normal(0, 0.3, 20000)) == "not shown"
    print("PASS boundaries: cost in at +-0.99 passes and at +-1.01 fails (contradicted, its interval wholly beyond the margin); gap at 0.99 passes and at 1.01 fails; an interval across the margin is not shown")  # fmt: skip


def check_families(rng):
    """One truth passing is not enough; a reversed pick version is not enough."""
    good, bad = rng.normal(3, 0.1, 5000), rng.normal(-0.5, 0.1, 5000)
    d = {}
    for v in A.STEPS:
        for cs in A.family_members(v).values():
            for c in cs:
                for t in A.TRUTHS:
                    k = A.kind_of(c)
                    d[c, t] = good if k == "pos" else rng.normal(0, 0.1, 5000)
    assert A.family_p(d, 0.25)["cost"] < A.ALPHA
    d["cost_out@0.25", "orig_box"] = bad
    assert A.family_p(d, 0.25)["cost"] > A.ALPHA
    d["cost_out@0.25", "orig_box"] = good
    d["choice@0.25|redone", "reference"] = bad
    assert A.family_p(d, 0.25)["choice"] > A.ALPHA
    print("PASS families: a family fails when one truth, or one pick version, fails")


def check_ties():
    n = 4
    s = {}
    for s_, path in [(1, "clean"), (1, "orig_box")] + [(x, p) for x in A.OUT + A.IN for p in A.paths(x)]:  # fmt: skip
        s[A.key("d", "r", s_, path)] = np.ones((1, 4, n), bool)
    c = A.Cell(s, "d", "r")
    assert c.pick("nearest", np.arange(n), 0.25) == "nearest"
    assert c.pick("reference", np.arange(n), 1.5) == "nearest"
    print("PASS ties: equal candidates go to the first, nearest")


def check_crossfit():
    """Picks made on one half are judged on the other: the halves rank the arms differently."""
    n = 8
    even, odd = np.arange(0, n, 2), np.arange(1, n, 2)
    s = {}
    ones = np.ones((1, 4, n), bool)
    for s_, path in [(1, "clean"), (1, "orig_box")] + [(x, p) for x in A.OUT + A.IN for p in A.paths(x)]:  # fmt: skip
        s[A.key("d", "r", s_, path)] = ones.copy()
    held = np.zeros((1, 4, n), bool)
    held[0, 2, even] = True  # on even images antialias prefers lowpass
    held[0, 3, odd] = True  # on odd images it prefers reference
    s[A.key("d", "r", 0.25, "antialias")] = held
    truth = np.zeros((1, 4, n), bool)
    truth[0, 2, odd] = True  # lowpass right on odd images only
    truth[0, 3, even] = True  # reference right on even images only
    s[A.key("d", "r", 0.25, "reference")] = truth
    c = A.Cell(s, "d", "r")
    x, picks = c.crossfit("antialias", "nearest", "reference", 0.25)
    assert picks["odd"][0] == "lowpass" and picks["even"][0] == "reference", picks
    # lowpass (picked on even) is judged on odd, where it is right: +100; reference on even: +100
    assert (x[0, odd] == 100).all() and (x[0, even] == 100).all(), x
    # picking and judging on the same half would have given 0 everywhere
    print("PASS cross-fitting: each half is judged by picks made on the other half")


def check_holm():
    cases = [
        ({"cost": 0.001, "alias": 0.02, "choice": 0.011}, {"cost", "alias", "choice"}),
        ({"cost": 0.009, "alias": 0.001, "choice": 0.001}, {"cost", "alias", "choice"}),
        ({"cost": 0.03, "alias": 0.001, "choice": 0.001}, {"alias", "choice"}),
        ({"cost": 0.0084, "alias": 0.2, "choice": 0.3}, set()),
        ({"cost": 0.001, "alias": 0.013, "choice": 0.014}, {"cost"}),
    ]
    for p, want in cases:
        assert A.holm(p) == want, (p, A.holm(p), want)
    s1, s2 = A.two_step({"cost": 0.001, "alias": 0.001, "choice": 0.03}, {"cost": 0.0, "alias": 0.0, "choice": 0.0})  # fmt: skip
    assert s2 is None and s1 == {"cost", "alias"}, (s1, s2)
    s1, s2 = A.two_step({"cost": 0.001, "alias": 0.001, "choice": 0.001}, {"cost": 0.0, "alias": 0.5, "choice": 0.01})  # fmt: skip
    assert s1 == set(A.FAMILIES) and s2 == {"cost", "choice"}, (s1, s2)
    print("PASS Holm and two steps: thresholds 0.025/3, 0.025/2, 0.025 in order; step 2 is tested only when all three families pass step 1")  # fmt: skip


def check_joint(rng):
    """joint() against explicit resampling with the same draws: a picks-fixed component and a
    choice with picks redone by hand, pooled over all six cells."""
    s = synth(rng, planted, n=60)
    got = A.joint(s, DS, NETS, draws=3, seed=5, chunk=3)
    r = np.random.default_rng(5)
    draws = {d: A._draw(r, 5, 60, 3) for d in DS}  # joint's order: one draw per dataset
    half = (np.arange(60) % 2 == 0, np.arange(60) % 2 == 1)
    for k in range(3):
        fixed = redone = 0.0
        for d in DS:
            w, cnt = draws[d]
            seeds = np.repeat(np.arange(5), w[k].astype(int))
            imgs = np.repeat(np.arange(60), cnt[k].astype(int))
            for n in NETS:
                c = A.Cell(s, d, n)
                x = A.components(c, "reference")["cost_out@0.25"]
                fixed += x[np.ix_(seeds, imgs)].mean() / 6
                acc = {q: [c.acc(a, q, 0.25) for a in A.CANDIDATES] for q in ("antialias", "nearest", "reference")}  # fmt: skip
                tot = 0.0
                for po, jo in ((half[0], half[1]), (half[1], half[0])):
                    pi, ji = imgs[po[imgs]], imgs[jo[imgs]]
                    ph = int(np.argmax([y[np.ix_(seeds, pi)].sum() for y in acc["antialias"]]))  # fmt: skip
                    pb = int(
                        np.argmax([y[np.ix_(seeds, pi)].sum() for y in acc["nearest"]])
                    )
                    tot += acc["reference"][ph][np.ix_(seeds, ji)].sum() - acc["reference"][pb][np.ix_(seeds, ji)].sum()  # fmt: skip
                redone += tot / (len(seeds) * len(imgs)) / 6
        assert abs(got["cost_out@0.25", "reference"][k] - fixed) < 1e-9, (k, got["cost_out@0.25", "reference"][k], fixed)  # fmt: skip
        assert abs(got["choice@0.25|redone", "reference"][k] - redone) < 1e-9, (k, got["choice@0.25|redone", "reference"][k], redone)  # fmt: skip
    print("PASS joint: pooled draws equal explicit resampling of seeds and images, with picks redone by hand")  # fmt: skip


def check_report(rng):
    s = synth(rng, planted, n=200)
    txt = A.report(s, DS, NETS, 5, {d: 200 for d in DS}, draws=400, secondary_draws=100)
    for needle in ("Step 1: zoom out 0.25", "Step 2: zoom out 0.375", "Confirmed in step 1", "IDENTITY", "STRATA", "PER CELL", "Margin sensitivity", "cells resampled independently"):  # fmt: skip
        assert needle in txt, needle
    worst = float(txt.split("largest violation of the identity: ")[1].split(";")[0])
    assert worst < 1e-9, worst
    print("PASS report: runs on complete synthetic scores, states both steps, the identity holds on every point")  # fmt: skip


def check_design():
    root = Path(__file__).resolve().parent.parent
    out = subprocess.run([sys.executable, "-I", str(root / "src" / "r17_design.py")], capture_output=True, text=True, check=True).stdout  # fmt: skip
    assert out == (RESULTS / "summary_r17_design.txt").read_text(), "design check differs from its summary"  # fmt: skip
    print(
        "PASS design: src/r17_design.py reproduces results/summary_r17_design.txt byte for byte"
    )


if __name__ == "__main__":
    rng = np.random.default_rng(20270203)
    check_exact()
    check_validate(rng)
    check_ties()
    check_crossfit()
    check_holm()
    check_boundaries(rng)
    check_families(rng)
    check_joint(rng)
    check_planted(rng)
    check_reversed(rng)
    check_null(rng)
    check_margin_null(rng)
    check_report(rng)
    if sys.argv[1:] != ["fast"]:
        check_design()
    print("ALL STAGE 0 CHECKS PASSED")
