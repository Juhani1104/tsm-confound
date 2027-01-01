"""Stage 0 for experiment 31: the analysis on synthetic scores with planted effects. CPU, no data.

usage: python -I src/r16_selftest.py

Each check prints PASS or raises. Nothing here reads a dataset or a model.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r16_analysis as A

DS, NETS = ("d1", "d2", "d3"), ("resnet50", "dinov2")


def synth(rng, p, n_seeds=5, n=2000, datasets=DS, nets=NETS):
    """Scores where P(correct | arm, implementation) = p(change, arm, tool, strength).

    A shared per-image difficulty makes the implementations correlated, as on real images. Each
    implementation (and strength, direction) adds its own noise, so under the null the scores of
    two implementations are close but not identical: the null check below is not degenerate."""
    scores = {}
    for d in datasets:
        for net in nets:
            for c in A.CHANGES:
                arms = A.ARMS[c]
                u = rng.random(
                    (n_seeds, 1, n)
                )  # one draw per seed and image, shared by arms and tools

                def draw(t, v, c=c, arms=arms, u=u):
                    noise = rng.random((n_seeds, len(arms), n)) * 0.02
                    prob = np.array([p(c, a, t, v) for a in arms])[None, :, None]
                    return (u + noise - 0.01) < prob

                scores[f"{d}|{net}|{c}|0|+1|clean"] = draw("clean", 0)
                for v in A.STRENGTHS[c]:
                    for s in A.SIGNS[c]:
                        for t in A.TOOLS[c] + A.TRUTHS:
                            scores[f"{d}|{net}|{c}|{v}|{s:+d}|{t}"] = draw(t, v)
    return scores


def planted(c, a, t, v):
    """none: nearest costs 10 points more than the truth. nearest arm: 1 point left. So inflation 9."""
    if t == "clean":
        return 0.90
    table = {
        "none": {"nearest": 0.70, "truth": 0.80},
        "nearest": {"nearest": 0.84, "truth": 0.85},
        "bilinear": {"nearest": 0.74, "truth": 0.86},
        "reference": {"nearest": 0.72, "truth": 0.88},
    }
    row = table[a]
    if t in A.TRUTHS:
        return row["truth"]
    if t == "nearest":
        return row["nearest"]
    return row["truth"] - 0.005  # other implementations: close to the truth


def null(c, a, t, v):
    """Every implementation the same: no inflation, every arm +2 over none."""
    if t == "clean":
        return 0.90
    return 0.80 + (0.0 if a == "none" else 0.02)


def check_exact():
    """Two seeds, four images, values by hand."""
    s = {}
    one = np.ones((2, 4, 4), bool)
    for k in A.expected_keys(("d",), ("n",)):
        s[k] = one.copy()
    key = "d|n|rotate|15|{}|{}"
    # none under nearest: 2 of 4 images right in both directions -> 50; under truths 100.
    for sg in ("+1", "-1"):
        s[key.format(sg, "nearest")][:, 0, :2] = False
    # nearest arm under nearest: 3 of 4 right -> 75; under truths 100.
    for sg in ("+1", "-1"):
        s[key.format(sg, "nearest")][:, 1, 0] = False
    c = A.Cell(s, "d", "n", "rotate")
    # G(nearest, nearest) = 75 - 50 = 25; G(nearest, truth) = 0; inflation 25
    assert np.allclose(c.inflation("nearest", "nearest", "reference").mean(), 25.0)
    assert np.allclose(c.excess_none("nearest", "reference").mean(), 50.0)
    assert np.allclose(c.excess_left("nearest", "nearest", "reference").mean(), 25.0)
    print("PASS exact: inflation 25 = excess damage 50 - damage left 25, by hand")


def check_validate(rng):
    s = synth(rng, planted, n=200)
    n_img = {d: 200 for d in DS}
    A.validate(s, DS, NETS, 5, n_img)
    bad = dict(s)
    del bad["d2|dinov2|lowres|0.25|+1|antialias"]
    try:
        A.validate(bad, DS, NETS, 5, n_img)
        raise AssertionError("missing cell accepted")
    except ValueError:
        pass
    bad = dict(s)
    bad["d1|resnet50|rotate|15|+1|bicubic"] = s["d1|resnet50|rotate|0|+1|clean"].copy()
    try:
        A.validate(bad, DS, NETS, 5, n_img)
        raise AssertionError("unchanged images accepted")
    except ValueError:
        pass
    bad = dict(s)
    bad["d1|resnet50|rotate|15|+1|bicubic"] = s["d1|resnet50|rotate|15|+1|bicubic"][:4]
    try:
        A.validate(bad, DS, NETS, 5, n_img)
        raise AssertionError("missing seed accepted")
    except ValueError:
        pass
    print("PASS validate: complete scores accepted; a missing cell, an unchanged change and a missing seed refused")  # fmt: skip


def check_planted(rng):
    s = synth(rng, planted)
    out = A.primary(s, DS, NETS)
    for truth in A.TRUTHS:
        h1, h2 = out["H1", truth], out["H2", truth]
        assert abs(h1["mean"] - 9.0) < 1.0, h1["mean"]
        # nearest picks the nearest arm (0.84 under nearest); the held-out picks reference (0.88 - 0.005)
        assert abs(h2["mean"] - 3.0) < 1.0, h2["mean"]
    assert out["H1", "pass"] and out["H2", "pass"]
    c = A.Cell(s, "d1", "resnet50", "lowres")
    even = np.arange(0, 2000, 2)
    assert (
        c.pick("nearest", even) == "nearest"
        and c.pick("antialias", even) == "reference"
    )
    print(f"PASS planted: H1 {out['H1', 'reference']['mean']:.2f} (planted 9), H2 {out['H2', 'reference']['mean']:.2f} (planted 3), both pass")  # fmt: skip


def check_joint(rng):
    """The joint bootstrap's weighted means equal explicit resampling of seeds and images."""
    x = rng.random((3, 2, 5, 7))  # (extra, extra, seed, image)
    for _ in range(50):
        si, ii = rng.integers(0, 5, 5), rng.integers(0, 7, 7)
        w = np.bincount(si, minlength=5)[None].astype(float)
        cnt = np.bincount(ii, minlength=7)[None].astype(float)
        want = x[..., si, :][..., ii].mean((-1, -2))
        assert np.allclose(A._wmean(x, w, cnt)[..., 0], want)
    c = A._counts(rng, 4, 9)
    assert c.shape == (4, 9) and (c.sum(1) == 9).all()
    print("PASS joint: weighted means equal explicit resampling of seeds and images")


def check_refuse():
    """passes() refuses a result without the registered joint interval instead of passing it."""
    try:
        A.passes({"img": (1.0, 2.0), "seed": (1.0, 2.0)})
        raise AssertionError("a result without the joint interval was passed")
    except KeyError:
        pass
    print("PASS refuse: a result without the joint interval is refused")


def check_null(rng, sims=60):
    """No inflation planted: H1 must rarely pass (one-sided 2.5% per interval), under the registered
    joint interval and under the first version's two intervals."""
    hits = hits_sep = 0
    for _ in range(sims):
        s = synth(rng, null, n=600)
        cs = A.cells(s, DS, NETS)
        h1 = [c.inflation("nearest", "nearest", "reference") for c in cs]
        assert any(np.any(x != 0) for x in h1), (
            "degenerate null: implementations identical"
        )
        lo = A.ci(A.joint(cs, draws=2000, seed=int(rng.integers(1 << 31)))["H1", "reference"])[0]  # fmt: skip
        hits += lo > 0
        hits_sep += A.passes_separate(A.intervals(h1, draws=2000))
    assert hits <= max(3, 0.1 * sims) and hits_sep <= max(3, 0.1 * sims), (
        hits,
        hits_sep,
    )
    print(f"PASS null: H1's joint interval above 0 in {hits} of {sims} synthetic runs without inflation (first version's rule: {hits_sep})")  # fmt: skip


def check_report(rng):
    s = synth(rng, planted, n=400)
    text = A.report(
        s, DS, NETS, 5, matched=[("d1", "lowres", 0.25, "nearest", "bilinear")]
    )
    assert "H1: PASS" in text and "H2: PASS" in text and "ALWAYS BILINEAR" in text
    print(
        "PASS report: runs on complete synthetic scores and states both primary tests"
    )


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    check_exact()
    check_validate(rng)
    check_planted(rng)
    check_joint(rng)
    check_refuse()
    check_null(rng)
    check_report(rng)
    print("ALL STAGE 0 CHECKS PASSED")
