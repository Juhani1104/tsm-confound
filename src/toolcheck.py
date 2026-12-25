"""toolcheck: is a robustness gain real, or specific to the implementation used in training?

The check, for anyone who trains with an augmentation (rotation, lower resolution, pitch shift...)
and then reports robustness to the same change:

1. Test every candidate model with at least one implementation of the change that none of the
   candidates was trained with (for rotation, Pillow's bicubic if the candidates used nearest
   and bilinear; for lower resolution, torchvision's antialiased Resize if they used
   torch.nn.functional.interpolate; best, a reference made from a higher-resolution source).
2. Report each model's gain over the model without augmentation both with its training tool and
   with the held-out implementation. The difference is the part of the gain that is specific to
   the tool. Call a model more robust only if it gains with the held-out implementation.
3. Choose between models or recipes with the held-out implementation.

Library use (numpy and scipy only):

    from toolcheck import Check
    c = Check(baseline="none", trained_with={"none": None, "aug": "nearest"}, reference=None)
    c.add("none", "nearest", right)      # right: whether each test image is correct,
    c.add("aug", "nearest", right2)      #   shape (images,) or (seeds, images)
    c.add("none", "bicubic", right3)
    c.add("aug", "bicubic", right4)
    print(c.report())

Image helpers (Pillow, torch): rotate(img, angle, method, src) and downscale(x, factor, method, src)
make the changes of experiments 22-28, including the reference from a higher-resolution source.

usage: python -I src/toolcheck.py demo    the check on the published scores of R13 and R12
"""

import os
import sys

import numpy as np

DRAWS, BOOT_SEED = 20000, 20261226


class Check:
    def __init__(self, baseline, trained_with, reference=None):
        """trained_with: {model: implementation it was trained with, None for the baseline}."""
        self.base, self.trained, self.ref = baseline, dict(trained_with), reference
        self.right = {}

    def add(self, model, impl, right):
        r = np.asarray(right, dtype=float)
        self.right[model, impl] = r[None] if r.ndim == 1 else r

    def acc(self, model, impl):
        return 100 * self.right[model, impl]

    def stat(self, v):
        """Mean and 95% intervals: bootstrap over images and, with several seeds, t over seeds."""
        from scipy import stats

        m = v.mean(0)
        draws = np.random.default_rng(BOOT_SEED).integers(0, len(m), (DRAWS, len(m)))
        img = np.percentile(m[draws].mean(1), [2.5, 97.5])
        per = v.mean(1)
        if len(per) < 2:
            return per.mean(), img, None
        half = stats.t.ppf(0.975, len(per) - 1) * stats.sem(per)
        return per.mean(), img, (per.mean() - half, per.mean() + half)

    def fmt(self, v):
        m, img, seed = self.stat(v)
        s = f"{m:+7.2f} [{img[0]:+.2f}, {img[1]:+.2f}]"
        return s + (f" seeds [{seed[0]:+.2f}, {seed[1]:+.2f}]" if seed else "")

    def above(self, v):
        _, img, seed = self.stat(v)
        return img[0] > 0 and (seed is None or seed[0] > 0)

    def yardsticks(self):
        impls = list(dict.fromkeys(i for _, i in self.right))
        if self.ref:
            return [self.ref]
        return [i for i in impls if i not in self.trained.values()]

    def report(self):
        out = []
        yard = self.yardsticks()
        impls = list(dict.fromkeys(i for _, i in self.right))
        models = [m for m in self.trained if m != self.base]
        out.append(
            "Gain over the model without augmentation, points of accuracy [95% intervals]"
        )
        for m in models:
            out.append(f" {m} (trained with {self.trained[m]})")
            for i in impls:
                tag = "  <- its training tool" if i == self.trained[m] else ""
                out.append(f"   tested with {i:12s} {self.fmt(self.acc(m, i) - self.acc(self.base, i))}{tag}")  # fmt: skip
        if not yard:
            out.append(
                "\nNo implementation is held out from every candidate: add one to the tests."
            )
            return "\n".join(out)
        y = yard[0]
        out.append(
            f"\nPart of the gain specific to the training tool (gain with it minus gain with {y})"
        )
        for m in models:
            own = self.trained[m]
            if own == y or (m, own) not in self.right:
                continue
            v = (self.acc(m, own) - self.acc(self.base, own)) - (self.acc(m, y) - self.acc(self.base, y))  # fmt: skip
            real = self.acc(m, y) - self.acc(self.base, y)
            verdict = (
                "specific to the tool" if self.above(v) else "not shown to be specific"
            )
            more = "more robust" if self.above(real) else "not shown to be more robust"
            out.append(f"   {m:12s} {self.fmt(v)}  -> {verdict}; with {y}: {more}")
        out.append(f"\nChoice of model, by accuracy under the change (yardstick: {y})")

        def order(test):
            return sorted(self.trained, key=lambda m: test(m).mean(), reverse=True)

        best = order(lambda m: self.acc(m, y))[0]
        default = next((i for i in self.trained.values() if i), impls[0])
        tests = [(f"tested with {i}", lambda m, i=i: self.acc(m, i)) for i in impls]
        tests.append(("each with its own tool", lambda m: self.acc(m, self.trained[m] or default)))  # fmt: skip
        for name, test in tests:
            o = order(test)
            line = f"   {name:24s} {' > '.join(o)}"
            if o[0] != best:
                v = self.acc(best, y) - self.acc(o[0], y)
                line += (
                    f"   picks {o[0]}, which is worse with {y} by {self.fmt(v).strip()}"
                )
            out.append(line)
        return "\n".join(out)


def rotate(img, angle, method, src=None):
    """PIL image rotated about its centre. method: nearest, bilinear, bicubic, or reference
    (src, a higher-resolution copy of img, rotated with bicubic, then shrunk with antialiasing).
    nearest, bilinear and bicubic equal the tools of experiments 22-28 pixel for pixel. The
    reference shrinks with Pillow instead of torch: on 64 training images of experiment 24 it is
    within 1 grey level of theirs everywhere (85% of values equal)."""
    from PIL import Image

    def warp(im, how):
        n = im.width
        r = np.deg2rad(angle)
        a = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
        c = np.full(2, n / 2)
        off = c - a @ c
        coef = (a[0, 0], a[0, 1], off[0], a[1, 0], a[1, 1], off[1])
        return im.transform(im.size, Image.Transform.AFFINE, coef, getattr(Image.Resampling, how.upper()))  # fmt: skip

    if method != "reference":
        return warp(img, method)
    return warp(src, "bicubic").resize(
        img.size, Image.Resampling.BILINEAR, reducing_gap=None
    )


def downscale(x, factor, method, src=None):
    """(n, 3, s, s) float tensor 0..255 shrunk to s x factor and resized back (bilinear), rounded to
    8 bits. method: nearest (torch's default), bilinear, antialias (torchvision Resize's default),
    or reference (src, a higher-resolution copy, shrunk with antialiased bicubic). Equal to the
    changes of experiment 27 pixel for pixel."""
    from torch.nn import functional as F

    def resize(z, size, how):
        if how == "nearest":
            z = F.interpolate(z, (size, size))
        elif how == "reference":
            z = F.interpolate(z, (size, size), mode="bicubic", antialias=True)
        else:
            z = F.interpolate(
                z, (size, size), mode="bilinear", antialias=how == "antialias"
            )
        return z.round().clamp(0, 255)

    s = x.shape[-1]
    size = round(s * factor)
    z = src if method == "reference" else x
    return resize(resize(z, size, method), s, "bilinear")


def demo():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from paths import RESULTS

    arms = ("none", "nearest", "bilinear", "reference")
    trained = {"none": None, "nearest": "nearest", "bilinear": "bilinear", "reference": "reference"}  # fmt: skip
    d = np.load(RESULTS / "confirmatory" / "r13_test_compact.npz")
    for ref in (None, "reference"):
        c = Check("none", trained, reference=ref)
        for a, m in enumerate(arms):
            for i in ("nearest", "bilinear", "bicubic", "reference"):
                c.add(m, i, np.mean([d[f"right|rotate|15|{s:+d}|{i}"][:, a] for s in (1, -1)], 0))  # fmt: skip
        print(f"=== R13, TrivialAugmentWide on ImageNet-100, rotation 15 degrees; yardstick: {ref or 'held-out'}")  # fmt: skip
        print(c.report(), "\n")
    d = np.load(RESULTS / "confirmatory" / "r12_test_compact.npz")
    c = Check("none", trained)
    for a, m in enumerate(arms):
        for i in ("nearest", "bilinear", "antialias", "reference"):
            c.add(m, i, d[f"right|lowres|0.25|+1|{i}"][:, a])
    print("=== R12, Imagewoof, lower resolution (factor 0.25); yardstick: held-out")
    print(c.report())


if __name__ == "__main__":
    demo() if sys.argv[1:] == ["demo"] else print(__doc__)
