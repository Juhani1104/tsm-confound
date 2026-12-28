"""Exploratory, planned after R14's registered result and src/r14_truths.py (29 December 2026), not
registered.

src/r14_truths.py found that held-out implementations which do not antialias (Pillow's nearest,
PyTorch's bicubic without antialiasing) pick the arm trained with nearest at factor 0.25, as
nearest does, while antialias and area pick the reference arm. We read this as aliasing, not
the code that made the images. This check varies only the amount of antialiasing.

Test images for lower resolution, factor f (0.75, 0.5, 0.375, 0.25), from the 224 px image:
a Gaussian blur with sigma = s x (1/f - 1)/2 (separable, kernel radius ceil(4 sigma), reflected
edges), then PyTorch's nearest down to 224 f px, rounded to 8 bits, then back up with bilinear,
as every path in R14. sigma = (1/f - 1)/2 is the default antialiasing of scikit-image's resize,
so s = 1 is that default. s = 0 is R14's nearest test itself; it is scored again at every factor
and must match the registered scores. Strengths s: 0, 0.25, 0.5, 0.75, 1, 1.5, 2.

The 35 networks of R14 score its 3,333 test images, decoded again, after the registered result.

Reported, computed as in R14 and src/r14_truths.py, for every factor, every strength and every
truth (the reference, and orig_box, orig_lanczos and orig_jpeg from src/r14_truths.py):
- the pick among the three lower-resolution arms on the even positions, and its regret on the odd
  positions under the truth (the best arm there minus the picked arm; ties go to the first);
- the error of the estimate of ds_nearest's gain (gain under the test minus gain under the truth);
- per truth and strength, the mean regret and mean absolute error over 0.5, 0.375 and 0.25, and
  over all four factors;
- per factor, the mean grey-level gap to the reference inside the disc.

Reading, written before computing anything:
- At 0.75 the default sigma is 1/6 pixel. On 16 validation images (no network run), the images
  for s up to 1.5 were the same as for s = 0. So the reading uses 0.5, 0.375 and 0.25; 0.75 is
  reported, and is expected to behave as nearest until s = 2.
- If, under every truth, the pick at 0.25 is ds_nearest at s = 0 and not ds_nearest at s = 1,
  and the mean regret over 0.5, 0.375 and 0.25 at s = 1 is at most 0.2 point, antialiasing alone
  moves the choice, which supports aliasing as the cause. The smallest strength at which each
  factor's pick changes is named.
- If ds_nearest is still picked at 0.25 at s = 1 under any truth, a Gaussian prefilter of the
  common default strength is not enough, and the explanation is incomplete; the paper says so.
- Strengths above 1 blur more than the default. Nothing is expected there; they are reported.
These are descriptions. There is no test and no threshold beyond the ones above.

usage: python -I src/r14_dose.py score     decode the test images again and score
       python -I src/r14_dose.py report    > results/summary_r14_dose.txt
"""

import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_headroom as h
import r12_headroom as ds
import r14_headroom as a
import r14_train as t
import r14_truths as tr

from paths import RESULTS

OUT = RESULTS / "r14_dose.npz"
STRENGTHS = (0, 0.25, 0.5, 0.75, 1, 1.5, 2)
TRUTHS = tr.TRUTHS["lowres"]


def name(s):
    return f"gauss{s:g}"


def blur(z, sigma):
    """(n, 3, k, k) float -> the same, Gaussian blurred; sigma 0 leaves it as it is."""
    import torch
    from torch.nn import functional as F

    if sigma == 0:
        return z
    r = math.ceil(4 * sigma)
    x = torch.arange(-r, r + 1, device=z.device, dtype=z.dtype)
    k = torch.exp(-(x**2) / (2 * sigma**2))
    k = (k / k.sum()).repeat(3, 1, 1, 1)  # (3, 1, 1, 2r + 1)
    z = F.conv2d(F.pad(z, (r, r, 0, 0), mode="reflect"), k, groups=3)
    return F.conv2d(F.pad(z, (0, 0, r, r), mode="reflect"), k.transpose(2, 3), groups=3)


def dose(small, f, s):
    """224 px uint8 -> blurred, nearest down to 224 f px, rounded, back up bilinear."""
    import torch

    size = round(h.SMALL * f)
    sigma = s * (1 / f - 1) / 2
    out = []
    for i in range(0, len(small), 64):
        z = torch.from_numpy(small[i : i + 64]).cuda().permute(0, 3, 1, 2).float()
        z = ds.resize(ds.resize(blur(z, sigma), size, "nearest"), h.SMALL, "bilinear")
        out.append(z.byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


def score():
    if OUT.exists():
        sys.exit(f"{OUT.name} exists")
    comp = dict(np.load(tr.COMPACT))
    data, y = tr.jpegs()
    assert np.array_equal(y, comp["y"])
    with Pool(8) as pool:
        big = np.stack(pool.map(a._decode, data, 16))
    small = h.shrink(big)
    nets = h.load([t.CKPT / f"{arm}_s{s}.pt" for s in t.SEEDS for arm in a.ARMS])
    shape = (len(t.SEEDS), len(a.ARMS), len(y))
    g = np.arange(h.SMALL) + 0.5 - h.SMALL / 2
    disc = (g[:, None] ** 2 + g[None] ** 2) <= h.RADIUS**2
    res = {}
    for f in a.FACTORS:
        ref = a.lowres(big, small, f, "reference")
        for s in STRENGTHS:
            z = dose(small, f, s)
            key = f"lowres|{f}|+1|{name(s)}"
            res[f"right|{key}"] = h.predict(nets, z, y)[0].reshape(shape)
            res[f"gap|{key}"] = np.abs(z.astype(np.int16) - ref.astype(np.int16))[:, disc].mean()  # fmt: skip
            if s == 0:
                same = res[f"right|{key}"] == comp[f"right|lowres|{f}|+1|nearest"]
                print(f"check {f} s=0: same as the registered nearest scores on {100 * same.mean():.3f}% of (network, image)", flush=True)  # fmt: skip
            print(f"scored {f} s={s:g}", flush=True)
    np.savez_compressed(OUT, **res)


def report():
    d = dict(np.load(tr.COMPACT))
    d.update({k: v for k, v in np.load(tr.OUT).items() if k.startswith("right|")})
    new = dict(np.load(OUT))
    d.update({k: v for k, v in new.items() if k.startswith("right|")})
    an = a.Analysis(d)
    pick_half, judge_half = an.half
    fam = a.FAMILY["lowres"]
    default = fam[0]
    summary = {}
    print(f"{len(d['y'])} test images, {d['right|clean'].shape[0]} seeds; points of accuracy")  # fmt: skip
    print("Exploratory, after the registered result. Pick on even positions, judge on odd.")  # fmt: skip
    print(
        "Test: Gaussian blur, sigma = s x (1/f - 1)/2, then nearest down, bilinear up."
    )
    for f in a.FACTORS:
        print(f"\nlowres {f}")
        gaps = "  ".join(f"s={s:g} {float(new[f'gap|lowres|{f}|+1|{name(s)}']):.2f}" for s in STRENGTHS)  # fmt: skip
        print(f" gap to the reference, grey levels: {gaps}")
        for truth in TRUTHS:
            judge = {c: an.acc(c, "lowres", f, truth)[:, judge_half] for c in fam}
            best = max(fam, key=lambda c: judge[c].mean())
            print(f" truth {truth}: best on the judging half {best}")
            for s in STRENGTHS:
                test = name(s)
                acc = [an.acc(c, "lowres", f, test)[:, pick_half].mean() for c in fam]
                p = fam[int(np.argmax(acc))]
                r = an.stat(judge[best] - judge[p])
                err = (an.gain(default, "lowres", f, test) - an.gain(default, "lowres", f, truth)).mean()  # fmt: skip
                print(f"   s={s:<4g} picks {p:12s} regret {r['mean']:+5.2f} [{r['img'][0]:+.2f}, {r['img'][1]:+.2f}]"  # fmt: skip
                      f"   error of {default}'s gain {err:+6.2f}")  # fmt: skip
                summary.setdefault((truth, s), []).append((r["mean"], abs(err)))
    for label, rows in (("0.5, 0.375 AND 0.25", slice(1, None)), ("ALL FOUR FACTORS", slice(None))):  # fmt: skip
        print(f"\nMEAN OVER {label}: regret | absolute error of ds_nearest's gain")
        for truth in TRUTHS:
            m = {s: np.mean(summary[(truth, s)][rows], 0) for s in STRENGTHS}
            print(f" truth {truth:12s} " + "  ".join(f"s={s:g} {m[s][0]:.2f} | {m[s][1]:.2f}" for s in STRENGTHS))  # fmt: skip


if __name__ == "__main__":
    {"score": score, "report": report}[sys.argv[1]]()
