"""Exploratory, planned after R14's registered result (28 December 2026), not registered.

Two checks of whether R14's conclusion depends on our reference. The reference is one
implementation (bicubic on the 448 px copy, then an antialiased shrink), and the held-out
implementations antialias as it does.

Method 2, other truths, each made from the original JPEG (bottom 20 rows cut, central square at
the full resolution of the file), never from our 448 px copy:
- lower resolution, factor f (0.75, 0.5, 0.375, 0.25): straight to 224 f px, then back to 224 px
  with bilinear, as every path in R14:
    orig_box      Pillow's BOX filter: each output pixel averages the area it covers, as a
                  sensor with larger pixels would;
    orig_lanczos  Pillow's LANCZOS;
    orig_jpeg     libjpeg's DCT scaling while decoding (Pillow's draft: 1/2, 1/4 or 1/8, the
                  smallest image that keeps at least 224 f px), then BOX to 224 f px.
- rotation by 5, 15 and 30 degrees, both directions: the full-resolution square rotated with
  Pillow's bicubic about its centre (R14's map), then shrunk to 224 px with
    orig_box      BOX, or
    orig_lanczos  LANCZOS.

Method 3, held-out implementations that do not antialias, for lower resolution only. Like R14's
test tools, they start from the 224 px image and go back up with bilinear:
    pil_nearest   Pillow's NEAREST. No candidate trained with it: it samples pixel centres (at
                  0.25, pixel 4i + 2), where PyTorch's default samples pixel 4i.
    bicubic_noaa  PyTorch's bicubic without antialiasing.

The 35 networks of R14 score its 3,333 test images, which are decoded again for this, after the
registered result. The clean images and the reference at 0.25 are scored again first, as a
check against the registered scores.

Reported, computed as in R14 and src/r14_noref.py, for every setting and every truth (the
reference and the new ones):
- pick on the even positions, judge on the odd positions; regret = the best arm there minus the
  picked arm, under the truth; ties go to the first candidate;
- which arm is best under each truth, and the gains of every arm;
- for every test (the training tools, the held-out implementations and, for lower resolution,
  the two of Method 3): its pick and regret, among all three candidates and among the nearest
  and bilinear arms only, and the error of its estimate of the default arm's gain;
- per truth, each test's mean regret and mean absolute error over the settings;
- how far each truth is from the reference: the mean grey-level gap inside the disc, and the
  damage to the network without augmentation.

Reading, written before computing anything:
- Method 2: suppose that, at every setting, every truth makes the same arm best as the
  reference does. Suppose also that, under every truth, the held-out implementations keep a
  mean regret of at most 0.2 point among all three candidates, while nearest's stays larger.
  Then the conclusion does not hinge on our choice of reference. Every setting where a truth
  disagrees is named.
- Method 3: if pil_nearest and bicubic_noaa pick as well as antialias and area (mean regret
  within 0.2 point of theirs, under every truth), being held out is enough. If their regret is
  closer to nearest's, the rule needs a held-out implementation that also antialiases, and the
  paper says so.
These are descriptions. There is no test and no other threshold.

usage: python -I src/r14_truths.py score     decode the test images again and score
       python -I src/r14_truths.py report    > results/summary_r14_truths.txt
"""

import io
import math
import os
import sys
import tarfile
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_headroom as h
import r12_headroom as ds
import r14_headroom as a
import r14_train as t

from paths import RESULTS

COMPACT = RESULTS / "confirmatory" / "r14_test_compact.npz"
OUT = RESULTS / "r14_truths.npz"
TRUTHS = {
    "rotate": ("reference", "orig_box", "orig_lanczos"),
    "lowres": ("reference", "orig_box", "orig_lanczos", "orig_jpeg"),
}
TESTS = {
    "rotate": ("nearest", "bilinear", "bicubic", "spline"),
    "lowres": (
        "nearest",
        "bilinear",
        "antialias",
        "area",
        "pil_nearest",
        "bicubic_noaa",
    ),
}
SETTINGS = [("rotate", v) for v in a.ROTATIONS] + [("lowres", v) for v in a.FACTORS]


def jpegs():
    """The original files of the official test split, in id order, and their labels."""
    rows, variants = a.lists()
    want = {f"{i}.jpg" for i, _ in rows["test"]}
    files = {}
    with tarfile.open(a.ARCHIVE, "r|gz") as tar:
        for m in tar:
            name = m.name.split("/")[-1]
            if m.isfile() and "/images/" in m.name and name in want:
                files[name] = tar.extractfile(m).read()
    assert len(files) == len(want)
    y = np.array([variants.index(v) for _, v in rows["test"]])
    return [files[f"{i}.jpg"] for i, _ in rows["test"]], y


def _square(b, scale_to=None):
    """The original, banner cut; the central square's box (as h.square), maybe JPEG-scaled."""
    from PIL import Image

    im = Image.open(io.BytesIO(b))
    w, hh = im.size
    s = min(w, hh - a.BANNER)
    x0, y0 = (w - s) // 2, (hh - a.BANNER - s) // 2
    if scale_to:
        im.draft("RGB", (math.ceil(w * scale_to / s), math.ceil(hh * scale_to / s)))
    kx, ky = w / im.size[0], hh / im.size[1]
    return im.convert("RGB"), (x0 / kx, y0 / ky, (x0 + s) / kx, (y0 + s) / ky)


def _orig(job):
    """Method 2 images from the original files: (n, size, size, 3) uint8, or two such for rotation."""
    from PIL import Image

    data, op, v, sign = job
    box, lanczos = Image.Resampling.BOX, Image.Resampling.LANCZOS
    out = []
    for b in data:
        if op == "rotate":
            im, r = _square(b)
            sq = im.crop(tuple(round(c) for c in r))
            w = h.warp(sq, "rotate", v, sign, "bicubic")
            out.append([np.asarray(w.resize((h.SMALL, h.SMALL), f)) for f in (box, lanczos)])  # fmt: skip
        else:
            size = round(h.SMALL * v)
            im, r = _square(b)
            row = [np.asarray(im.resize((size, size), f, r)) for f in (box, lanczos)]
            im, r = _square(b, size)
            row.append(np.asarray(im.resize((size, size), box, r)))
            out.append(row)
    return out


def up(small_f):
    """(n, s, s, 3) uint8 at 224 f px -> 224 px uint8, bilinear, as every path in R14."""
    import torch

    out = []
    for i in range(0, len(small_f), 64):
        z = torch.from_numpy(small_f[i : i + 64]).cuda().permute(0, 3, 1, 2).float()
        out.append(ds.resize(z, h.SMALL, "bilinear").byte().permute(0, 2, 3, 1).cpu().numpy())  # fmt: skip
    return np.concatenate(out)


def method3(small, f, tool):
    """pil_nearest or bicubic_noaa from the 224 px images, then back up bilinear."""
    import torch
    from PIL import Image
    from torch.nn import functional as F

    size = round(h.SMALL * f)
    if tool == "pil_nearest":
        down = np.stack([np.asarray(Image.fromarray(x).resize((size, size), Image.Resampling.NEAREST)) for x in small])  # fmt: skip
        return up(down)
    out = []
    for i in range(0, len(small), 64):
        z = torch.from_numpy(small[i : i + 64]).cuda().permute(0, 3, 1, 2).float()
        z = F.interpolate(z, (size, size), mode="bicubic", antialias=False).round().clamp(0, 255)  # fmt: skip
        out.append(ds.resize(z, h.SMALL, "bilinear").byte().permute(0, 2, 3, 1).cpu().numpy())  # fmt: skip
    return np.concatenate(out)


def score():
    if OUT.exists():
        sys.exit(f"{OUT.name} exists")
    comp = dict(np.load(COMPACT))
    data, y = jpegs()
    assert np.array_equal(y, comp["y"])
    with Pool(8) as pool:
        big = np.stack(pool.map(a._decode, data, 16))
    small = h.shrink(big)
    nets = h.load([t.CKPT / f"{arm}_s{s}.pt" for s in t.SEEDS for arm in a.ARMS])
    shape = (len(t.SEEDS), len(a.ARMS), len(y))
    g = np.arange(h.SMALL) + 0.5 - h.SMALL / 2
    disc = (g[:, None] ** 2 + g[None] ** 2) <= h.RADIUS**2
    res = {}

    def put(key, z, ref=None):
        res[f"right|{key}"] = h.predict(nets, z, y)[0].reshape(shape)
        if ref is not None:
            res[f"gap|{key}"] = np.abs(z.astype(np.int16) - ref.astype(np.int16))[:, disc].mean()  # fmt: skip

    for key, z in (("clean", small), ("lowres|0.25|+1|reference", a.lowres(big, small, 0.25, "reference"))):  # fmt: skip
        r = h.predict(nets, z, y)[0].reshape(shape)
        print(f"check {key}: same as the registered scores on {100 * (r == comp[f'right|{key}']).mean():.3f}% of (network, image)", flush=True)  # fmt: skip
    with Pool(8) as pool:
        for op, v in SETTINGS:
            for s in (1, -1) if op == "rotate" else (1,):
                jobs = [(data[i : i + 16], op, v, s) for i in range(0, len(data), 16)]
                made = [r for part in pool.map(_orig, jobs) for r in part]
                if op == "rotate":
                    ref = a.rotated(pool, big, small, v, s, "reference")
                    for k, tool in enumerate(("orig_box", "orig_lanczos")):
                        put(f"rotate|{v}|{s:+d}|{tool}", np.stack([m[k] for m in made]), ref)  # fmt: skip
                else:
                    ref = a.lowres(big, small, v, "reference")
                    for k, tool in enumerate(("orig_box", "orig_lanczos", "orig_jpeg")):
                        put(f"lowres|{v}|+1|{tool}", up(np.stack([m[k] for m in made])), ref)  # fmt: skip
                    for tool in ("pil_nearest", "bicubic_noaa"):
                        put(f"lowres|{v}|+1|{tool}", method3(small, v, tool), ref)
                print(f"scored {op} {v} {s:+d}", flush=True)
    np.savez_compressed(OUT, **res)


def report():
    d = dict(np.load(COMPACT))
    new = dict(np.load(OUT))
    d.update({k: v for k, v in new.items() if k.startswith("right|")})
    an = a.Analysis(d)
    pick_half, judge_half = an.half
    signs = {"rotate": (1, -1), "lowres": (1,)}
    summary = {}  # (truth role, test) -> lists
    print(
        f"{len(d['y'])} test images, {d['right|clean'].shape[0]} seeds; points of accuracy"
    )
    print(
        "Exploratory, after the registered result. Pick on even positions, judge on odd."
    )
    for op, v in SETTINGS:
        fam = a.FAMILY[op]
        pair = fam[:2]
        default = fam[0]
        print(f"\n{op} {v}")
        for tr in TRUTHS[op]:
            gaps = [float(new[f"gap|{op}|{v}|{s:+d}|{tr}"]) for s in signs[op]] if tr != "reference" else [0.0]  # fmt: skip
            dmg = (an.acc("none", op, v, "clean") - an.acc("none", op, v, tr)).mean()
            gains = "  ".join(f"{c} {an.gain(c, op, v, tr).mean():+.2f}" for c in fam)
            judge = {c: an.acc(c, op, v, tr)[:, judge_half] for c in fam}
            best = max(fam, key=lambda c: judge[c].mean())
            best2 = max(pair, key=lambda c: judge[c].mean())
            print(f" truth {tr}: gap to the reference {np.mean(gaps):.2f} grey levels; damage to none {dmg:.2f}")  # fmt: skip
            print(f"   gains under it: {gains}")
            print(f"   best on the judging half: {best}; of the pair: {best2}")
            for test in TESTS[op]:
                acc = [an.acc(c, op, v, test)[:, pick_half].mean() for c in fam]
                p = fam[int(np.argmax(acc))]
                p2 = pair[int(np.argmax(acc[:2]))]
                r = an.stat(judge[best] - judge[p])
                r2 = (judge[best2] - judge[p2]).mean()
                err = (
                    an.gain(default, op, v, test) - an.gain(default, op, v, tr)
                ).mean()
                print(f"   {test:13s} picks {p:12s} regret {r['mean']:+5.2f} [{r['img'][0]:+.2f}, {r['img'][1]:+.2f}]"  # fmt: skip
                      f"  pair: {p2:12s} {r2:+5.2f}   error of {default}'s gain {err:+6.2f}")  # fmt: skip
                key = (op, tr, test)
                summary.setdefault(key, []).append((r["mean"], r2, abs(err)))
    print("\nMEAN OVER THE SETTINGS: regret among all three | among the pair | absolute error of the default arm's gain")  # fmt: skip
    for op in ("rotate", "lowres"):
        print(f" {op} ({sum(1 for o, _ in SETTINGS if o == op)} settings)")
        for tr in TRUTHS[op]:
            print(f"  truth {tr}")
            for test in TESTS[op]:
                m = np.mean(summary[(op, tr, test)], 0)
                print(f"    {test:13s} {m[0]:5.2f} | {m[1]:5.2f} | {m[2]:6.2f}")


if __name__ == "__main__":
    {"score": score, "report": report}[sys.argv[1]]()
