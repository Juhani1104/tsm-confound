"""R11, step 1: does a standard augmentation recipe inflate the gain, as the rotation arms of R9 did?

usage: python -I src/r11_headroom.py train | measure      (SMOKE=1: random data)

Exploratory design calibration on the step-1 split of experiment 24 (Imagewoof train folder,
80/20 per class); the official val folder is not read. torchvision's AutoAugment, RandAugment
and TrivialAugmentWide warp images with nearest neighbour by default (interpolation=NEAREST in
ext/tvlib/torchvision/transforms/autoaugment.py). Everything is as in src/r9_headroom.py
(pretrained ResNet-50 V1, SGD recipe, 448 px storage, 224 px input, disc mask), except that the
training images also get one TrivialAugmentWide operation each:

- the 14 operations and 31 magnitude bins of torchvision's TrivialAugmentWide (shear and
  translate along x and y, rotate up to 135 degrees, brightness, colour, contrast, sharpness,
  posterize, solarize, autocontrast, equalize, identity), drawn uniformly, with a random sign;
- arms differ only in how the five geometric operations are drawn: `ta_nearest` (torchvision's
  default) and `ta_bilinear` warp the 224 px crop; `ta_reference` applies the crop and the
  operation together to the 448 px image (bicubic), then shrinks as usual;
- the operations come from their own random stream, so crops, flips and colours are those of
  the network without augmentation from step 1 of experiment 24 (`ckpt/r9_headroom/none_s0.pt`),
  which is the comparison arm here.

One seed per arm. The output is the gain of each arm over that network on the validation images,
with the change made by each tool, and the inflation (gain under the tool minus gain under the
reference), to set the expected ranges of a registered experiment.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_headroom as h
import r9_headroom  # noqa: F401  (switches r8_headroom to Imagewoof)
from r7_train import theta

from paths import RESULTS, ROOT

ARMS = ("ta_nearest", "ta_bilinear", "ta_reference")
SEED = 0
NONE = ROOT / "ckpt" / ("r9_smoke" if h.SMOKE else "r9_headroom") / f"none_s{SEED}.pt"
CKPT = ROOT / "ckpt" / ("r11_smoke" if h.SMOKE else "r11_headroom")
OUT = RESULTS / f"r11_headroom{'_smoke' if h.SMOKE else ''}.npz"
TOOLS = ("nearest", "bilinear", "reference")
CHANGES = (
    ("rotate", 5),
    ("rotate", 15),
    ("rotate", 30),
    ("shear", 15),
    ("translate", 0.5),
)
BINS = 31
GEOMETRIC = 5  # operations 1-5: shear x, shear y, translate x, translate y, rotate


def ta_matrix(op, mag):
    """2x3 output -> input maps in normalised coordinates for the geometric operations (n,)."""
    import torch

    n = len(op)
    a = torch.zeros(n, 2, 3, device=mag.device)
    a[:, 0, 0] = a[:, 1, 1] = 1
    shear = mag * 0.99  # tan of the shear angle, as torchvision's degrees(atan(m))
    shift = mag * 32 * 2 / h.SMALL  # 32 px at most, at 224 px
    a[op == 1, 0, 1] = shear[op == 1]
    a[op == 2, 1, 0] = shear[op == 2]
    a[op == 3, 0, 2] = -shift[op == 3]
    a[op == 4, 1, 2] = -shift[op == 4]
    r = op == 5
    if r.any():
        a[r] = theta(mag[r] * 135)
    return a


def colour(z, op, m):
    """One TrivialAugmentWide colour operation on a uint8 (3, 224, 224) image."""
    from torchvision.transforms import functional as F

    f = 1 + 0.99 * m
    if op == 6:
        return F.adjust_brightness(z, f)
    if op == 7:
        return F.adjust_saturation(z, f)
    if op == 8:
        return F.adjust_contrast(z, f)
    if op == 9:
        return F.adjust_sharpness(z, f)
    if op == 10:
        return F.posterize(z, int(8 - round(abs(m) * (BINS - 1) / 5)))
    if op == 11:
        return F.solarize(z, 255.0 * (1 - abs(m)))
    if op == 12:
        return F.autocontrast(z)
    if op == 13:
        return F.equalize(z)
    return z


def batch(x, j, g, g2, arm):
    """Crops, flips and colours as h.crops (same random stream); one TA operation from g2."""
    import torch
    from torch.nn import functional as F

    n = len(j)
    xs = x[j.cpu()].cuda(non_blocking=True)
    u = torch.rand(n, 4, device="cuda", generator=g)
    c = torch.rand(n, 2, 1, 1, 1, device="cuda", generator=g)
    op = torch.randint(0, 14, (n,), device="cuda", generator=g2)
    m = torch.randint(0, BINS, (n,), device="cuda", generator=g2).float() / (BINS - 1)
    sign = torch.randint(0, 2, (n,), device="cuda", generator=g2) * 2 - 1
    m = m * sign  # signed magnitude in [-1, 1]
    if (
        arm == "none"
    ):  # the same random numbers, no operation (used by src/r11_train.py)
        op = torch.zeros_like(op)
    s = (h.BIG * (0.5 + 0.5 * u[:, 0]) ** 0.5).round().long()
    a = (u[:, 1] * (h.BIG - s + 1)).long()
    b = (u[:, 2] * (h.BIG - s + 1)).long()
    geo = (op >= 1) & (op <= GEOMETRIC)
    out = torch.empty(n, 3, h.SMALL, h.SMALL, device="cuda")
    for i in range(n):
        if arm == "ta_reference" and geo[i]:
            continue
        z = xs[i : i + 1, a[i] : a[i] + s[i], b[i] : b[i] + s[i]].permute(0, 3, 1, 2).float()  # fmt: skip
        out[i] = F.interpolate(z, (h.SMALL, h.SMALL), mode="bilinear", antialias=True)[0]  # fmt: skip
    if geo.any():
        k = geo.nonzero()[:, 0]
        t = ta_matrix(op[k], m[k])
        if arm == "ta_reference":
            half = h.BIG / 2
            sc = (s[k] / h.BIG)[:, None, None]
            t = t * sc
            t[:, 0, 2] += (b[k] + s[k] / 2) / half - 1
            t[:, 1, 2] += (a[k] + s[k] / 2) / half - 1
            z = xs[k].permute(0, 3, 1, 2).float()
            z = F.grid_sample(z, F.affine_grid(t, z.shape, align_corners=False), "bicubic", "zeros", align_corners=False)  # fmt: skip
            out[k] = F.interpolate(z.clamp(0, 255), (h.SMALL, h.SMALL), mode="bilinear", antialias=True)  # fmt: skip
        else:
            mode = arm.removeprefix("ta_")
            z = out[k].round()
            z = F.grid_sample(z, F.affine_grid(t, z.shape, align_corners=False), mode, "zeros", align_corners=False)  # fmt: skip
            out[k] = (z + 1e-3).floor().clamp(0, 255)
    for i in (op > GEOMETRIC).nonzero()[:, 0].tolist():
        z = out[i].round().clamp(0, 255).byte()
        out[i] = colour(z, int(op[i]), float(m[i])).float()
    flip = u[:, 3] < 0.5
    out[flip] = out[flip].flip(3)
    out = (out - 118) * (0.8 + 0.4 * c[:, 0]) + 118 + 50 * (c[:, 1] - 0.5)
    return out.clamp(0, 255)


def train():
    import torch

    d = np.load(h.W / "train.npz")
    x = torch.from_numpy(d["x"]).pin_memory()
    y = torch.from_numpy(d["y"]).long().cuda()
    CKPT.mkdir(parents=True, exist_ok=True)
    assert NONE.exists(), NONE
    for arm in ARMS:
        f = CKPT / f"{arm}_s{SEED}.pt"
        if f.exists():
            continue
        g2 = torch.Generator("cuda").manual_seed(1000 + SEED)
        h.fit(x, y, SEED, lambda x, j, g, arm=arm, g2=g2: batch(x, j, g, g2, arm), f)


def measure():
    d = np.load(h.W / "val.npz")
    big, y = d["x"], d["y"]
    names = ("none",) + ARMS
    nets = h.load([NONE] + [CKPT / f"{a}_s{SEED}.pt" for a in ARMS])
    small = h.shrink(big)
    res = {"clean": h.predict(nets, small, y)[0]}
    with Pool(8) as pool:
        for op, v in CHANGES:
            for sgn in (1, -1):
                for tool in TOOLS:
                    out = h.changed(pool, big, small, op, v, sgn, tool)
                    res[f"{op}|{v}|{sgn:+d}|{tool}"] = h.predict(nets, out, y)[0]
    np.savez_compressed(OUT, y=y, arms=np.array(names), **res)
    draws = np.random.default_rng(20261225).integers(0, len(y), (5000, len(y)))

    def acc(op, v, tool):
        return np.mean([res[f"{op}|{v}|{s:+d}|{tool}"] for s in (1, -1)], 0) * 100.0

    def line(label, per_image):
        lo, hi = np.percentile(per_image[draws].mean(1), [2.5, 97.5])
        print(f"  {label:46s} {per_image.mean():+6.2f} [{lo:+.2f}, {hi:+.2f}]")

    print(f"{len(y)} val images, seed {SEED}; arms {', '.join(names)}")
    print("clean accuracy " + ", ".join(f"{a} {100 * res['clean'][i].mean():.2f}" for i, a in enumerate(names)))  # fmt: skip
    print("points of accuracy, mean of the two directions [95% over images]")
    for op, v in CHANGES:
        print(f" {op} {v}")
        for tool in TOOLS:
            line(f"damage none, {tool}", 100.0 * res["clean"][0] - acc(op, v, tool)[0])
        for i, arm in enumerate(ARMS, 1):
            for tool in TOOLS:
                line(f"gain {arm} on {tool}", acc(op, v, tool)[i] - acc(op, v, tool)[0])
            for tool in ("nearest", "bilinear"):
                gain = acc(op, v, tool)[i] - acc(op, v, tool)[0]
                ref = acc(op, v, "reference")[i] - acc(op, v, "reference")[0]
                line(f"inflation {arm} on {tool}", gain - ref)
        for tool in ("nearest", "reference"):
            line(f"ta_nearest - ta_reference on {tool}", acc(op, v, tool)[1] - acc(op, v, tool)[3])  # fmt: skip


if __name__ == "__main__":
    {"train": train, "measure": measure}[sys.argv[1]]()
