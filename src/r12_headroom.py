"""R12, step 1: does downscaling without antialiasing inflate the gain, as rotation did?

usage: python -I src/r12_headroom.py damage      the networks of step 1 of experiment 24, no training
       python -I src/r12_headroom.py train       3 networks trained with lower resolutions (GPU)
       python -I src/r12_headroom.py measure     their gain and inflation
       SMOKE=1 ...                               the same on random data

Exploratory design calibration on the step-1 split of experiment 24 (Imagewoof train folder,
80/20 per class); the official val folder is not read. Experiments 22-26 changed images by
warping them (rotation, shear). Here the change is a lower resolution: the 224 px input is
shrunk to 224 x f px and resized back to 224 px, as when a network sees an image taken at a
lower resolution. The way back is the same for every tool (bilinear). The way down differs:

- `nearest`: torch.nn.functional.interpolate with its defaults (mode="nearest", no antialiasing);
- `bilinear`: the same with mode="bilinear", antialias=False (also the default of OpenCV's
  resize and of tf.image.resize);
- `antialias`: mode="bilinear", antialias=True, as torchvision's Resize does by default;
- `reference`: the 448 px image shrunk directly to 224 x f px, bicubic with antialiasing.

Every image is rounded to 8 bits after each resize. `damage` gives, for the networks without
rotation of step 1 of experiment 24 (`ckpt/r9_headroom/none_s{0,1,2}.pt`), the damage of each
tool (clean accuracy minus accuracy after the change, mean of the 3 networks) and the excess
damage (damage under a tool minus damage under the reference). In experiments 23-26 the
inflation of the arm trained with a tool was close to its excess damage.

`train` fine-tunes one network per arm and seed (0, 1, 2) as in step 1 of experiment 24, except that each
training image, with probability 0.5, gets the change with a factor drawn uniformly from 0.25
to 1: `ds_nearest` and `ds_bilinear` shrink the 224 px crop with that tool; `ds_reference`
shrinks the crop of the 448 px image directly. The draws come from their own random stream, so
crops, flips and colours are those of `ckpt/r9_headroom/none_s{seed}.pt`, the comparison arm.
`measure` gives each arm's gain over that network under each tool, and its inflation.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_headroom as h
import r9_headroom  # noqa: F401  (switches r8_headroom to Imagewoof)

from paths import RESULTS, ROOT

NONE = [ROOT / "ckpt" / ("r9_smoke" if h.SMOKE else "r9_headroom") / f"none_s{s}.pt" for s in h.SEEDS]  # fmt: skip
OUT = RESULTS / f"r12_damage{'_smoke' if h.SMOKE else ''}.npz"
CKPT = ROOT / "ckpt" / ("r12_smoke" if h.SMOKE else "r12_headroom")
OUT_ARMS = RESULTS / f"r12_headroom{'_smoke' if h.SMOKE else ''}.npz"
ARMS = ("ds_nearest", "ds_bilinear", "ds_reference")
SEEDS = h.SEEDS
TOOLS = ("nearest", "bilinear", "antialias", "reference")
FACTORS = (0.75, 0.5, 0.375, 0.25)


def resize(z, size, tool):
    """(n, 3, s, s) float 0..255 -> (n, 3, size, size), rounded to 8 bits."""
    from torch.nn import functional as F

    if tool == "nearest":
        z = F.interpolate(z, (size, size))
    elif tool == "reference":
        z = F.interpolate(z, (size, size), mode="bicubic", antialias=True)
    else:
        z = F.interpolate(z, (size, size), mode="bilinear", antialias=tool == "antialias")  # fmt: skip
    return z.round().clamp(0, 255)


def lowres(big, small, f, tool):
    """224 px uint8 images after the change: down to 224 x f px by the tool, back up bilinear."""
    import torch

    size = round(h.SMALL * f)
    src = big if tool == "reference" else small
    out = []
    for i in range(0, len(src), 64):
        z = torch.from_numpy(src[i : i + 64]).cuda().permute(0, 3, 1, 2).float()
        z = resize(resize(z, size, tool), h.SMALL, "bilinear")
        out.append(z.byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


def damage():
    d = np.load(h.W / "val.npz")
    big, y = d["x"], d["y"]
    nets = h.load(NONE)
    small = h.shrink(big)
    disc = nets[0].disc.cpu().numpy().astype(bool)
    assert np.array_equal(lowres(big[:16], small[:16], 1, "bilinear"), small[:16])
    res = {"clean": h.predict(nets, small, y)[0]}
    gap = {}
    for f in FACTORS:
        out = {t: lowres(big, small, f, t) for t in TOOLS}
        for t in TOOLS:
            res[f"{f}|{t}"] = h.predict(nets, out[t], y)[0]
            gap[f, t] = abs(out[t].astype(np.int16) - out["reference"])[:, disc].mean()
    np.savez_compressed(OUT, y=y, **res)
    draws = np.random.default_rng(20261225).integers(0, len(y), (5000, len(y)))

    def line(label, per_net_image):
        q = per_net_image.mean(0)
        lo, hi = np.percentile(q[draws].mean(1), [2.5, 97.5])
        print(f"  {label:34s} {q.mean():+6.2f} [{lo:+.2f}, {hi:+.2f}]  {np.round(per_net_image.mean(1), 2)}")  # fmt: skip

    print(f"{len(y)} val images; clean accuracy per network {np.round(100 * res['clean'].mean(1), 2)}")  # fmt: skip
    print("points of accuracy, mean of the networks [95% over images] (per network); mean pixel gap to the reference")  # fmt: skip
    for f in FACTORS:
        print(f" factor {f} ({round(h.SMALL * f)} px)")
        dmg = {t: 100.0 * (res["clean"] * 1.0 - res[f"{f}|{t}"]) for t in TOOLS}
        for t in TOOLS:
            line(f"damage {t}  (gap {gap[f, t]:.2f})", dmg[t])
        for t in TOOLS[:3]:
            line(f"excess damage {t}", dmg[t] - dmg["reference"])


def batch(x, j, g, g2, arm):
    """Crops, flips and colours as h.crops (same random stream); the change from g2."""
    import torch
    from torch.nn import functional as F

    n = len(j)
    xs = x[j.cpu()].cuda(non_blocking=True)
    u = torch.rand(n, 4, device="cuda", generator=g)
    c = torch.rand(n, 2, 1, 1, 1, device="cuda", generator=g)
    apply = torch.rand(n, device="cuda", generator=g2) < 0.5
    f = 0.25 + 0.75 * torch.rand(n, device="cuda", generator=g2)
    size = (h.SMALL * f).round().long().tolist()
    s = (h.BIG * (0.5 + 0.5 * u[:, 0]) ** 0.5).round().long().tolist()
    a = (u[:, 1] * (h.BIG - torch.tensor(s, device="cuda") + 1)).long().tolist()
    b = (u[:, 2] * (h.BIG - torch.tensor(s, device="cuda") + 1)).long().tolist()
    tool = arm.removeprefix("ds_")
    out = torch.empty(n, 3, h.SMALL, h.SMALL, device="cuda")
    for i in range(n):
        z = xs[i : i + 1, a[i] : a[i] + s[i], b[i] : b[i] + s[i]].permute(0, 3, 1, 2).float()  # fmt: skip
        if arm != "none" and apply[i] and size[i] < h.SMALL:
            if tool != "reference":
                z = resize(z, h.SMALL, "antialias")
            out[i] = resize(resize(z, size[i], tool), h.SMALL, "bilinear")[0]
        else:
            out[i] = F.interpolate(z, (h.SMALL, h.SMALL), mode="bilinear", antialias=True)[0]  # fmt: skip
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
    for seed in SEEDS:
        assert NONE[seed].exists(), NONE[seed]
        for arm in ARMS:
            f = CKPT / f"{arm}_s{seed}.pt"
            if f.exists():
                continue
            g2 = torch.Generator("cuda").manual_seed(1000 + seed)
            h.fit(x, y, seed, lambda x, j, g, arm=arm, g2=g2: batch(x, j, g, g2, arm), f)  # fmt: skip


def measure():
    d = np.load(h.W / "val.npz")
    big, y = d["x"], d["y"]
    names = ("none",) + ARMS
    nets = h.load([f for s in SEEDS for f in [NONE[s]] + [CKPT / f"{a}_s{s}.pt" for a in ARMS]])  # fmt: skip
    small = h.shrink(big)
    res = {"clean": h.predict(nets, small, y)[0]}
    for f in FACTORS:
        for t in TOOLS:
            res[f"{f}|{t}"] = h.predict(nets, lowres(big, small, f, t), y)[0]
    np.savez_compressed(OUT_ARMS, y=y, arms=np.array(names), **res)
    draws = np.random.default_rng(20261225).integers(0, len(y), (5000, len(y)))

    def acc(key):
        """(seed, arm, image), points."""
        return res[key].reshape(len(SEEDS), len(names), -1) * 100.0

    def line(label, q):
        """q: (seed, image)."""
        per_image = q.mean(0)
        lo, hi = np.percentile(per_image[draws].mean(1), [2.5, 97.5])
        print(f"  {label:44s} {per_image.mean():+6.2f} [{lo:+.2f}, {hi:+.2f}]  {np.round(q.mean(1), 2)}")  # fmt: skip

    clean = acc("clean")
    print(f"{len(y)} val images, seeds {SEEDS}; arms {', '.join(names)}")
    print("clean accuracy " + ", ".join(f"{a} {clean[:, i].mean():.2f}" for i, a in enumerate(names)))  # fmt: skip
    print("points of accuracy, mean of seeds [95% over images] (per seed)")
    for f in FACTORS:
        print(f" factor {f} ({round(h.SMALL * f)} px)")
        a = {t: acc(f"{f}|{t}") for t in TOOLS}
        for t in TOOLS:
            line(f"damage none, {t}", clean[:, 0] - a[t][:, 0])
        for i, arm in enumerate(ARMS, 1):
            for t in TOOLS:
                line(f"gain {arm} on {t}", a[t][:, i] - a[t][:, 0])
            for t in TOOLS[:3]:
                gain = a[t][:, i] - a[t][:, 0]
                ref = a["reference"][:, i] - a["reference"][:, 0]
                line(f"inflation {arm} on {t}", gain - ref)
        for t in ("nearest", "bilinear", "reference"):
            for i, arm in ((1, "ds_nearest"), (2, "ds_bilinear")):
                line(f"{arm} - ds_reference on {t}", a[t][:, i] - a[t][:, 3])


if __name__ == "__main__":
    {"damage": damage, "train": train, "measure": measure}[sys.argv[1]]()
