"""R15, step 1: must a held-out test implementation also antialias, and does the choice it makes
hold under a truth that our code did not make?

usage: python -I src/r15_headroom.py prepare     archives -> 448 px arrays (official trainval only)
       python -I src/r15_headroom.py train       4 arms x 2 seeds (GPU)
       python -I src/r15_headroom.py measure     the quantities planned for experiment 30, on val
       SMOKE=1 ...                               the same on random data, in a separate folder

Exploratory design calibration, written before any Oxford-IIIT Pet image was decoded.

Experiment 29 (R14, FGVC-Aircraft) passed its registered test C: at factor 0.25, the arm picked
with a held-out implementation (torchvision's antialiased Resize) beat the arm picked with
nearest by +7.83 points under our reference. Exploratory checks after it
(src/r14_truths.py, src/r14_noref.py) found two things that experiment 30 tests prospectively:
- held-out implementations that do not antialias (PyTorch's bicubic without antialiasing,
  Pillow's nearest) picked the arm trained with nearest, as nearest did. So the rule needs a
  held-out implementation that also antialiases;
- the choice held under truths made from the original files with Pillow, not from our 448 px
  copy. The reference is our own implementation, so judging only by it is open to the charge of
  circular reasoning. Here every planned test must hold under two truths.

Data: the Oxford-IIIT Pet dataset (Parkhi et al. 2012), images.tar.gz and annotations.tar.gz
from the Oxford VGG site, 37 breeds. Official lists: trainval 3,680 and test 3,669 images
(annotations/trainval.txt and test.txt; the second column is the breed, 1 to 37). Step 1 splits
the official trainval list: within each breed, in name order, the 1st, 3rd, 5th, ... image goes
to train and the 2nd, 4th, ... to val. The registered run trains on all of trainval and tests on
the official test list, which is counted and never decoded here. Pet was not used in experiments
1-29. Each image's central square is stored at 448 px (bicubic, as h.square); many originals are
smaller than 448 px and are enlarged. The count is printed by prepare.

Everything else is as in src/r14_headroom.py: torchvision ResNet-50 with IMAGENET1K_V1 weights,
fine-tuned for 30 epochs (SGD, learning rate 0.01, cosine), 224 px input made from 448 px, a
centred disc of radius 105 px, random resized crops, flips and light colour changes, last epoch,
nothing selected on val. Four arms, seeds 0 and 1, all built by src/r12_headroom.py's batch, so
every arm of a seed shares crops, flips, colours and batch order:
- none: no further change;
- ds_nearest, ds_bilinear, ds_reference: with probability 0.5 a lower resolution, factor drawn
  from U[0.25, 1], as in experiments 27 and 29; PyTorch's default (nearest) is ds_nearest.

Tests on val, lower resolution, factors 0.75, 0.5, 0.375, 0.25, each from the 224 px image, down
to 224 f px and back up with bilinear (as in experiments 27 and 29), unless noted:
- training tools: nearest, bilinear;
- held out, antialiased: antialias (torchvision Resize's default), area (box average);
- held out, not antialiased: bicubic_noaa (PyTorch bicubic, antialias=False), pil_nearest
  (Pillow's NEAREST); both as in src/r14_truths.py;
- held out, Gaussian blur then nearest: gauss0.5, gauss1, gauss1.5, gauss2, sigma =
  s x (1/f - 1)/2, where s = 1 is scikit-image's default antialiasing (a copy of the blur of
  src/r14_dose.py; there, on FGVC-Aircraft, the pick at 0.25 moved from ds_nearest to
  ds_reference as s rose, s = 1 was not quite enough at 0.5, and s = 1.5 was; secondary only);
- truths: reference (the 448 px image straight to 224 f px with antialiased bicubic, as in
  experiment 29); orig_box (the original file's central square at full resolution straight to
  224 f px with Pillow's BOX, which averages the area each output pixel covers, as a sensor with
  larger pixels would); orig_lanczos (the same with Pillow's LANCZOS; secondary only).

Planned registered tests of experiment 30, both at factor 0.25, candidates ds_nearest,
ds_bilinear, ds_reference. The test images are split into halves (even and odd positions in
file order). On the first half each test implementation picks the candidate with the highest
accuracy (mean of seeds; ties go to the first); on the second half the picks are compared under
a truth:
- C, replication of experiment 29: the arm picked with antialias minus the arm picked with
  nearest;
- A, antialiasing is needed: the arm picked with antialias minus the arm picked with
  bicubic_noaa (held out, but without antialiasing).
Each is computed under the reference and under orig_box. In experiment 30 a test passes only if
it passes under both truths (an intersection-union test, so no further correction). C and A are
each at one-sided 2.5% (95% intervals, over images and over seeds), together at most 5%.

Decision, fixed before measuring: C, and separately A, becomes a primary test of experiment 30
if, on val, its two picks differ and its value is at least 1 point under both truths. A test
that misses this is registered as secondary only. If both miss, experiment 30 is not run.

Step 1 (2026-12-29, 2 seeds): C +3.26 under the reference and +2.56 under orig_box; A the same
(nearest and bicubic_noaa both picked ds_nearest, antialias picked ds_reference). So C and A are
both primary. The two seeds gave C = 5.11 and 1.41, so the registered run uses 8 seeds.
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
import r14_headroom as a14  # sets up h for experiment 29; changed below
import r14_truths as tr

from paths import DATA, RESULTS, ROOT

ds = a14.ds
h.CLASSES = 37
h.D = DATA / "pets"
h.W = h.D / ("smoke" if h.SMOKE else "v1")
IMAGES = h.D / "images.tar.gz"
NOTES = h.D / "annotations.tar.gz"
CKPT = ROOT / "ckpt" / ("r15_smoke" if h.SMOKE else "r15_headroom")
OUT = RESULTS / f"r15_headroom{'_smoke' if h.SMOKE else ''}.npz"
ARMS = ("none", "ds_nearest", "ds_bilinear", "ds_reference")
FAMILY = ARMS[1:]
SEEDS = (0, 1)
FACTORS = (0.75, 0.5, 0.375, 0.25)
TOOLS = ("nearest", "bilinear", "antialias", "area", "bicubic_noaa", "pil_nearest", "gauss0.5", "gauss1", "gauss1.5", "gauss2")  # fmt: skip
TRUTHS = ("reference", "orig_box", "orig_lanczos")
PRIMARY = {"C": ("antialias", "nearest"), "A": ("antialias", "bicubic_noaa")}


def lists():
    """{"trainval": [(name, breed 0-36)], "test": [...]}, in name order, from the official lists."""
    out = {}
    with tarfile.open(NOTES, "r:gz") as tar:
        for k in ("trainval", "test"):
            rows = tar.extractfile(f"annotations/{k}.txt").read().decode().split("\n")
            rows = [r.split() for r in rows if r.strip() and not r.startswith("#")]
            out[k] = sorted((r[0], int(r[1]) - 1) for r in rows)
    return out


def split(rows):
    """Step 1: within each breed, in name order, alternate train and val."""
    train, val = [], []
    for c in range(h.CLASSES):
        mine = [r for r in rows if r[1] == c]
        train += mine[0::2]
        val += mine[1::2]
    return sorted(train), sorted(val)


def files(names):
    """{name: the original file's bytes}, read from images.tar.gz."""
    want, got = {f"{n}.jpg" for n in names}, {}
    with tarfile.open(IMAGES, "r|gz") as tar:
        for m in tar:
            k = m.name.split("/")[-1]
            if m.isfile() and k in want:
                got[k] = tar.extractfile(m).read()
    assert len(got) == len(want), (len(got), len(want))
    return [got[f"{n}.jpg"] for n in names]


def _decode(b):
    from PIL import Image

    im = Image.open(io.BytesIO(b))
    return np.asarray(h.square(im)), min(im.size)


def read(rows):
    """448 px arrays in the order of rows, labels, names, the originals and their short sides."""
    data = files([n for n, _ in rows])
    with Pool(8) as pool:
        out = pool.map(_decode, data, 16)
    x = np.stack([o[0] for o in out])
    return x, np.array([c for _, c in rows]), np.array([n for n, _ in rows]), data, np.array([o[1] for o in out])  # fmt: skip


def prepare():
    h.W.mkdir(parents=True, exist_ok=True)
    if h.SMOKE:
        rng = np.random.default_rng(1)
        for name, n in (("train", 300), ("val", 200)):
            x = rng.integers(0, 256, (n, 28, 28, 3), np.uint8).repeat(16, 1).repeat(16, 2)  # fmt: skip
            y = np.arange(n) % h.CLASSES
            x[..., 0] = (y * 6).astype(np.uint8)[:, None, None]
            np.savez(h.W / f"{name}.npz", x=x, y=y)
        return
    rows = lists()
    train, val = split(rows["trainval"])
    print(f"official lists: trainval {len(rows['trainval'])}, test {len(rows['test'])} (not decoded); step 1: train {len(train)}, val {len(val)}", flush=True)  # fmt: skip
    for name, part in (("train", train), ("val", val)):
        x, y, names, _, short = read(part)
        np.savez(h.W / f"{name}.npz", x=x, y=y, name=names)
        print(f"{name} {x.shape}, per breed at least {np.bincount(y, minlength=h.CLASSES).min()}; short side below 448 px: {(short < h.BIG).sum()}, below 224: {(short < h.SMALL).sum()}, median {np.median(short):.0f}", flush=True)  # fmt: skip


def png(x):
    """Smoke runs only: a 448 px array as the bytes of a file, standing in for an original."""
    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(x).save(b, "PNG")
    return b.getvalue()


def _orig(job):
    """orig_box and orig_lanczos at 224 f px from the original files: (n, 2, s, s, 3) uint8."""
    from PIL import Image

    data, f = job
    size = round(h.SMALL * f)
    out = []
    for b in data:
        im = Image.open(io.BytesIO(b)).convert("RGB")
        s = min(im.size)
        x0, y0 = (im.width - s) // 2, (im.height - s) // 2
        box = (x0, y0, x0 + s, y0 + s)
        out.append([np.asarray(im.resize((size, size), k, box)) for k in (Image.Resampling.BOX, Image.Resampling.LANCZOS)])  # fmt: skip
    return np.array(out)


def blur(z, sigma):
    """(n, 3, k, k) float -> the same, Gaussian blurred; as src/r14_dose.py."""
    import torch
    from torch.nn import functional as F

    if sigma == 0:
        return z
    r = math.ceil(4 * sigma)
    x = torch.arange(-r, r + 1, device=z.device, dtype=z.dtype)
    k = torch.exp(-(x**2) / (2 * sigma**2))
    k = (k / k.sum()).repeat(3, 1, 1, 1)
    z = F.conv2d(F.pad(z, (r, r, 0, 0), mode="reflect"), k, groups=3)
    return F.conv2d(F.pad(z, (0, 0, r, r), mode="reflect"), k.transpose(2, 3), groups=3)


def gauss(small, f, s):
    import torch

    size = round(h.SMALL * f)
    out = []
    for i in range(0, len(small), 64):
        z = torch.from_numpy(small[i : i + 64]).cuda().permute(0, 3, 1, 2).float()
        z = blur(z, s * (1 / f - 1) / 2)
        out.append(ds.resize(ds.resize(z, size, "nearest"), h.SMALL, "bilinear").byte().permute(0, 2, 3, 1).cpu().numpy())  # fmt: skip
    return np.concatenate(out)


def lowres(big, small, f, tool):
    if tool in ("bicubic_noaa", "pil_nearest"):
        return tr.method3(small, f, tool)
    if tool.startswith("gauss"):
        return gauss(small, f, float(tool[5:]))
    return a14.lowres(big, small, f, tool)


def train():
    import torch

    d = np.load(h.W / "train.npz")
    fit(torch.from_numpy(d["x"]), torch.from_numpy(d["y"]).long().cuda(), SEEDS, CKPT)


def fit(x, y, seeds, ckpt):
    import torch

    print(f"{len(x)} training images", flush=True)
    ckpt.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for arm in ARMS:
            f = ckpt / f"{arm}_s{seed}.pt"
            if f.exists():
                continue
            g2 = torch.Generator("cuda").manual_seed(1000 + seed)
            h.fit(x, y, seed, lambda x, j, g, arm=arm, g2=g2: ds.batch(x, j, g, g2, arm), f)  # fmt: skip


def score_all(nets, big, y, data, seeds, log=print):
    """{key: (seed, arm, image) bool} for the clean images, every test and every truth."""
    shape = (len(seeds), len(ARMS), len(y))
    small = h.shrink(big)
    res = {"right|clean": h.predict(nets, small, y)[0].reshape(shape)}
    with Pool(8) as pool:
        for f in FACTORS:
            for tool in TOOLS + ("reference",):
                z = lowres(big, small, f, tool)
                res[f"right|lowres|{f}|+1|{tool}"] = h.predict(nets, z, y)[0].reshape(shape)  # fmt: skip
            made = np.concatenate(pool.map(_orig, [(data[i : i + 16], f) for i in range(0, len(data), 16)]))  # fmt: skip
            for k, tool in enumerate(("orig_box", "orig_lanczos")):
                res[f"right|lowres|{f}|+1|{tool}"] = h.predict(nets, tr.up(made[:, k]), y)[0].reshape(shape)  # fmt: skip
            log(f"scored lowres {f}")
    return res


def measure():
    d = np.load(h.W / "val.npz")
    if h.SMOKE:
        data = [png(x) for x in d["x"]]
    else:
        _, val = split(lists()["trainval"])
        assert list(d["name"]) == [n for n, _ in val]
        data = files(d["name"])
    nets = h.load([CKPT / f"{arm}_s{s}.pt" for s in SEEDS for arm in ARMS])
    res = score_all(nets, d["x"], d["y"], data, SEEDS, lambda m: print(m, flush=True))
    np.savez_compressed(OUT, y=d["y"], arms=np.array(ARMS), **res)
    Analysis(dict(np.load(OUT))).report(step1=True)


class Analysis(a14.Analysis):
    """The quantities of experiment 30 from a file of scores: (seed, arm, image) arrays."""

    def acc(self, arm, op, v, tool):
        i = ARMS.index(arm)
        if tool == "clean":
            return 100.0 * self.d["right|clean"][:, i]
        return 100.0 * self.d[f"right|lowres|{v}|+1|{tool}"][:, i]

    def pick(self, f, tool):
        acc = [self.acc(c, None, f, tool)[:, self.half[0]].mean() for c in FAMILY]
        return FAMILY[int(np.argmax(acc))]

    def compare(self, f, tool, versus, truth):
        p, q = self.pick(f, tool), self.pick(f, versus)
        j = self.half[1]
        return (
            p,
            q,
            self.acc(p, None, f, truth)[:, j] - self.acc(q, None, f, truth)[:, j],
        )

    def report(self, step1=False):
        print(f"{len(self.d['y'])} {'val' if step1 else 'test'} images, {self.d['right|clean'].shape[0]} seeds; points of accuracy")  # fmt: skip
        print("\nfactor 0.25: pick on the first half, compare on the second half under each truth")  # fmt: skip
        verdict = {}
        for name, (tool, versus) in PRIMARY.items():
            ok = []
            for truth in TRUTHS[:2]:
                p, q, d = self.compare(0.25, tool, versus, truth)
                r = self.line(f"{name} under {truth:9s}: {tool} picks {p}, {versus} picks {q}", d)  # fmt: skip
                ok.append((p != q and r["mean"] >= 1) if step1 else a14.lower(r) > 0)
            verdict[name] = all(ok)
        if step1:
            print("\nDECISION: " + "; ".join(f"{k} {'primary' if v else 'secondary only'}" for k, v in verdict.items())  # fmt: skip
                  + ("; experiment 30 is not run" if not any(verdict.values()) else ""))  # fmt: skip
        else:
            for k, v in verdict.items():
                print(f"  {k}: {'PASS' if v else 'FAIL'} (a pass needs both truths)")
        self.secondary()

    def secondary(self):
        print("\nSECONDARY")
        for f in FACTORS:
            print(f" lowres {f}")
            for t in TOOLS + TRUTHS:
                self.line(f"damage none, {t}", self.acc("none", None, f, "clean") - self.acc("none", None, f, t))  # fmt: skip
            for arm in FAMILY:
                for t in TOOLS + TRUTHS:
                    self.line(
                        f"gain {arm}, tested with {t}", self.gain(arm, None, f, t)
                    )
            for truth in TRUTHS:
                for t in TOOLS:
                    self.line(f"error of ds_nearest's gain, {t} vs {truth}", self.gain("ds_nearest", None, f, t) - self.gain("ds_nearest", None, f, truth))  # fmt: skip
            for truth in TRUTHS:
                best = max(FAMILY, key=lambda c: self.acc(c, None, f, truth)[:, self.half[1]].mean())  # fmt: skip
                for t in TOOLS + TRUTHS:
                    p = self.pick(f, t)
                    q = self.acc(best, None, f, truth)[:, self.half[1]] - self.acc(p, None, f, truth)[:, self.half[1]]  # fmt: skip
                    self.line(f"under {truth}: pick with {t} -> {p}, regret vs {best}", q)  # fmt: skip
        print(" accuracy without a change")
        for arm in ARMS:
            self.line(arm, self.acc(arm, None, None, "clean"))


if __name__ == "__main__":
    {"prepare": prepare, "train": train, "measure": measure}[sys.argv[1]]()
