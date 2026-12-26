"""R14, step 1: does a test with an implementation that no candidate was trained with give the
right answer, where a test with the training tool does not?

usage: python -I src/r14_headroom.py prepare     archive -> 448 px arrays (official train and val)
       python -I src/r14_headroom.py check       the held-out implementations against Pillow
       python -I src/r14_headroom.py train       7 arms x 2 seeds (GPU)
       python -I src/r14_headroom.py measure     the quantities planned for experiment 29, on val
       SMOKE=1 ...                               the same on random data, in a separate folder

Exploratory design calibration, written before any FGVC-Aircraft image was decoded. The
exploratory analysis of experiments 22-28 (src/decisions.py) suggested a check that anyone can
run without a reference (src/toolcheck.py): test every candidate with an implementation of the
change that none of the candidates was trained with. Experiment 29 (R14) is to test that check
prospectively, on data that experiments 22-28 never used, for two decisions:

- E, the estimate: how much robustness does the default recipe add? For rotation, testing with
  the training tool overstated the gain of torchvision's default (nearest) by 0.5 to 21 points
  in experiments 22-28; a held-out implementation (Pillow's bicubic) was 0.42 points from the
  reference on average.
- C, the choice: which implementation should one train with? For a lower resolution at factor
  0.25 (experiment 27), testing with the training tool picked the arm trained with that tool,
  which was 2.21 points worse under the reference than the best arm; testing with a held-out
  implementation (torchvision's antialiased Resize) picked the best arm.
  For rotation, the arms differed by only 0.3-0.4 points under the reference (pretrained
  networks), so rotation serves E and lower resolution serves C. That split was chosen after
  seeing experiments 22-28.

Data: FGVC-Aircraft 2013b (fgvc-aircraft-2013b.tar.gz from the Oxford VGG site), 100 variants,
official splits: train 3,334, val 3,333, test 3,333 images. Each image loses its bottom 20 rows
(the copyright banner, as the dataset's README says), then its central square is stored at
448 px (bicubic). Step 1 fine-tunes on the official train split and measures on the official val
split. The test split is counted and never decoded here.

Everything else is as in src/r9_headroom.py: torchvision ResNet-50 with IMAGENET1K_V1 weights,
fine-tuned for 30 epochs (SGD, learning rate 0.01, cosine), 224 px input made from 448 px, a
centred disc of radius 105 px, random resized crops, flips and light colour changes. Seven arms,
seeds 0 and 1, last epoch, nothing selected on val:

- none: no further change;
- ta_nearest, ta_bilinear, ta_reference: one TrivialAugmentWide operation per image, as in
  src/r11_headroom.py; torchvision's default interpolation is nearest;
- ds_nearest, ds_bilinear, ds_reference: with probability 0.5 a lower resolution, factor drawn
  from U[0.25, 1], as in src/r12_headroom.py; torch.nn.functional.interpolate's default is nearest.

All arms of a seed share crops, flips, colours and batch order (stream g); the TrivialAugment
and lower-resolution draws come from a second stream (seed 1000 + seed).

Tests on val, each with every implementation:
- rotation 5, 15, 30 degrees, both directions averaged: nearest and bilinear (the training
  tools), bicubic (Pillow, held out), spline (scipy.ndimage cubic spline, held out, a second
  library), reference (bicubic on the 448 px image, then shrunk);
- lower resolution, factors 0.75, 0.5, 0.375, 0.25: nearest and bilinear (training tools),
  antialias (torchvision Resize's default, held out), area (box average, as OpenCV's INTER_AREA,
  held out), reference (the 448 px image shrunk directly with antialiased bicubic).

Planned registered tests of experiment 29 (computed here on val, to set expected ranges):
- E, rotation 15, default arm ta_nearest. E1: its gain over none tested with bicubic minus its
  gain tested with the reference lies within (-1, +1). E2: its gain tested with nearest minus its
  gain tested with the reference exceeds +1.
- C, lower resolution 0.25, candidates ds_nearest, ds_bilinear, ds_reference. The test images
  are split into halves (even and odd positions in file order). On the first half each test
  picks the candidate with the highest accuracy (mean of seeds); on the second half, C is the
  accuracy under the reference of the arm picked with antialias minus that of the arm picked
  with nearest.

Decision, fixed before measuring: E becomes a primary test of experiment 29 if, on val,
|E1| <= 0.5 and E2 >= 2; C does if the two tests pick different arms and C >= 1. A part that
misses its condition is registered as secondary only. If both miss, experiment 29 is not run.

Step 1 (2026-12-26, 2 seeds): E1 +0.93, E2 +16.41; C +9.09 (antialias picked ds_reference,
nearest picked ds_nearest). So E is secondary only and C is the one primary test.
"""

import io
import os
import sys
import tarfile
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_headroom as h
import r9_headroom  # noqa: F401  (switches r8_headroom to Imagewoof; undone below)
import r11_headroom as ta
import r12_headroom as ds

from paths import DATA, RESULTS, ROOT

h.CLASSES = 100
h.D = DATA / "aircraft"
h.W = h.D / ("smoke" if h.SMOKE else "v1")
ARCHIVE = h.D / "fgvc-aircraft-2013b.tar.gz"
CKPT = ROOT / "ckpt" / ("r14_smoke" if h.SMOKE else "r14_headroom")
OUT = RESULTS / f"r14_headroom{'_smoke' if h.SMOKE else ''}.npz"
BANNER = 20
ARMS = ("none", "ta_nearest", "ta_bilinear", "ta_reference", "ds_nearest", "ds_bilinear", "ds_reference")  # fmt: skip
SEEDS = (0, 1)
ROTATIONS = (5, 15, 30)
FACTORS = (0.75, 0.5, 0.375, 0.25)
ROT_TOOLS = ("nearest", "bilinear", "bicubic", "spline", "reference")
LOW_TOOLS = ("nearest", "bilinear", "antialias", "area", "reference")
HELD = {"rotate": ("bicubic", "spline"), "lowres": ("antialias", "area")}
FAMILY = {"rotate": ("ta_nearest", "ta_bilinear", "ta_reference"),
          "lowres": ("ds_nearest", "ds_bilinear", "ds_reference")}  # fmt: skip
DRAWS, BOOT_SEED = 20000, 20261227


def _decode(job):
    from PIL import Image

    im = Image.open(io.BytesIO(job)).convert("RGB")
    return np.asarray(h.square(im.crop((0, 0, im.width, im.height - BANNER))))


def lists():
    """{split: [(image id, variant)]} from the official lists, and the 100 variants in order."""
    out, variants = {}, None
    with tarfile.open(ARCHIVE, "r|gz") as tar:
        for m in tar:
            name = m.name.split("/")[-1]
            if name == "variants.txt":
                variants = tar.extractfile(m).read().decode().splitlines()
            for k in ("train", "val", "test"):
                if name == f"images_variant_{k}.txt":
                    rows = tar.extractfile(m).read().decode().splitlines()
                    out[k] = sorted(tuple(r.split(" ", 1)) for r in rows)
            if variants and len(out) == 3:
                break
    assert variants and len(variants) == 100 and len(out) == 3
    return out, variants


def read(split):
    """Images of one official split, in id order, decoded from the archive, and labels."""
    rows, variants = lists()
    want = {f"{i}.jpg": v for i, v in rows[split]}
    files = {}
    with tarfile.open(ARCHIVE, "r|gz") as tar:
        for m in tar:
            name = m.name.split("/")[-1]
            if m.isfile() and "/images/" in m.name and name in want:
                files[name] = tar.extractfile(m).read()
    assert len(files) == len(want)
    with Pool(8) as pool:
        x = np.stack(pool.map(_decode, [files[f"{i}.jpg"] for i, _ in rows[split]], 16))
    return x, np.array([variants.index(v) for _, v in rows[split]]), np.array([i for i, _ in rows[split]])  # fmt: skip


def prepare():
    h.W.mkdir(parents=True, exist_ok=True)
    if h.SMOKE:
        rng = np.random.default_rng(1)
        for name, n in (("train", 300), ("val", 200)):
            x = rng.integers(0, 256, (n, 28, 28, 3), np.uint8).repeat(16, 1).repeat(16, 2)  # fmt: skip
            y = np.arange(n) % h.CLASSES
            x[..., 0] = (y * 2.5).astype(np.uint8)[:, None, None]
            np.savez(h.W / f"{name}.npz", x=x, y=y)
        return
    rows, _ = lists()
    print(f"official splits: train {len(rows['train'])}, val {len(rows['val'])}, test {len(rows['test'])} (not decoded)", flush=True)  # fmt: skip
    for name in ("train", "val"):
        x, y, ids = read(name)
        np.savez(h.W / f"{name}.npz", x=x, y=y, id=ids)
        print(name, x.shape, np.bincount(y, minlength=h.CLASSES).min(), "per class at least", flush=True)  # fmt: skip


def pillow_coef(op, v, sign, n):
    """Pillow's output -> input map (continuous coordinates, (x, y)), as in h.warp."""
    a, t = h.matrix(op, v, sign)
    c = np.full(2, n / 2)
    return a, c - a @ c + t * n


def _spline(job):
    """Pillow's affine map, sampled with scipy.ndimage's cubic spline instead of Pillow."""
    from scipy import ndimage

    x, op, v, sign, order = job
    n = x.shape[1]
    a, off = pillow_coef(op, v, sign, n)
    # pixel centres: continuous = index + 0.5; scipy works on (row, col) = (y, x)
    off = a @ np.full(2, 0.5) + off - 0.5
    m, o = a[::-1, ::-1], off[::-1]
    out = np.empty_like(x)
    for k, im in enumerate(x):
        for ch in range(3):
            z = ndimage.affine_transform(im[..., ch].astype(np.float64), m, o, order=order, mode="constant", cval=0.0)  # fmt: skip
            out[k, ..., ch] = np.clip(np.round(z), 0, 255)
    return out


def rotated(pool, big, small, v, sign, tool):
    if tool != "spline":
        return h.changed(pool, big, small, "rotate", v, sign, tool)
    jobs = [(small[i : i + 16], "rotate", v, sign, 3) for i in range(0, len(small), 16)]
    return np.concatenate(pool.map(_spline, jobs))


def lowres(big, small, f, tool):
    """As src/r12_headroom.py, plus area: the 224 px image box-averaged down, back up bilinear."""
    if tool != "area":
        return ds.lowres(big, small, f, tool)
    import torch
    from torch.nn import functional as F

    size = round(h.SMALL * f)
    out = []
    for i in range(0, len(small), 64):
        z = torch.from_numpy(small[i : i + 64]).cuda().permute(0, 3, 1, 2).float()
        z = F.interpolate(z, (size, size), mode="area").round().clamp(0, 255)
        z = ds.resize(z, h.SMALL, "bilinear")
        out.append(z.byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


def check():
    """scipy with spline order 0 and 1 against Pillow's nearest and bilinear (same map), and
    the area tool against an exact 4 x 4 box average at factor 0.25."""
    import torch

    d = np.load(h.W / "val.npz")
    small = h.shrink(d["x"][:64])
    g = np.arange(h.SMALL) + 0.5 - h.SMALL / 2
    disc = (g[:, None] ** 2 + g[None] ** 2) <= h.RADIUS**2
    with Pool(8) as pool:
        for order, mode in ((0, "nearest"), (1, "bilinear")):
            for v in (5, 15, 30):
                for s in (1, -1):
                    pil = h.changed(pool, None, small, "rotate", v, s, mode).astype(int)
                    sp = np.concatenate(pool.map(_spline, [(small[i : i + 16], "rotate", v, s, order) for i in range(0, 64, 16)]))  # fmt: skip
                    e = abs(sp.astype(int) - pil)[:, disc]
                    print(f"scipy order {order} vs Pillow {mode:8s} {v * s:+3d} deg: equal {100 * (e == 0).mean():6.2f}%, off by more than 1: {100 * (e > 1).mean():.3f}%")  # fmt: skip
        for v in (15,):
            a = rotated(pool, d["x"][:64], small, v, 1, "spline").astype(int)
            b = rotated(pool, d["x"][:64], small, v, 1, "bicubic").astype(int)
            r = rotated(pool, d["x"][:64], small, v, 1, "reference").astype(int)
            print(f"rotation {v}: mean grey-level gap to the reference, spline {abs(a - r)[:, disc].mean():.2f}, bicubic {abs(b - r)[:, disc].mean():.2f}")  # fmt: skip
    z = torch.from_numpy(small).cuda().permute(0, 3, 1, 2).float()
    box = z.reshape(len(z), 3, 56, 4, 56, 4).mean((3, 5)).round()
    area = torch.nn.functional.interpolate(z, (56, 56), mode="area").round()
    print(f"area at 0.25 equals a 4 x 4 box average: {bool((box == area).all())}")
    for tool in LOW_TOOLS[:4]:
        assert np.array_equal(lowres(None, small, 1, tool), small) or tool == "area", (
            tool
        )


def train():
    import torch

    d = np.load(h.W / "train.npz")
    x = torch.from_numpy(d["x"])
    y = torch.from_numpy(d["y"]).long().cuda()
    print(f"{len(x)} training images", flush=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for arm in ARMS:
            f = CKPT / f"{arm}_s{seed}.pt"
            if f.exists():
                continue
            g2 = torch.Generator("cuda").manual_seed(1000 + seed)
            make = ds.batch if arm.startswith("ds_") else ta.batch
            h.fit(x, y, seed, lambda x, j, g, arm=arm, g2=g2, make=make: make(x, j, g, g2, arm), f)  # fmt: skip


def conditions():
    return [
        ("rotate", v, s, t) for v in ROTATIONS for s in (1, -1) for t in ROT_TOOLS
    ] + [("lowres", f, 1, t) for f in FACTORS for t in LOW_TOOLS]


def score_all(nets, big, y, seeds, log=print):
    """{key: (seed, arm, image) bool} for the clean images and every condition."""
    shape = (len(seeds), len(ARMS), len(y))
    small = h.shrink(big)
    res = {"right|clean": h.predict(nets, small, y)[0].reshape(shape)}
    with Pool(8) as pool:
        for op, v, s, tool in conditions():
            z = rotated(pool, big, small, v, s, tool) if op == "rotate" else lowres(big, small, v, tool)  # fmt: skip
            res[f"right|{op}|{v}|{s:+d}|{tool}"] = h.predict(nets, z, y)[0].reshape(
                shape
            )
            if tool == "reference":
                log(f"scored {op} {v} {s:+d}")
    return res


def measure():
    d = np.load(h.W / "val.npz")
    nets = h.load([CKPT / f"{arm}_s{s}.pt" for s in SEEDS for arm in ARMS])
    res = score_all(nets, d["x"], d["y"], SEEDS, lambda m: print(m, flush=True))
    np.savez_compressed(OUT, y=d["y"], arms=np.array(ARMS), **res)
    Analysis(dict(np.load(OUT))).report(step1=True)


def bounds(r):
    return [*r["img"], *(r["seed"] or ())]


def inside(r, m):
    """Both 95% intervals (images; seeds, with 3 or more) within (-m, +m)."""
    return all(-m < x < m for x in bounds(r))


def lower(r):
    return min(r["img"][0], *(r["seed"] or (np.inf,))[:1])


class Analysis:
    """The quantities of experiment 29 from a file of scores: (seed, arm, image) arrays."""

    def __init__(self, d):
        self.d, self.cache = d, {}
        k = len(d["y"])
        self.half = (np.arange(k) % 2 == 0, np.arange(k) % 2 == 1)

    def draws(self, k):
        """Bootstrap draws for k images (all images, or one half), the same in every call."""
        if k not in self.cache:
            self.cache[k] = np.random.default_rng(BOOT_SEED).integers(0, k, (DRAWS, k))
        return self.cache[k]

    def acc(self, arm, op, v, tool):
        """(seed, image), points; rotation averaged over both directions."""
        a = ARMS.index(arm)
        if tool == "clean":
            return 100.0 * self.d["right|clean"][:, a]
        signs = (1, -1) if op == "rotate" else (1,)
        return 100.0 * np.mean([self.d[f"right|{op}|{v}|{s:+d}|{tool}"][:, a] for s in signs], 0)  # fmt: skip

    def gain(self, arm, op, v, tool):
        return self.acc(arm, op, v, tool) - self.acc("none", op, v, tool)

    def stat(self, q):
        """Mean, 95% bootstrap interval over images, 95% t interval over seeds (3+ seeds)."""
        from scipy import stats

        m = q.mean(0)
        img = tuple(np.percentile(m[self.draws(len(m))].mean(1), [2.5, 97.5]))
        per = q.mean(1)
        seed = None
        if len(per) >= 3:
            half = stats.t.ppf(0.975, len(per) - 1) * stats.sem(per)
            seed = (per.mean() - half, per.mean() + half)
        return dict(mean=per.mean(), img=img, seed=seed, per=per)

    @staticmethod
    def fmt(r):
        s = f"{r['mean']:+7.2f}  images [{r['img'][0]:+.2f}, {r['img'][1]:+.2f}]"
        if r["seed"]:
            s += f"  seeds [{r['seed'][0]:+.2f}, {r['seed'][1]:+.2f}]"
        return s + f"  {np.round(r['per'], 2)}"

    def line(self, label, q):
        r = self.stat(q)
        print(f"  {label:58s} {self.fmt(r)}")
        return r

    @staticmethod
    def own(arm):
        return arm.split("_", 1)[1]

    def pick(self, op, v, tool, half):
        """The candidate with the highest mean accuracy on one half; ties go to the first."""
        cands = FAMILY[op]
        acc = [self.acc(c, op, v, self.own(c) if tool == "own" else tool)[:, half].mean() for c in cands]  # fmt: skip
        return cands[int(np.argmax(acc))]

    def choice(self, op, v, tool, versus):
        """Reference accuracy on the second half: arm picked with tool minus arm picked with versus."""
        a, b = (self.pick(op, v, t, self.half[0]) for t in (tool, versus))
        q = self.acc(a, op, v, "reference")[:, self.half[1]] - self.acc(b, op, v, "reference")[:, self.half[1]]  # fmt: skip
        return a, b, q

    def report(self, step1=False):
        d = self.d
        print(f"{len(d['y'])} {'val' if step1 else 'test'} images, {d['right|clean'].shape[0]} seeds; points of accuracy")  # fmt: skip
        print("\nE  rotation 15, default arm ta_nearest: error of the estimated gain")
        e1 = self.line("E1 gain with bicubic - gain with the reference", self.gain("ta_nearest", "rotate", 15, "bicubic") - self.gain("ta_nearest", "rotate", 15, "reference"))  # fmt: skip
        e2 = self.line("E2 gain with nearest - gain with the reference", self.gain("ta_nearest", "rotate", 15, "nearest") - self.gain("ta_nearest", "rotate", 15, "reference"))  # fmt: skip
        print(
            "\nC  lower resolution 0.25: pick on the first half, reference accuracy on the second"
        )
        a, b, q = self.choice("lowres", 0.25, "antialias", "nearest")
        print(f"  picked with antialias: {a}; picked with nearest: {b}")
        c = self.line("C  picked with antialias - picked with nearest", q)
        if step1:
            ok_e = abs(e1["mean"]) <= 0.5 and e2["mean"] >= 2
            ok_c = a != b and c["mean"] >= 1
            print(f"\nDECISION: E {'primary' if ok_e else 'secondary only'}; C {'primary' if ok_c else 'secondary only'}"
                  f"{'; experiment 29 is not run' if not (ok_e or ok_c) else ''}")  # fmt: skip
        else:
            print(f"\n  C, the primary test: {'PASS' if lower(c) > 0 else 'FAIL'}")
            print(f"  E, secondary only after step 1: E1 within (-1, +1) {'yes' if inside(e1, 1) else 'no'};"
                  f" E2 above +1 {'yes' if lower(e2) > 1 else 'no'}")  # fmt: skip
        self.secondary()
        self.toolcheck()

    def toolcheck(self):
        """What src/toolcheck.py reports for each family, with and without the reference."""
        from toolcheck import Check

        for op, v, tools in (("rotate", 15, ROT_TOOLS), ("lowres", 0.25, LOW_TOOLS)):
            arms = ("none",) + FAMILY[op]
            trained = {a: None if a == "none" else self.own(a) for a in arms}
            for ref in (None, "reference"):
                c = Check("none", trained, reference=ref)
                for a in arms:
                    for t in tools:
                        c.add(a, t, self.acc(a, op, v, t) / 100)
                print(f"\nTOOLCHECK {op} {v}, yardstick {ref or 'the first held-out implementation'}")  # fmt: skip
                print(c.report())

    def secondary(self):
        print("\nSECONDARY")
        for op, sizes, tools in (("rotate", ROTATIONS, ROT_TOOLS), ("lowres", FACTORS, LOW_TOOLS)):  # fmt: skip
            for v in sizes:
                print(f" {op} {v}")
                for t in tools:
                    self.line(f"damage none, {t}", self.acc("none", op, v, "clean") - self.acc("none", op, v, t))  # fmt: skip
                for arm in FAMILY[op]:
                    for t in tools:
                        self.line(
                            f"gain {arm}, tested with {t}", self.gain(arm, op, v, t)
                        )
                default = FAMILY[op][0]
                for t in tools[:4]:
                    self.line(f"error of the estimate of {default}'s gain, {t}", self.gain(default, op, v, t) - self.gain(default, op, v, "reference"))  # fmt: skip
                best = self.pick(op, v, "reference", self.half[1])
                for t in ("own",) + tools:
                    p = self.pick(op, v, t, self.half[0])
                    q = self.acc(best, op, v, "reference")[:, self.half[1]] - self.acc(p, op, v, "reference")[:, self.half[1]]  # fmt: skip
                    self.line(f"pick with {t:9s} -> {p:12s} regret vs best on half 2 ({best})", q)  # fmt: skip
                for held in HELD[op]:
                    for versus in ("nearest", "own"):
                        _, _, q = self.choice(op, v, held, versus)
                        self.line(f"picked with {held} - picked with {versus}", q)
        print(" accuracy without a change")
        for arm in ARMS:
            self.line(arm, self.acc(arm, None, None, "clean"))


if __name__ == "__main__":
    {"prepare": prepare, "check": check, "train": train, "measure": measure}[
        sys.argv[1]
    ]()
