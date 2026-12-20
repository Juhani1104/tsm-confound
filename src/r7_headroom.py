"""R7, step 1: do image tools leave damage that augmentation could repair?

usage: python -I src/r7_headroom.py prepare     archive -> 256 px training and validation arrays
       python -I src/r7_headroom.py train       3 small networks without geometric tool use (GPU)
       python -I src/r7_headroom.py measure     accuracy under every change, and the decision
       SMOKE=1 ...                              the same on random data, in a separate folder

Design calibration for an experiment that will be registered later. Data: Imagenette (320 px),
official training folder only, split 80/20 per class into training and validation. The files in
the official val/ folder are the future test set: they are counted and never decoded.

Fixed before any accuracy was measured:
- Sizes: every image is cut to its central square and stored at 256 px. Networks see 64 px,
  made from 256 px by antialiased resizing. Only a centred disc of radius 30 px is shown, in
  training too, so that corners filled by a rotation can never be seen.
- Tool path: resize to 64 px, then change the 64 px image with Pillow (as torchvision does for
  PIL images): nearest, bilinear or bicubic.
- Reference path: the same change on the 256 px image (bicubic), then resize to 64 px.
- Changes: rotation by 1, 5, 15, 30 degrees; shear by 1, 5, 15 degrees; zoom by 1.01, 1.05,
  1.15; translation by 0.125, 0.5, 2.5 px of the 64 px image. Both directions, averaged.
- Network: a small residual CNN trained from scratch for 80 epochs with random resized crops
  (from 256 px), flips and light colour changes, no rotation or shear. Seeds 0, 1, 2; last
  epoch, nothing selected on validation.
- Damage(method, change) = clean accuracy minus accuracy after the change, in points, averaged
  over directions and seeds. Intervals: bootstrap over images.

Decision, on validation:
- The smallest size of each change is the near-identity screening value and takes no part.
- A change qualifies at the smallest remaining size where some interpolation has
  Damage >= 5 and Damage - Damage(reference) >= 3.
- Order: rotation, shear, zoom, translation. GO with the first that qualifies. If none does:
  STOP. All changes are reported either way, including those that fail.
"""

import io
import json
import os
import sys
import tarfile
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA, RESULTS, ROOT

SMOKE = os.environ.get("SMOKE") == "1"
D = DATA / "imagenette"
W = D / ("smoke" if SMOKE else "v2")
CKPT = ROOT / "ckpt" / ("r7_smoke" if SMOKE else "r7_headroom")
OUT = RESULTS / f"r7_headroom{'_smoke' if SMOKE else ''}.npz"
BIG, SMALL, RADIUS = 256, 64, 30
METHODS = ("nearest", "bilinear", "bicubic", "reference")
CHANGES = {
    "rotate": (1, 5, 15, 30),
    "shear": (1, 5, 15),
    "zoom": (1.01, 1.05, 1.15),
    "translate": (0.125, 0.5, 2.5),
}
CONDS = [(op, v, s) for op, vs in CHANGES.items() for v in vs for s in (1, -1)]
SEEDS = (0, 1) if SMOKE else (0, 1, 2)
EPOCHS = 2 if SMOKE else 80
BATCH, LR = 128, 3e-3


def square(im):
    from PIL import Image

    im = im.convert("RGB")
    s = min(im.size)
    a, b = (im.width - s) // 2, (im.height - s) // 2
    return im.resize((BIG, BIG), Image.Resampling.BICUBIC, (a, b, a + s, b + s))


def _decode(job):
    from PIL import Image

    return np.asarray(square(Image.open(io.BytesIO(job))))


def prepare():
    W.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261221)
    if SMOKE:
        for name, n in (("train", 600), ("val", 200)):
            x = rng.integers(0, 256, (n, 16, 16, 3), np.uint8).repeat(16, 1).repeat(16, 2)  # fmt: skip
            y = np.arange(n) % 10
            x[..., 0] = (y * 25)[:, None, None]
            np.savez(W / f"{name}.npz", x=x, y=y)
        return
    files, test = {}, 0
    with tarfile.open(D / "imagenette2-320.tgz", "r|gz") as tar:
        for m in tar:
            if not m.isfile() or not m.name.endswith(".JPEG"):
                continue
            _, part, cls, name = m.name.split("/")
            if part == "val":
                test += 1
            else:
                files[cls, name] = tar.extractfile(m).read()
    classes = sorted({c for c, _ in files})
    assert len(classes) == 10
    print(f"{len(files)} training files, {test} test files left undecoded", flush=True)
    split = {"train": [], "val": []}
    for c in classes:
        k = sorted(k for k in files if k[0] == c)
        p = rng.permutation(len(k))
        cut = round(0.2 * len(k))
        split["val"] += [k[i] for i in sorted(p[:cut])]
        split["train"] += [k[i] for i in sorted(p[cut:])]
    with Pool(8) as pool:
        for name, keys in split.items():
            x = np.stack(pool.map(_decode, [files[k] for k in keys], 32))
            y = np.array([classes.index(c) for c, _ in keys])
            np.savez(W / f"{name}.npz", x=x, y=y, name=np.array([n for _, n in keys]))
            print(name, x.shape, np.bincount(y), flush=True)


def matrix(op, v, sign):
    """2x2 part and offset of the output -> input map, in units of the image width."""
    a = np.eye(2)
    t = np.zeros(2)
    if op == "rotate":
        r = np.deg2rad(sign * v)
        a = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    elif op == "shear":
        a = np.array([[1, np.tan(np.deg2rad(sign * v))], [0, 1]])
    elif op == "zoom":
        a = np.eye(2) * v**-sign
    elif op == "translate":
        t = np.array([sign * v / SMALL, sign * v / SMALL])
    return a, t


def warp(im, op, v, sign, method):
    """The change about the image centre, with Pillow."""
    from PIL import Image

    n = im.width
    a, t = matrix(op, v, sign)
    c = np.full(2, n / 2)
    off = c - a @ c + t * n
    coef = (a[0, 0], a[0, 1], off[0], a[1, 0], a[1, 1], off[1])
    res = getattr(Image.Resampling, method.upper())
    return im.transform(im.size, Image.Transform.AFFINE, coef, res)


def shrink(x):
    """256 px uint8 images -> 64 px uint8, antialiased, the same for every path."""
    import torch
    from torch.nn import functional as F

    out = []
    for i in range(0, len(x), 256):
        z = torch.from_numpy(x[i : i + 256]).cuda().permute(0, 3, 1, 2).float()
        z = F.interpolate(z, (SMALL, SMALL), mode="bilinear", antialias=True)
        out.append(z.round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


def _warp(job):
    from PIL import Image

    x, op, v, sign, method = job
    return np.stack([np.asarray(warp(Image.fromarray(i), op, v, sign, method)) for i in x])  # fmt: skip


def changed(pool, big, small, op, v, sign, method):
    """64 px images after the change, by the tool path or the reference path."""
    src, how = (big, "bicubic") if method == "reference" else (small, method)
    jobs = [(src[i : i + 64], op, v, sign, how) for i in range(0, len(src), 64)]
    out = np.concatenate(pool.map(_warp, jobs))
    return shrink(out) if method == "reference" else out


def network():
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, a, b, stride):
            super().__init__()
            self.f = nn.Sequential(
                nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b),
            )  # fmt: skip
            self.skip = nn.Sequential(nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b))  # fmt: skip

        def forward(self, x):
            return torch.relu(self.f(x) + self.skip(x))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.arange(SMALL) + 0.5 - SMALL / 2
            disc = (g[:, None] ** 2 + g[None] ** 2) <= RADIUS**2
            self.register_buffer("disc", disc.float())
            self.body = nn.Sequential(
                nn.Conv2d(3, 48, 3, 1, 1, bias=False), nn.BatchNorm2d(48), nn.ReLU(),
                Block(48, 48, 1), Block(48, 96, 2), Block(96, 192, 2), Block(192, 256, 2),
            )  # fmt: skip
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, 10))

        def forward(self, x):
            """x: (n, 3, 64, 64) on the 0..255 scale."""
            x = (x.float() - 118) / 60 * self.disc
            return self.head(self.body(x).mean((2, 3)))

    return Net().cuda()


def crops(x, g):
    """Random resized crops (area 0.5 to 1) from 256 px, flips and light colour changes."""
    import torch
    from torch.nn import functional as F

    n = len(x)
    out = torch.empty(n, 3, SMALL, SMALL, device="cuda")
    u = torch.rand(n, 4, device="cuda", generator=g).cpu().numpy()
    for i in range(n):
        s = round(BIG * (0.5 + 0.5 * u[i, 0]) ** 0.5)
        a, b = int(u[i, 1] * (BIG - s + 1)), int(u[i, 2] * (BIG - s + 1))
        z = x[i : i + 1, a : a + s, b : b + s].permute(0, 3, 1, 2).float()
        z = F.interpolate(z, (SMALL, SMALL), mode="bilinear", antialias=True)
        out[i] = z[0].flip(2) if u[i, 3] < 0.5 else z[0]
    c = torch.rand(n, 2, 1, 1, 1, device="cuda", generator=g)
    out = (out - 118) * (0.8 + 0.4 * c[:, 0]) + 118 + 50 * (c[:, 1] - 0.5)
    return out.clamp(0, 255)


def train():
    import torch
    from torch.nn import functional as F

    d = np.load(W / "train.npz")
    x = torch.from_numpy(d["x"]).cuda()
    y = torch.from_numpy(d["y"]).long().cuda()
    CKPT.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        f = CKPT / f"none_s{seed}.pt"
        if f.exists():
            continue
        torch.manual_seed(seed)
        g = torch.Generator("cuda").manual_seed(seed)
        net = network()
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.05)
        steps = len(x) // BATCH
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * steps)
        scaler = torch.amp.GradScaler("cuda")
        t0 = time.time()
        for ep in range(EPOCHS):
            net.train()
            order, total = torch.randperm(len(x), device="cuda", generator=g), 0.0
            for i in range(steps):
                j = order[i * BATCH : (i + 1) * BATCH]
                xb = crops(x[j], g)
                with torch.autocast("cuda"):
                    loss = F.cross_entropy(net(xb), y[j], label_smoothing=0.1)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += loss.detach()
            if ep in (0, 4, 39, EPOCHS - 1):
                print(f"seed {seed} epoch {ep + 1}/{EPOCHS} loss {float(total) / steps:.3f}"
                      f"  {time.time() - t0:.0f} s", flush=True)  # fmt: skip
        torch.save(net.state_dict(), f)


def measure():
    import torch

    d = np.load(W / "val.npz")
    big, y = d["x"], d["y"]
    nets = []
    for s in SEEDS:
        net = network()
        net.load_state_dict(torch.load(CKPT / f"none_s{s}.pt", weights_only=True))
        nets.append(net.eval())

    @torch.no_grad()
    def correct(x):
        z = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2)
        p = [[net(z[i : i + 512].cuda()).argmax(1).cpu() for i in range(0, len(z), 512)] for net in nets]  # fmt: skip
        return np.stack([torch.cat(q).numpy() == y for q in p])

    small = shrink(big)
    res = {"clean": correct(small)}
    disc = nets[0].disc.cpu().numpy().astype(bool)
    with Pool(8) as pool:
        for m in METHODS:  # a change of size zero must return the clean image
            same = changed(pool, big[:64], small[:64], "rotate", 0, 1, m)
            assert np.array_equal(same, small[:64]), m
        gap = {}
        for op, v, s in CONDS:
            out = {m: changed(pool, big, small, op, v, s, m) for m in METHODS}
            for m in METHODS:
                res[f"{op}|{v}|{s:+d}|{m}"] = correct(out[m])
                diff = out[m].astype(np.int16) - out["reference"]
                gap[op, v, s, m] = abs(diff)[:, disc].mean()
    np.savez_compressed(OUT, y=y, **res)
    draws = np.random.default_rng(20261221).integers(0, len(y), (5000, len(y)))

    def damage(op, v, m, signs=(1, -1)):
        r = [100 * (res["clean"] * 1.0 - res[f"{op}|{v}|{s:+d}|{m}"]) for s in signs]
        return np.mean(r, 0)

    clean = 100 * res["clean"].mean(1)
    print(f"{len(y)} validation images; clean accuracy per seed {np.round(clean, 2)}")
    print("damage in points, mean of seeds [95% over images] (per seed) | two directions | mean pixel gap to the reference")  # fmt: skip
    mean, found = {}, []
    for op, vs in CHANGES.items():
        for v in vs:
            for m in METHODS:
                q = damage(op, v, m)
                mean[op, v, m] = q.mean()
                lo, hi = np.percentile(q.mean(0)[draws].mean(1), [2.5, 97.5])
                up, dn = (damage(op, v, m, (s,)).mean() for s in (1, -1))
                g = np.mean([gap[op, v, s, m] for s in (1, -1)])
                print(f"  {op:9s} {v:>6}  {m:9s} {q.mean():+6.2f} [{lo:+.2f}, {hi:+.2f}]  {np.round(q.mean(1), 2)}"
                      f" | {up:+.2f} {dn:+.2f} | {g:.2f}")  # fmt: skip
        for v in vs[1:]:
            ok = [m for m in METHODS[:3] if mean[op, v, m] >= 5 and mean[op, v, m] - mean[op, v, "reference"] >= 3]  # fmt: skip
            if ok:
                found.append((op, v, ok))
                break
    for op in CHANGES:
        q = [f for f in found if f[0] == op]
        print(f"{op}: {'qualifies at ' + str(q[0][1]) + ' with ' + ', '.join(q[0][2]) if q else 'does not qualify'}")  # fmt: skip
    if not found:
        print("DECISION: STOP, no change leaves enough tool damage")
        return
    print(f"DECISION: GO with {found[0][0]} at {found[0][1]}")
    json.dump(found[0], open(W / "decision.json", "w"))


if __name__ == "__main__":
    {"prepare": prepare, "train": train, "measure": measure}[sys.argv[1]]()
