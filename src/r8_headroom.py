"""R8, step 1: does interpolation damage remain for a pretrained ResNet-50 at 224 px?

usage: python -I src/r8_headroom.py prepare     archive -> 448 px arrays (official train and val)
       python -I src/r8_headroom.py train       3 fine-tuned networks without rotation (GPU)
       python -I src/r8_headroom.py measure     accuracy under every change, and the decision
       SMOKE=1 ...                              the same on random data, in a separate folder

Design calibration for an experiment that will be registered later; the same questions as
src/r7_headroom.py, at the usual resolution of a pretrained model. Needs torchvision in ext/tvlib.

Data: Oxford Flowers102 (not part of ImageNet), official splits. Step 1 trains on the official
train split (1,020 images) and measures on the official val split (1,020). The official test
split (6,149) is counted and never decoded.

Fixed before any accuracy was measured:
- Model: torchvision ResNet-50 with the IMAGENET1K_V1 weights (resnet50-0676ba61), pretrained with
  crops and flips only. The V2 weights are not used: their recipe includes TrivialAugment,
  whose rotations would already expose the network to the interpolations tested here.
- Sizes: every image is cut to its central square and stored at 448 px (the smallest side in
  Flowers102 is 500 px). Networks see 224 px, made from 448 px by antialiased resizing, and only
  a centred disc of radius 105 px, in training too.
- Tool path: resize to 224 px, then the change with Pillow: nearest, bilinear or bicubic.
- Reference path: the same change on the 448 px image (bicubic), then resize to 224 px.
- Changes: as in R7 (rotation 1, 5, 15, 30 degrees; shear 1, 5, 15; zoom 1.01, 1.05, 1.15;
  translation 0.125, 0.5, 2.5 px of the 224 px image), both directions, averaged.
- Fine-tuning: all layers, SGD with momentum 0.9, learning rate 0.01 (cosine), weight decay
  1e-4, batch 32, 30 epochs, label smoothing 0.1, random resized crops (area 0.5 to 1), flips
  and light colour changes, no rotation. Seeds 0, 1, 2; last epoch, nothing selected on val.
- Damage(method, change) = clean accuracy minus accuracy after the change, in points, averaged
  over directions and seeds. Intervals: bootstrap over images.

Decision, on val, the same rule as R7:
- The smallest size of each change is the near-identity screening value and takes no part.
- A change qualifies at the smallest remaining size where some interpolation has
  Damage >= 5 and Damage - Damage(reference) >= 3.
- Order: rotation, shear, zoom, translation. GO with the first that qualifies. If none does:
  STOP. All changes are reported either way.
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
from paths import DATA, EXT, RESULTS, ROOT

sys.path.insert(0, str(EXT / "tvlib"))

SMOKE = os.environ.get("SMOKE") == "1"
D = DATA / "flowers102"
W = D / ("smoke" if SMOKE else "v1")
CKPT = ROOT / "ckpt" / ("r8_smoke" if SMOKE else "r8_headroom")
OUT = RESULTS / f"r8_headroom{'_smoke' if SMOKE else ''}.npz"
WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/resnet50-0676ba61.pth"
BIG, SMALL, RADIUS = 448, 224, 105
CLASSES = 102
METHODS = ("nearest", "bilinear", "bicubic", "reference")
CHANGES = {
    "rotate": (1, 5, 15, 30),
    "shear": (1, 5, 15),
    "zoom": (1.01, 1.05, 1.15),
    "translate": (0.125, 0.5, 2.5),
}
CONDS = [(op, v, s) for op, vs in CHANGES.items() for v in vs for s in (1, -1)]
SEEDS = (0, 1) if SMOKE else (0, 1, 2)
EPOCHS = 2 if SMOKE else 30
BATCH, LR = 32, 0.01
MEAN = np.array([0.485, 0.456, 0.406]) * 255
STD = np.array([0.229, 0.224, 0.225]) * 255


def square(im):
    from PIL import Image

    im = im.convert("RGB")
    s = min(im.size)
    a, b = (im.width - s) // 2, (im.height - s) // 2
    return im.resize((BIG, BIG), Image.Resampling.BICUBIC, (a, b, a + s, b + s))


def _decode(job):
    from PIL import Image

    return np.asarray(square(Image.open(io.BytesIO(job))))


def splits():
    from scipy.io import loadmat

    s = loadmat(D / "setid.mat", squeeze_me=True)
    y = loadmat(D / "imagelabels.mat", squeeze_me=True)["labels"] - 1
    return {k: np.sort(s[f"{k}id"]) for k in ("trn", "val", "tst")}, y


def read(ids):
    """Images with these ids (1-based, as in setid.mat), decoded from the archive."""
    want = {f"image_{i:05d}.jpg" for i in ids}
    files = {}
    with tarfile.open(D / "102flowers.tgz", "r|gz") as tar:
        for m in tar:
            name = m.name.split("/")[-1]
            if m.isfile() and name in want:
                files[name] = tar.extractfile(m).read()
    assert len(files) == len(want)
    with Pool(8) as pool:
        return np.stack(
            pool.map(_decode, [files[f"image_{i:05d}.jpg"] for i in ids], 16)
        )


def prepare():
    W.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261221)
    if SMOKE:
        for name, n in (("train", 408), ("val", 204)):
            x = rng.integers(0, 256, (n, 28, 28, 3), np.uint8).repeat(16, 1).repeat(16, 2)  # fmt: skip
            y = np.arange(n) % CLASSES
            x[..., 0] = (y * 2.5).astype(np.uint8)[:, None, None]
            np.savez(W / f"{name}.npz", x=x, y=y)
        return
    ids, y = splits()
    print(f"official splits: train {len(ids['trn'])}, val {len(ids['val'])}, test {len(ids['tst'])} (not decoded)", flush=True)  # fmt: skip
    for name, k in (("train", "trn"), ("val", "val")):
        x = read(ids[k])
        np.savez(W / f"{name}.npz", x=x, y=y[ids[k] - 1], id=ids[k])
        print(name, x.shape, np.bincount(y[ids[k] - 1], minlength=CLASSES).min(), "per class at least", flush=True)  # fmt: skip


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
    from PIL import Image

    n = im.width
    a, t = matrix(op, v, sign)
    c = np.full(2, n / 2)
    off = c - a @ c + t * n
    coef = (a[0, 0], a[0, 1], off[0], a[1, 0], a[1, 1], off[1])
    return im.transform(im.size, Image.Transform.AFFINE, coef, getattr(Image.Resampling, method.upper()))  # fmt: skip


def shrink(x):
    """448 px uint8 images -> 224 px uint8, antialiased, the same for every path."""
    import torch
    from torch.nn import functional as F

    out = []
    for i in range(0, len(x), 64):
        z = torch.from_numpy(x[i : i + 64]).cuda().permute(0, 3, 1, 2).float()
        z = F.interpolate(z, (SMALL, SMALL), mode="bilinear", antialias=True)
        out.append(z.round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


def _warp(job):
    from PIL import Image

    x, op, v, sign, method = job
    return np.stack([np.asarray(warp(Image.fromarray(i), op, v, sign, method)) for i in x])  # fmt: skip


def changed(pool, big, small, op, v, sign, method):
    """224 px images after the change, by the tool path or the reference path."""
    src, how = (big, "bicubic") if method == "reference" else (small, method)
    jobs = [(src[i : i + 16], op, v, sign, how) for i in range(0, len(src), 16)]
    out = np.concatenate(pool.map(_warp, jobs))
    return shrink(out) if method == "reference" else out


def network():
    import torch
    import torchvision
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = torchvision.models.resnet50()
            self.body.load_state_dict(torch.load(WEIGHTS, weights_only=True))
            self.body.fc = nn.Linear(2048, CLASSES)
            g = torch.arange(SMALL) + 0.5 - SMALL / 2
            self.register_buffer("disc", ((g[:, None] ** 2 + g[None] ** 2) <= RADIUS**2).float())  # fmt: skip
            self.register_buffer("mean", torch.tensor(MEAN, dtype=torch.float32)[:, None, None])  # fmt: skip
            self.register_buffer("std", torch.tensor(STD, dtype=torch.float32)[:, None, None])  # fmt: skip

        def forward(self, x):
            """x: (n, 3, 224, 224) on the 0..255 scale."""
            return self.body((x.float() - self.mean) / self.std * self.disc)

    return Net().cuda().to(memory_format=torch.channels_last)


def crops(x, g):
    """Random resized crops (area 0.5 to 1) from 448 px, flips and light colour changes."""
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


def fit(x, y, seed, make_batch, f):
    """Fine-tune one network and save it to f. make_batch(x, j, g) gives the training images."""
    import torch
    from torch.nn import functional as F

    torch.manual_seed(seed)
    g = torch.Generator("cuda").manual_seed(seed)
    net = network()
    opt = torch.optim.SGD(net.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
    steps = len(x) // BATCH
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * steps)
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.time()
    for ep in range(EPOCHS):
        net.train()
        order = torch.randperm(len(x), device="cuda", generator=g)
        total = torch.zeros((), device="cuda")
        for i in range(steps):
            j = order[i * BATCH : (i + 1) * BATCH]
            xb = make_batch(x, j, g).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda"):
                loss = F.cross_entropy(net(xb), y[j], label_smoothing=0.1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.detach()
        if ep in (0, 4, EPOCHS - 1):
            print(f"{f.stem} epoch {ep + 1}/{EPOCHS} loss {float(total) / steps:.3f}  {time.time() - t0:.0f} s", flush=True)  # fmt: skip
    assert np.isfinite(float(total))
    tmp = f.with_suffix(".tmp")
    torch.save(net.state_dict(), tmp)
    tmp.rename(f)


def train():
    import torch

    d = np.load(W / "train.npz")
    x = torch.from_numpy(d["x"]).cuda()
    y = torch.from_numpy(d["y"]).long().cuda()
    CKPT.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        f = CKPT / f"none_s{seed}.pt"
        if not f.exists():
            fit(x, y, seed, lambda x, j, g: crops(x[j], g), f)


def load(files):
    import torch

    nets = []
    for f in files:
        net = network()
        net.load_state_dict(torch.load(f, weights_only=True))
        nets.append(net.eval())
    return nets


def predict(nets, x, y):
    """(network, image) arrays: correct or not, and the probability of the correct class."""
    import torch

    label = torch.from_numpy(y).long().cuda()
    right = np.zeros((len(nets), len(x)), bool)
    prob = np.zeros((len(nets), len(x)), np.float32)
    z = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2)
    with torch.no_grad(), torch.autocast("cuda"):
        for a in range(0, len(x), 128):
            xb = z[a : a + 128].cuda().contiguous(memory_format=torch.channels_last)
            yb = label[a : a + 128]
            for i, net in enumerate(nets):
                p = net(xb).float().softmax(1)
                right[i, a : a + 128] = (p.argmax(1) == yb).cpu().numpy()
                prob[i, a : a + 128] = p.gather(1, yb[:, None])[:, 0].cpu().numpy()
    return right, prob


def measure():
    d = np.load(W / "val.npz")
    big, y = d["x"], d["y"]
    nets = load([CKPT / f"none_s{s}.pt" for s in SEEDS])
    small = shrink(big)
    res = {"clean": predict(nets, small, y)[0]}
    disc = nets[0].disc.cpu().numpy().astype(bool)
    gap = {}
    with Pool(8) as pool:
        for m in METHODS:  # a change of size zero must return the clean image
            assert np.array_equal(changed(pool, big[:16], small[:16], "rotate", 0, 1, m), small[:16]), m  # fmt: skip
        for op, v, s in CONDS:
            out = {m: changed(pool, big, small, op, v, s, m) for m in METHODS}
            for m in METHODS:
                res[f"{op}|{v}|{s:+d}|{m}"] = predict(nets, out[m], y)[0]
                gap[op, v, s, m] = abs(out[m].astype(np.int16) - out["reference"])[:, disc].mean()  # fmt: skip
    np.savez_compressed(OUT, y=y, **res)
    draws = np.random.default_rng(20261221).integers(0, len(y), (5000, len(y)))

    def damage(op, v, m, signs=(1, -1)):
        return np.mean([100 * (res["clean"] * 1.0 - res[f"{op}|{v}|{s:+d}|{m}"]) for s in signs], 0)  # fmt: skip

    print(f"{len(y)} val images; clean accuracy per seed {np.round(100 * res['clean'].mean(1), 2)}")  # fmt: skip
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
