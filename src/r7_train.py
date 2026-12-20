"""R7, registered run: is the gain from rotation augmentation real, for image networks trained from scratch?

usage: python -I src/r7_train.py check    GPU rotation against Pillow, on validation images
       python -I src/r7_train.py train    4 arms x 5 seeds (GPU)
       python -I src/r7_train.py test     decodes the official test images once and scores them
       python -I src/r7_train.py report   the registered contrasts
       SMOKE=1 ...                        the same on random data, in a separate folder

Rules: experiments/22-r7-image.md. Step 1 and the image tools: src/r7_headroom.py.
"""

import io
import os
import sys
import tarfile
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r7_headroom as h

from paths import RESULTS, ROOT

ARMS = ("none", "nearest", "bilinear", "reference")
TOOLS = h.METHODS  # nearest, bilinear, bicubic, reference
SEEDS = (10, 11) if h.SMOKE else (10, 11, 12, 13, 14)
EPOCHS = h.EPOCHS
SHARE, MAX_ANGLE = 0.5, 20.0
ROTATIONS = (1, 5, 15, 30)
OTHER = (("translate", 0.5), ("shear", 15), ("zoom", 1.05))
TEST = [("rotate", v, s) for v in ROTATIONS for s in (1, -1)] + [(op, v, s) for op, v in OTHER for s in (1, -1)]  # fmt: skip
BOOT_SEED, DRAWS = 20261221, 20000
CKPT = ROOT / "ckpt" / ("r7_train_smoke" if h.SMOKE else "r7_train")
OUT = RESULTS / f"r7_test{'_smoke' if h.SMOKE else ''}.npz"


def theta(angle, k=1.0, cx=0.0, cy=0.0):
    """affine_grid matrices: output -> input in normalised coordinates, as in h.matrix."""
    import torch

    r = torch.deg2rad(angle)
    c, s = torch.cos(r) * k, torch.sin(r) * k
    return torch.stack([torch.stack([c, -s, cx + 0 * c], 1), torch.stack([s, c, cy + 0 * c], 1)], 1)  # fmt: skip


def rotate_tool(z, angle, mode):
    """Rotation of (n, 3, 64, 64) images about the centre, as Pillow does it, in whole numbers."""
    from torch.nn import functional as F

    grid = F.affine_grid(theta(angle), z.shape, align_corners=False)
    out = F.grid_sample(z, grid, mode, "zeros", align_corners=False)
    # Pillow cuts the fraction off bilinear results (see `check`); nearest is exact anyway
    return (out + 1e-3).floor().clamp(0, 255)


def batch(x, j, g, arm):
    """Training images for one batch. All random numbers are drawn in every arm, in the same order."""
    import torch
    from torch.nn import functional as F

    n = len(j)
    u = torch.rand(n, 4, device="cuda", generator=g)
    col = torch.rand(n, 2, 1, 1, 1, device="cuda", generator=g)
    turn = torch.rand(n, device="cuda", generator=g) < SHARE
    angle = (torch.rand(n, device="cuda", generator=g) * 2 - 1) * MAX_ANGLE
    if arm == "none":
        turn[:] = False
    s = (h.BIG * (0.5 + 0.5 * u[:, 0]) ** 0.5).round().long()
    a = (u[:, 1] * (h.BIG - s + 1)).long()
    b = (u[:, 2] * (h.BIG - s + 1)).long()
    out = torch.empty(n, 3, h.SMALL, h.SMALL, device="cuda")
    xs = x[j]
    for i in range(n):
        if arm == "reference" and turn[i]:
            continue
        z = (
            xs[i : i + 1, a[i] : a[i] + s[i], b[i] : b[i] + s[i]]
            .permute(0, 3, 1, 2)
            .float()
        )
        out[i] = F.interpolate(z, (h.SMALL, h.SMALL), mode="bilinear", antialias=True)[
            0
        ]
    if turn.any():
        k = turn.nonzero()[:, 0]
        if arm == "reference":
            # crop and rotation together on the 256 px image (bicubic), then the usual shrink
            half = h.BIG / 2
            t = theta(angle[k], s[k] / h.BIG, (b[k] + s[k] / 2) / half - 1, (a[k] + s[k] / 2) / half - 1)  # fmt: skip
            z = xs[k].permute(0, 3, 1, 2).float()
            z = F.grid_sample(z, F.affine_grid(t, z.shape, align_corners=False), "bicubic", "zeros", align_corners=False)  # fmt: skip
            out[k] = F.interpolate(z.clamp(0, 255), (h.SMALL, h.SMALL), mode="bilinear", antialias=True)  # fmt: skip
        else:
            out[k] = rotate_tool(out[k].round(), angle[k], arm)
    flip = u[:, 3] < 0.5
    out[flip] = out[flip].flip(3)
    out = (out - 118) * (0.8 + 0.4 * col[:, 0]) + 118 + 50 * (col[:, 1] - 0.5)
    return out.clamp(0, 255)


def check():
    """The GPU rotation used in training against the Pillow rotation used in testing."""
    import torch

    d = np.load(h.W / "val.npz")
    small = h.shrink(d["x"][:512])
    disc = h.network().disc.cpu().numpy().astype(bool)
    with Pool(8) as pool:
        for mode in ("nearest", "bilinear"):
            for v in (1, 5, 15, 20):
                for sgn in (1, -1):
                    pil = h.changed(pool, None, small, "rotate", v, sgn, mode).astype(
                        int
                    )
                    z = torch.from_numpy(small).cuda().permute(0, 3, 1, 2).float()
                    ang = torch.full((len(z),), float(v * sgn), device="cuda")
                    gpu = rotate_tool(z, ang, mode).permute(0, 2, 3, 1).cpu().numpy().astype(int)  # fmt: skip
                    e = abs(gpu - pil)[:, disc]
                    print(f"{mode:8s} {v * sgn:+3d} deg: pixels equal {100 * (e == 0).mean():6.2f}%,"
                          f" off by more than 1: {100 * (e > 1).mean():.3f}%, mean diff {e.mean():.3f}")  # fmt: skip


def train():
    import torch
    from torch.nn import functional as F

    parts = [np.load(h.W / f"{k}.npz") for k in ("train", "val")]
    x = torch.from_numpy(np.concatenate([p["x"] for p in parts])).cuda()
    y = torch.from_numpy(np.concatenate([p["y"] for p in parts])).long().cuda()
    print(f"{len(x)} training images", flush=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for arm in ARMS:
            f = CKPT / f"{arm}_s{seed}.pt"
            if f.exists():
                continue
            # Same seed: same start weights, order, crops, colours and rotations in every arm.
            torch.manual_seed(seed)
            g = torch.Generator("cuda").manual_seed(seed)
            net = h.network()
            opt = torch.optim.AdamW(net.parameters(), lr=h.LR, weight_decay=0.05)
            steps = len(x) // h.BATCH
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, h.LR, total_steps=EPOCHS * steps)  # fmt: skip
            scaler = torch.amp.GradScaler("cuda")
            t0 = time.time()
            for ep in range(EPOCHS):
                net.train()
                order = torch.randperm(len(x), device="cuda", generator=g)
                total = torch.zeros((), device="cuda")
                for i in range(steps):
                    j = order[i * h.BATCH : (i + 1) * h.BATCH]
                    with torch.autocast("cuda"):
                        loss = F.cross_entropy(net(batch(x, j, g, arm)), y[j], label_smoothing=0.1)  # fmt: skip
                    opt.zero_grad()
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    total += loss.detach()
                if ep in (0, 4, EPOCHS - 1):
                    print(f"{arm} seed {seed} epoch {ep + 1}/{EPOCHS} loss {float(total) / steps:.3f}"
                          f"  {time.time() - t0:.0f} s", flush=True)  # fmt: skip
            assert np.isfinite(float(total))
            tmp = f.with_suffix(".tmp")
            torch.save(net.state_dict(), tmp)
            tmp.rename(f)


def read_test():
    """The official val/ folder: decoded here for the first time."""
    from PIL import Image

    if h.SMOKE:
        d = np.load(h.W / "val.npz")
        return d["x"], d["y"]
    classes, files = set(), []
    with tarfile.open(h.D / "imagenette2-320.tgz", "r|gz") as tar:
        for m in tar:
            if m.isfile() and m.name.endswith(".JPEG"):
                _, part, cls, name = m.name.split("/")
                classes.add(cls)
                if part == "val":
                    files.append((cls, name, tar.extractfile(m).read()))
    classes = sorted(classes)
    files.sort()
    x = np.stack([np.asarray(h.square(Image.open(io.BytesIO(f[2])))) for f in files])
    return x, np.array([classes.index(f[0]) for f in files])


def test():
    import torch

    todo = [(arm, s) for s in SEEDS for arm in ARMS]
    missing = [k for k in todo if not (CKPT / f"{k[0]}_s{k[1]}.pt").exists()]
    if missing:
        sys.exit(f"test images stay closed: {len(missing)} models are not trained yet")
    if OUT.exists():
        sys.exit(f"{OUT.name} exists: the test images are scored once")
    nets = []
    for arm, s in todo:
        net = h.network()
        net.load_state_dict(torch.load(CKPT / f"{arm}_s{s}.pt", weights_only=True))
        nets.append(net.eval())
    big, y = read_test()
    label = torch.from_numpy(y).long().cuda()

    @torch.no_grad()
    def score(x):
        right = np.zeros((len(nets), len(x)), bool)
        prob = np.zeros((len(nets), len(x)), np.float32)
        z = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2)
        for a in range(0, len(x), 512):
            xb, yb = z[a : a + 512].cuda(), label[a : a + 512]
            for i, net in enumerate(nets):
                p = net(xb).float().softmax(1)
                right[i, a : a + 512] = (p.argmax(1) == yb).cpu().numpy()
                prob[i, a : a + 512] = p.gather(1, yb[:, None])[:, 0].cpu().numpy()
        shape = (len(SEEDS), len(ARMS), len(x))
        return right.reshape(shape), prob.reshape(shape)

    small = h.shrink(big)
    res = {}
    res["right|clean"], res["prob|clean"] = score(small)
    with Pool(8) as pool:
        for op, v, s in TEST:
            for tool in TOOLS:
                z = h.changed(pool, big, small, op, v, s, tool)
                res[f"right|{op}|{v}|{s:+d}|{tool}"], res[f"prob|{op}|{v}|{s:+d}|{tool}"] = score(z)  # fmt: skip
    np.savez_compressed(OUT, y=y, **res)
    print(f"scored {len(y)} test images", flush=True)


class Table:
    """Contrasts as (seed, image) arrays in points, with both intervals."""

    def __init__(self, d, measure):
        self.d, self.measure = d, measure
        k = len(d["y"])
        self.draws = np.random.default_rng(BOOT_SEED).integers(0, k, (DRAWS, k))

    def acc(self, arm, tool, op="rotate", v=5, sign=None):
        a = ARMS.index(arm)
        if tool == "clean":
            return 100.0 * self.d[f"{self.measure}|clean"][:, a]
        signs = (1, -1) if sign is None else (sign,)
        return 100.0 * np.mean([self.d[f"{self.measure}|{op}|{v}|{s:+d}|{tool}"][:, a] for s in signs], 0)  # fmt: skip

    def gain(self, arm, tool, op="rotate", v=5, sign=None):
        return self.acc(arm, tool, op, v, sign) - self.acc("none", tool, op, v, sign)

    def inflation(self, arm, op="rotate", v=5, sign=None, tool=None, ref="reference"):
        tool = tool or arm
        return self.gain(arm, tool, op, v, sign) - self.gain(arm, ref, op, v, sign)

    def stat(self, v):
        from scipy import stats

        m = v.mean(0)
        b = m[self.draws].mean(1)
        lo, hi = np.percentile(b, [2.5, 97.5])
        p_img = min(1, 2 * (1 + min((b <= 0).sum(), (b >= 0).sum())) / (DRAWS + 1))
        per = v.mean(1)
        half = stats.t.ppf(0.975, len(per) - 1) * stats.sem(per)
        p_seed = stats.ttest_1samp(per, 0).pvalue
        return dict(mean=per.mean(), img=(lo, hi), seed=(per.mean() - half, per.mean() + half),
                    p=max(p_img, p_seed), per=per)  # fmt: skip

    def line(self, name, v):
        r = self.stat(v)
        print(f"  {name:50s} {r['mean']:+6.2f}  images [{r['img'][0]:+.2f}, {r['img'][1]:+.2f}]"
              f"  seeds [{r['seed'][0]:+.2f}, {r['seed'][1]:+.2f}]  p {r['p']:.2g}  {np.round(r['per'], 2)}")  # fmt: skip
        return r


def above(r):
    return r["img"][0] > 0 and r["seed"][0] > 0


def report():
    d = np.load(OUT)
    d = {k: d[k] for k in d.files}
    t = Table(d, "right")
    print(f"{len(d['y'])} test images, {len(SEEDS)} seeds; points of accuracy")
    print("\nPRIMARY")
    b = t.line("B  inflation bilinear, rotation +-5", t.inflation("bilinear", v=5))
    n = t.line("N  inflation nearest, rotation +-15", t.inflation("nearest", v=15))
    first, second = sorted((b, n), key=lambda r: r["p"])
    ok1 = first["p"] < 0.025 and above(first)
    ok2 = ok1 and second["p"] < 0.05 and above(second)
    for name, r in (("B", b), ("N", n)):
        print(f"  {name}: {'PASS' if (ok1 if r is first else ok2) else 'FAIL'} (Holm)")

    for measure, title in (("right", "accuracy"), ("prob", "probability of the correct class")):  # fmt: skip
        t = Table(d, measure)
        print(f"\nSECONDARY, {title}")
        for v in ROTATIONS:
            print(f" rotation +-{v}")
            for arm in ARMS[1:]:
                for tool in TOOLS:
                    t.line(f"gain {arm} on {tool}", t.gain(arm, tool, v=v))
                    t.line(f"repair {arm} on {tool}", t.gain(arm, tool, v=v) - t.gain(arm, "clean"))  # fmt: skip
            for arm in ("nearest", "bilinear"):
                t.line(f"inflation {arm}", t.inflation(arm, v=v))
                t.line(f"own - 2 x reference gain {arm}", t.gain(arm, arm, v=v) - 2 * t.gain(arm, "reference", v=v))  # fmt: skip
                for s in (1, -1):
                    t.line(f"inflation {arm}, {'+' if s > 0 else '-'} only", t.inflation(arm, v=v, sign=s))  # fmt: skip
            for tool in ("bilinear", "nearest", "reference"):
                for arm in ("bilinear", "nearest"):
                    t.line(f"{arm} arm - reference arm on {tool}", t.acc(arm, tool, v=v) - t.acc("reference", tool, v=v))  # fmt: skip
        print(" other changes with the same interpolations (arms saw only rotations)")
        for op, v in OTHER:
            for arm in ARMS[1:]:
                for tool in ("nearest", "bilinear", "bicubic"):
                    t.line(f"{op} {v}: inflation {arm} on {tool}", t.inflation(arm, op, v, tool=tool))  # fmt: skip
        print(" accuracy without a change")
        for arm in ARMS:
            t.line(arm, t.acc(arm, "clean"))
        print(" damage to the arm without augmentation")
        for op, v, s in TEST:
            for tool in TOOLS:
                t.line(f"{op} {v} {s:+d} {tool}", t.acc("none", "clean") - t.acc("none", tool, op, v, s))  # fmt: skip


if __name__ == "__main__":
    {"check": check, "train": train, "test": test, "report": report}[sys.argv[1]]()
