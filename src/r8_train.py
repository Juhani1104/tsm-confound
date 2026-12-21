"""R8, registered run: is the gain from rotation augmentation real, for a pretrained ResNet-50 at 224 px?

usage: python -I src/r8_train.py check    GPU rotation against Pillow, on val images
       python -I src/r8_train.py train    4 arms x 5 seeds (GPU)
       python -I src/r8_train.py test     decodes the official test images once and scores them
       python -I src/r8_train.py report   the registered contrasts
       SMOKE=1 ...                        the same on random data, in a separate folder

Rules: experiments/23-r8-pretrained.md. Step 1 and the image tools: src/r8_headroom.py.
"""

import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_headroom as h
from r7_train import Table, above, rotate_tool, theta

from paths import RESULTS, ROOT

ARMS = ("none", "nearest", "bilinear", "reference")
TOOLS = h.METHODS  # nearest, bilinear, bicubic, reference
SEEDS = (10, 11) if h.SMOKE else (10, 11, 12, 13, 14)
SHARE, MAX_ANGLE = 0.5, 20.0
ROTATIONS = (1, 5, 15, 30)
OTHER = (("translate", 0.5), ("shear", 15), ("zoom", 1.05))
TEST = [("rotate", v, s) for v in ROTATIONS for s in (1, -1)] + [(op, v, s) for op, v in OTHER for s in (1, -1)]  # fmt: skip
CKPT = ROOT / "ckpt" / ("r8_train_smoke" if h.SMOKE else "r8_train")
OUT = RESULTS / f"r8_test{'_smoke' if h.SMOKE else ''}.npz"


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
            # crop and rotation together on the 448 px image (bicubic), then the usual shrink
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
    small = h.shrink(d["x"][:256])
    g = torch.arange(h.SMALL) + 0.5 - h.SMALL / 2
    disc = ((g[:, None] ** 2 + g[None] ** 2) <= h.RADIUS**2).numpy()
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

    parts = [np.load(h.W / f"{k}.npz") for k in ("train", "val")]
    x = torch.from_numpy(np.concatenate([p["x"] for p in parts])).cuda()
    y = torch.from_numpy(np.concatenate([p["y"] for p in parts])).long().cuda()
    print(f"{len(x)} training images", flush=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for arm in ARMS:
            # Same seed: same head, order, crops, colours and rotations in every arm.
            f = CKPT / f"{arm}_s{seed}.pt"
            if not f.exists():
                h.fit(x, y, seed, lambda x, j, g, arm=arm: batch(x, j, g, arm), f)


def test():
    todo = [(arm, s) for s in SEEDS for arm in ARMS]
    missing = [k for k in todo if not (CKPT / f"{k[0]}_s{k[1]}.pt").exists()]
    if missing:
        sys.exit(f"test images stay closed: {len(missing)} models are not trained yet")
    if OUT.exists():
        sys.exit(f"{OUT.name} exists: the test images are scored once")
    nets = h.load([CKPT / f"{arm}_s{s}.pt" for arm, s in todo])
    if h.SMOKE:
        d = np.load(h.W / "val.npz")
        big, y = d["x"], d["y"]
    else:
        ids, labels = h.splits()
        big, y = h.read(ids["tst"]), labels[ids["tst"] - 1]
    shape = (len(SEEDS), len(ARMS), len(y))

    def score(z):
        right, prob = h.predict(nets, z, y)
        return right.reshape(shape), prob.reshape(shape)

    small = h.shrink(big)
    res = {}
    res["right|clean"], res["prob|clean"] = score(small)
    with Pool(8) as pool:
        for op, v, s in TEST:
            for tool in TOOLS:
                z = h.changed(pool, big, small, op, v, s, tool)
                res[f"right|{op}|{v}|{s:+d}|{tool}"], res[f"prob|{op}|{v}|{s:+d}|{tool}"] = score(z)  # fmt: skip
            print(f"scored {op} {v} {s:+d}", flush=True)
    np.savez_compressed(OUT, y=y, **res)
    print(f"scored {len(y)} test images", flush=True)


def report():
    d = np.load(OUT)
    d = {k: d[k] for k in d.files}
    t = Table(d, "right")
    print(f"{len(d['y'])} test images, {len(SEEDS)} seeds; points of accuracy")
    print("\nPRIMARY")
    n = t.line("N  inflation nearest, rotation +-15", t.inflation("nearest", v=15))
    print(f"  N: {'PASS' if n['p'] < 0.05 and above(n) else 'FAIL'}")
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
