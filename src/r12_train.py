"""R12, registered run: experiment 24 (R9) with lower resolutions in place of rotation.

usage: python -I src/r12_train.py check     the resizing tools against Pillow, on val images
       python -I src/r12_train.py train     4 arms x 5 seeds (GPU)
       python -I src/r12_train.py test      scores the official val folder once
       python -I src/r12_train.py report    the registered contrasts
       SMOKE=1 ...                          the same on random data, in a separate folder

Rules: experiments/27-r12-downscale.md. Data, seeds and recipe are those of src/r9_train.py; the
training images and the test change are those of src/r12_headroom.py. The arms keep the names
of experiment 24, so that its tables apply: none (no change in training), nearest (shrunk with
torch.nn.functional.interpolate's defaults), bilinear (bilinear without antialiasing),
reference (the crop of the 448 px image shrunk with antialiasing).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_headroom as h
import r8_train as t
import r9_headroom  # noqa: F401  (switches r8_headroom to Imagewoof)
import r9_train as w
import r12_headroom as a
from r7_train import Table, above

from paths import RESULTS, ROOT

t.CKPT = ROOT / "ckpt" / ("r12_train_smoke" if h.SMOKE else "r12_train")
t.OUT = RESULTS / f"r12_test{'_smoke' if h.SMOKE else ''}.npz"
FACTORS, TOOLS = (
    a.FACTORS,
    a.TOOLS,
)  # 0.75, 0.5, 0.375, 0.25; nearest, bilinear, antialias, reference
PRIMARY = 0.25


def below(r):
    return r["img"][1] < 0 and r["seed"][1] < 0


def check():
    """The tools on 256 val images: a factor of 1 changes nothing; the reference against Pillow."""
    import torch
    from PIL import Image

    d = np.load(h.W / "val.npz")
    big = d["x"][:256]
    small = h.shrink(big)
    g = torch.arange(h.SMALL) + 0.5 - h.SMALL / 2
    disc = ((g[:, None] ** 2 + g[None] ** 2) <= h.RADIUS**2).numpy()
    for tool in TOOLS[:3]:
        assert np.array_equal(a.lowres(big, small, 1, tool), small), tool
    for f in FACTORS:
        size = round(h.SMALL * f)
        z = torch.from_numpy(big).cuda().permute(0, 3, 1, 2).float()
        gpu = a.resize(z, size, "reference").permute(0, 2, 3, 1).cpu().numpy().astype(int)  # fmt: skip
        pil = np.stack([np.asarray(Image.fromarray(i).resize((size, size), Image.Resampling.BICUBIC)) for i in big]).astype(int)  # fmt: skip
        e = abs(gpu - pil)
        z = torch.from_numpy(small).cuda().permute(0, 3, 1, 2).float()
        near = a.resize(z, size, "nearest").permute(0, 2, 3, 1).cpu().numpy()
        idx = np.floor(np.arange(size) * (h.SMALL / size)).astype(int)
        same = np.array_equal(near, small[:, idx][:, :, idx])
        print(f"factor {f}: reference vs Pillow resize, pixels equal {100 * (e == 0).mean():6.2f}%,"
              f" off by more than 1: {100 * (e > 1).mean():.3f}%, mean diff {e.mean():.3f};"
              f" nearest = every {h.SMALL / size:.3f}th pixel: {same}")  # fmt: skip
        out = {tool: a.lowres(big, small, f, tool) for tool in TOOLS}
        gaps = ", ".join(f"{tool} {abs(out[tool].astype(int) - out['reference'])[:, disc].mean():.2f}" for tool in TOOLS[:3])  # fmt: skip
        print(
            f"  mean grey-level gap of the changed 224 px images to the reference: {gaps}"
        )


def train():
    import torch

    parts = [h.W / f"{k}.npz" for k in ("train", "val")]
    x = w.Host(torch.from_numpy(w.stream(parts)))
    y = torch.from_numpy(np.concatenate([np.load(f)["y"] for f in parts])).long().cuda()
    print(f"{len(x)} training images", flush=True)
    t.CKPT.mkdir(parents=True, exist_ok=True)
    for seed in t.SEEDS:
        for arm in t.ARMS:
            f = t.CKPT / f"{arm}_s{seed}.pt"
            if f.exists():
                continue
            # the same draws, in the same order, in every arm of a seed
            g2 = torch.Generator("cuda").manual_seed(1000 + seed)
            ds = arm if arm == "none" else f"ds_{arm}"
            h.fit(x, y, seed, lambda x, j, g, ds=ds, g2=g2: a.batch(x, j, g, g2, ds), f)


def test():
    todo = [(arm, s) for s in t.SEEDS for arm in t.ARMS]
    missing = [k for k in todo if not (t.CKPT / f"{k[0]}_s{k[1]}.pt").exists()]
    if missing:
        sys.exit(f"test images stay closed: {len(missing)} models are not trained yet")
    if t.OUT.exists():
        sys.exit(f"{t.OUT.name} exists: the test images are scored once")
    nets = h.load([t.CKPT / f"{arm}_s{s}.pt" for arm, s in todo])
    big, y = w.read_test()
    shape = (len(t.SEEDS), len(t.ARMS), len(y))

    def score(z):
        right, prob = h.predict(nets, z, y)
        return right.reshape(shape), prob.reshape(shape)

    small = h.shrink(big)
    res = {}
    res["right|clean"], res["prob|clean"] = score(small)
    for f in FACTORS:
        for tool in TOOLS:
            z = a.lowres(big, small, f, tool)
            res[f"right|lowres|{f}|+1|{tool}"], res[f"prob|lowres|{f}|+1|{tool}"] = score(z)  # fmt: skip
        print(f"scored factor {f}", flush=True)
    np.savez_compressed(t.OUT, y=y, **res)
    print(f"scored {len(y)} test images", flush=True)


def report():
    d = np.load(t.OUT)
    d = {k: d[k] for k in d.files}
    tab = Table(d, "right")

    def acc(arm, tool, f):
        return tab.acc(arm, tool, "lowres", f, 1)

    print(f"{len(d['y'])} test images, {len(t.SEEDS)} seeds; points of accuracy")
    print(f"\nPRIMARY, factor {PRIMARY} ({round(h.SMALL * PRIMARY)} px)")
    f1 = tab.line("F1  nearest arm - reference arm, on nearest", acc("nearest", "nearest", PRIMARY) - acc("reference", "nearest", PRIMARY))  # fmt: skip
    f2 = tab.line("F2  nearest arm - reference arm, on the reference", acc("nearest", "reference", PRIMARY) - acc("reference", "reference", PRIMARY))  # fmt: skip
    ok = f1["p"] < 0.05 and above(f1) and f2["p"] < 0.05 and below(f2)
    print(f"  F: {'PASS' if ok else 'FAIL'}")
    for measure, title in (("right", "accuracy"), ("prob", "probability of the correct class")):  # fmt: skip
        tab = Table(d, measure)
        print(f"\nSECONDARY, {title}")
        for f in FACTORS:
            print(f" factor {f} ({round(h.SMALL * f)} px)")
            for tool in TOOLS:
                tab.line(f"damage none, {tool}", acc("none", "clean", f) - acc("none", tool, f))  # fmt: skip
            for tool in TOOLS[:3]:
                tab.line(f"excess damage none, {tool}", acc("none", "reference", f) - acc("none", tool, f))  # fmt: skip
            for arm in t.ARMS[1:]:
                for tool in TOOLS:
                    tab.line(f"gain {arm} on {tool}", acc(arm, tool, f) - acc("none", tool, f))  # fmt: skip
            for arm in t.ARMS[1:]:
                for tool in ("nearest", "bilinear"):
                    gain = acc(arm, tool, f) - acc("none", tool, f)
                    ref = acc(arm, "reference", f) - acc("none", "reference", f)
                    tab.line(f"inflation {arm} on {tool}", gain - ref)
            for tool in TOOLS:
                for arm in ("nearest", "bilinear"):
                    tab.line(f"{arm} arm - reference arm on {tool}", acc(arm, tool, f) - acc("reference", tool, f))  # fmt: skip
        print(" accuracy without a change")
        for arm in t.ARMS:
            tab.line(arm, tab.acc(arm, "clean"))
        for arm in ("nearest", "bilinear"):
            tab.line(f"{arm} arm - reference arm", tab.acc(arm, "clean") - tab.acc("reference", "clean"))  # fmt: skip


if __name__ == "__main__":
    {"check": check, "train": train, "test": test, "report": report}[sys.argv[1]]()
