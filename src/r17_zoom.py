"""Experiment 32: zoom. Implementations, truths, the training batch, training, gates and scoring.

usage: python -I src/r17_zoom.py local              implementation checks on CPU (no GPU, no data)
       SMOKE=1 python -I src/r17_zoom.py check      stage 1 checks on a GPU (random data)
       SMOKE=1 python -I src/r17_zoom.py smoke      stage 1 smoke run (random data)

Rules: experiments/32-zoom.md. Experiment 31's code is imported, not rewritten: the clean path
(`shrink`), networks, recipes and training loop (r16_grid, r8_headroom), and the Gaussian filter
(`blur` of r15_headroom). The training batch draws exactly experiment 31's random numbers.
"""

import io
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r16_grid as G  # sets up r8_headroom (h), both networks and r15_headroom (p15)
import r17_analysis as A

from paths import RESULTS, ROOT  # noqa: E402

h, p15 = G.h, G.p15
SMOKE = h.SMOKE
ARMS, NEW = A.ARMS, A.ARMS[1:]  # `none` is experiment 31's
SHARE, OUT_LOW = (
    0.5,
    0.25,
)  # zoom drawn on half of the images; zoom out s ~ U[0.25, 1], in U[1, 2]
SEEDS = G.SEEDS
CKPT = ROOT / "ckpt" / ("r17_smoke" if SMOKE else "r17")
CKPT31 = G.CKPT  # experiment 31's networks: `none` is reused from here
STATS = {"zoom_in_reference": 0, "zoom_in_reference_enlarged": 0}


def sigma(s):
    """The low-pass filter's sigma in pixels: the scale-space rule, 0 for s >= 1."""
    return 0.5 * math.sqrt(1 / s**2 - 1) if s < 1 else 0.0


def _grid(s, size, device, dtype):
    """The grid torchvision's tensor affine builds for scale s about the centre (its
    _get_inverse_affine_matrix and _affine_grid; checked against torchvision in `local`)."""
    import torch

    theta = torch.tensor([1 / s, 0.0, 0.0, -0.0, 1 / s, 0.0], dtype=dtype, device=device).reshape(1, 2, 3)  # fmt: skip
    base = torch.empty(1, size, size, 3, dtype=dtype, device=device)
    x = torch.linspace(
        (1.0 - size) * 0.5, (size - 1.0) * 0.5, steps=size, device=device
    )
    base[..., 0].copy_(x)
    base[..., 1].copy_(x.unsqueeze(-1))
    base[..., 2].fill_(1)
    rescaled = theta.transpose(1, 2).div_(torch.tensor([0.5 * size, 0.5 * size], dtype=dtype, device=device))  # fmt: skip
    return base.view(1, size * size, 3).bmm(rescaled).view(1, size, size, 2)


def tool(x, s, name):
    """(n, 3, 224, 224) float, whole numbers 0..255 -> the same after zoom s by one implementation,
    rounded and clamped. No special case at s = 1: the checks verify that it returns the input."""
    import torch
    from torch.nn import functional as F
    from torchvision.transforms.v2 import functional as TF

    s = float(s)
    if name == "lowpass":
        if sigma(s) > 0:
            x = p15.blur(x, sigma(s))
        name = "nearest"
    if name in ("nearest", "bilinear"):
        mode = TF.InterpolationMode.NEAREST if name == "nearest" else TF.InterpolationMode.BILINEAR  # fmt: skip
        z = TF.affine(x, angle=0.0, translate=[0.0, 0.0], scale=s, shear=[0.0, 0.0], interpolation=mode, fill=[0.0])  # fmt: skip
    elif name == "bicubic":
        grid = _grid(s, x.shape[-1], x.device, x.dtype).expand(len(x), -1, -1, -1)
        z = F.grid_sample(
            x, grid, mode="bicubic", padding_mode="zeros", align_corners=False
        )
    elif name in ("antialias", "resize_noaa"):
        m, o = round(h.SMALL * s), (h.SMALL - round(h.SMALL * s)) // 2
        z = torch.zeros_like(x)
        z[..., o : o + m, o : o + m] = F.interpolate(x, (m, m), mode="bilinear", antialias=name == "antialias").round().clamp(0, 255)  # fmt: skip
    else:
        raise ValueError(name)
    return z.round().clamp(0, 255)


def _reference(z, s, rnd):
    """The truth's path on (n, 3, c, c) float images from the 448 px scale: zoom out reduces the
    whole square to m px and pastes it at the centre; zoom in reduces the central square of side
    round(c / s). Antialiased bilinear, the clean path's reduction."""
    import torch
    from torch.nn import functional as F

    c = z.shape[-1]
    if s <= 1:
        m, o = round(h.SMALL * s), (h.SMALL - round(h.SMALL * s)) // 2
        r = F.interpolate(z, (m, m), mode="bilinear", antialias=True)
        out = torch.zeros(len(z), 3, h.SMALL, h.SMALL, device=z.device, dtype=z.dtype)
        out[..., o : o + m, o : o + m] = r.round().clamp(0, 255) if rnd else r
        return out
    side = round(c / s)
    a = (c - side) // 2
    r = F.interpolate(z[..., a : a + side, a : a + side], (h.SMALL, h.SMALL), mode="bilinear", antialias=True)  # fmt: skip
    return r.round().clamp(0, 255) if rnd else r


def _train_one(z, zoom, s, arm):
    """One training image (1, 3, c, c) float from its random crop of the 448 px image."""
    from torch.nn import functional as F

    if zoom and arm == "reference":
        if s > 1:
            STATS["zoom_in_reference"] += 1
            STATS["zoom_in_reference_enlarged"] += round(z.shape[-1] / s) < h.SMALL
        return _reference(z, s, rnd=False)[0]
    out = F.interpolate(z, (h.SMALL, h.SMALL), mode="bilinear", antialias=True)
    return tool(out.round(), s, arm)[0] if zoom else out[0]


def batch(x, j, g, g2, arm):
    """Training images for one batch of any arm. The random numbers are experiment 31's: crops,
    flips and colours from g; from g2 three vectors, which decide here whether to zoom, the
    direction and the scale. `none` ignores them, so it is experiment 31's `none`."""
    import torch

    n = len(j)
    u = torch.rand(n, 4, device="cuda", generator=g)
    col = torch.rand(n, 2, 1, 1, 1, device="cuda", generator=g)
    zoom = torch.rand(n, device="cuda", generator=g2) < SHARE
    d2 = torch.rand(n, device="cuda", generator=g2)
    d3 = torch.rand(n, device="cuda", generator=g2)
    if arm == "none":
        zoom[:] = False
    scale = torch.where(d2 < 0.5, OUT_LOW + (1 - OUT_LOW) * d3, 1 + d3).tolist()
    s = (h.BIG * (0.5 + 0.5 * u[:, 0]) ** 0.5).round().long()
    a = (u[:, 1] * (h.BIG - s + 1)).long()
    b = (u[:, 2] * (h.BIG - s + 1)).long()
    xs = x[j]
    out = torch.empty(n, 3, h.SMALL, h.SMALL, device="cuda")
    zl = zoom.tolist()
    for i in range(n):
        z = xs[i : i + 1, a[i] : a[i] + s[i], b[i] : b[i] + s[i]].permute(0, 3, 1, 2).float()  # fmt: skip
        out[i] = _train_one(z, zl[i], scale[i], arm)
    flip = u[:, 3] < 0.5
    out[flip] = out[flip].flip(3)
    out = (out - 118) * (0.8 + 0.4 * col[:, 0]) + 118 + 50 * (col[:, 1] - 0.5)
    return out.clamp(0, 255)


def train(x, y, net, seeds=SEEDS, arms=NEW, ckpt=CKPT):
    """Fine-tune every arm and seed not yet saved (as r16_grid.train, with this batch). A saved
    network is complete: fit writes it at the end, by renaming. Beside each network trained here,
    the counts of its zoom-in reference images are saved."""
    import torch

    G.use(net)
    xs, yy = G.Host(torch.from_numpy(x)), torch.from_numpy(y).long().cuda()
    ckpt.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for arm in arms:
            f = ckpt / f"{net}_{arm}_s{seed}.pt"
            if f.exists():
                continue
            STATS.update(zoom_in_reference=0, zoom_in_reference_enlarged=0)
            g2 = torch.Generator("cuda").manual_seed(1000 + seed)
            h.fit(xs, yy, seed, lambda x, j, g, arm=arm, g2=g2: batch(x, j, g, g2, arm), f)  # fmt: skip
            f.with_suffix(".stats.json").write_text(json.dumps(STATS))


# ---------------------------------------------------------------------------------------------
# test images under every path


def _device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def tools_on(small, s, name, device=None):
    """(n, 224, 224, 3) uint8 -> the same, zoomed by a tool."""
    import torch

    out = []
    for i in range(0, len(small), 64):
        z = (
            torch.from_numpy(small[i : i + 64])
            .to(device or _device())
            .permute(0, 3, 1, 2)
            .float()
        )
        out.append(tool(z, s, name).byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


def reference(big, s, device=None):
    """(n, 448, 448, 3) uint8 -> (n, 224, 224, 3) uint8: the `reference` truth."""
    import torch

    out = []
    for i in range(0, len(big), 64):
        z = torch.from_numpy(big[i : i + 64]).to(device or _device()).permute(0, 3, 1, 2).float()  # fmt: skip
        out.append(_reference(z, s, rnd=True).byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


def _orig(job):
    """`orig_box` from the original files' central squares: (n, 224, 224, 3) uint8."""
    from PIL import Image

    data, s = job
    out = []
    for b in data:
        im = Image.open(io.BytesIO(b)).convert("RGB")
        k = min(im.size)
        x0, y0 = (im.width - k) // 2, (im.height - k) // 2
        if s <= 1:
            m, o = round(h.SMALL * s), (h.SMALL - round(h.SMALL * s)) // 2
            canvas = np.zeros((h.SMALL, h.SMALL, 3), np.uint8)
            canvas[o : o + m, o : o + m] = np.asarray(im.resize((m, m), Image.Resampling.BOX, (x0, y0, x0 + k, y0 + k)))  # fmt: skip
        else:
            side, cx, cy = k / s, x0 + k / 2, y0 + k / 2
            box = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
            res = Image.Resampling.BOX if side >= h.SMALL else Image.Resampling.BICUBIC
            canvas = np.asarray(im.resize((h.SMALL, h.SMALL), res, box))
        out.append(canvas)
    return np.stack(out)


def orig_box(pool, data, s):
    return np.concatenate(pool.map(_orig, [(data[i : i + 16], s) for i in range(0, len(data), 16)]))  # fmt: skip


def short_sides(data):
    from PIL import Image

    return np.array([min(Image.open(io.BytesIO(b)).size) for b in data])


def changed(pool, big, small, data, s, path):
    """224 px uint8 images at zoom s by one implementation or truth."""
    if path == "clean":
        return small
    if path == "reference":
        return reference(big, s)
    if path == "orig_box":
        return orig_box(pool, data, s)
    return tools_on(small, s, path)


def image_sets():
    """Every (s, path) scored, in order: the clean image, orig_box's baseline, then the grid."""
    return [(1, "clean"), (1, "orig_box")] + [
        (s, p) for s in A.OUT + A.IN for p in A.paths(s)
    ]


def score(net, big, y, data, dataset, seeds=SEEDS, ckpt=CKPT, ckpt_none=CKPT31, arms=ARMS, log=print):  # fmt: skip
    """{key: (seed, arm, image) bool} for one dataset and network, every key of r17_analysis."""
    G.use(net)
    small = h.shrink(big)
    files = [(ckpt_none if arm == "none" else ckpt) / f"{net}_{arm}_s{s}.pt" for s in seeds for arm in arms]  # fmt: skip
    nets = h.load(files)
    shape = (len(seeds), len(arms), len(y))
    res = {}
    with Pool(8) as pool:
        for s, path in image_sets():
            res[A.key(dataset, net, s, path)] = h.predict(nets, changed(pool, big, small, data, s, path), y)[0].reshape(shape)  # fmt: skip
            if path == A.TRUTHS[-1]:
                log(f"scored {dataset} {net} zoom {s:g}")
    return res


# ---------------------------------------------------------------------------------------------
# checks


def patterns():
    """Test images (n, 448, 448, 3) uint8: an off-centre bump, a diagonal line, a checkerboard,
    a constant, a centred square, noise, and a zone plate (every frequency up to Nyquist); their
    originals (PNG)."""
    rng = np.random.default_rng(0)
    g = np.arange(h.BIG) + 0.5
    imgs = [
        255
        * np.exp(-((g[:, None] - 150.0) ** 2 + (g[None] - 290.0) ** 2) / (2 * 12.0**2)),
        255 * (abs(g[:, None] - g[None]) < 3),
        255 * ((np.floor(g[:, None] / 4) + np.floor(g[None] / 4)) % 2),
        np.full((h.BIG, h.BIG), 180.0),
        255 * ((abs(g[:, None] - 224) < 100) & (abs(g[None] - 224) < 100)),
        rng.integers(0, 256, (h.BIG, h.BIG)),
        127.5
        + 127.5
        * np.cos(
            0.5 * np.pi / 317 * ((g[:, None] - 224) ** 2 + (g[None] - 224) ** 2)
        ),  # fmt: skip
    ]
    big = np.stack([np.repeat(np.asarray(i, float)[..., None], 3, 2) for i in imgs]).round().astype(np.uint8)  # fmt: skip
    return big, [p15.png(i) for i in big]


def _shrink(big):
    """The clean path: experiment 31's `shrink` on a GPU; on CPU the same operations."""
    import torch
    from torch.nn import functional as F

    if torch.cuda.is_available():
        return h.shrink(big)
    z = torch.from_numpy(big).permute(0, 3, 1, 2).float()
    z = F.interpolate(z, (h.SMALL, h.SMALL), mode="bilinear", antialias=True)
    return z.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


def _centroid(img):
    w = img[..., 0].astype(float)
    g = np.arange(img.shape[0]) + 0.5
    return (w.sum(1) @ g) / w.sum(), (w.sum(0) @ g) / w.sum()


def local():
    """Checks that need neither a GPU nor data. Each prints PASS or raises."""
    import torch
    from torchvision.transforms.v2 import functional as TF

    big, data = patterns()
    small = _shrink(big)
    with Pool(4) as pool:
        # 1. the grid equals torchvision's: nearest and bilinear through it reproduce TF.affine
        x = torch.from_numpy(small).permute(0, 3, 1, 2).float()
        for s in A.OUT + A.IN + (0.37, 1.33):
            ref = TF.affine(x, angle=0.0, translate=[0.0, 0.0], scale=s, shear=[0.0, 0.0], interpolation=TF.InterpolationMode.NEAREST, fill=[0.0])  # fmt: skip
            grid = _grid(s, h.SMALL, x.device, x.dtype).expand(len(x), -1, -1, -1)
            ones = torch.ones(len(x), 1, h.SMALL, h.SMALL)
            y = torch.nn.functional.grid_sample(torch.cat([x, ones], 1), grid, mode="nearest", padding_mode="zeros", align_corners=False)  # fmt: skip
            mine = torch.where(y[:, 3:] < 0.5, 0.0, y[:, :3])
            assert torch.equal(mine, ref), ("grid, nearest", s)
        print("PASS grid: nearest through our grid equals torchvision's affine exactly at every strength (so bicubic uses its coordinates)")  # fmt: skip
        # 2. s = 1: each path gives its own baseline
        for name in A.TOOLS_OUT + ("bicubic",):
            assert np.array_equal(tools_on(small, 1, name), small), name
        assert np.array_equal(reference(big, 1), small), "reference at s = 1"
        from PIL import Image

        box = np.stack([np.asarray(Image.fromarray(i).resize((h.SMALL, h.SMALL), Image.Resampling.BOX)) for i in big])  # fmt: skip
        assert np.array_equal(orig_box(pool, data, 1), box), "orig_box at s = 1"
        print("PASS s = 1: every tool returns its input, reference the clean image and orig_box Pillow's BOX reduction, exactly")  # fmt: skip
        # 3. centres: the centred square stays centred within 0.5 px under every path and strength
        worst = 0.0
        for s in A.OUT + A.IN:
            for path in A.paths(s):
                z = changed(pool, big[4:5], small[4:5], data[4:5], s, path)[0]
                cy, cx = _centroid(z)
                worst = max(worst, abs(cy - 112), abs(cx - 112))
        assert worst <= 0.5, worst
        # and an off-centre bump moves to centre + s (p - centre), within 1 px (sampling, pasting)
        moved = 0.0
        p = np.array(_centroid(small[0])) - 112
        for s in A.OUT + A.IN:
            for path in A.paths(s):
                z = changed(pool, big[0:1], small[0:1], data[0:1], s, path)[0]
                if z[..., 0].sum() == 0:
                    continue
                moved = max(
                    moved, float(np.abs(np.array(_centroid(z)) - 112 - s * p).max())
                )
        assert moved <= 1.0, moved
        print(f"PASS centres: a centred square moves at most {worst:.3f} px; an off-centre bump lands within {moved:.3f} px of centre + s (p - centre)")  # fmt: skip
        # 4. at the primary strengths every implementation differs from its truth
        gaps = {}
        for s in A.STEPS + (A.V_IN,):
            for truth in A.TRUTHS:
                m, o = (
                    round(h.SMALL * min(s, 1)),
                    (h.SMALL - round(h.SMALL * min(s, 1))) // 2,
                )
                t = changed(pool, big, small, data, s, truth).astype(int)[:, o : o + m, o : o + m]  # content only  # fmt: skip
                for path in A.paths(s)[: -len(A.TRUTHS)]:
                    z = changed(pool, big, small, data, s, path).astype(int)[:, o : o + m, o : o + m]  # fmt: skip
                    gaps[s, truth, path] = float(abs(z - t).mean())
                    assert gaps[s, truth, path] > 0.1, (s, truth, path)
        print("PASS primary strengths: every implementation differs from both truths (mean absolute difference in the content, levels, reference truth):", {f"{s:g} {p}": round(v, 2) for (s, t, p), v in gaps.items() if t == "reference"})  # fmt: skip
        # 5. lowpass: the same as nearest at s >= 1; less power above the new Nyquist at s < 1
        for s in A.IN:
            assert np.array_equal(
                tools_on(small, s, "lowpass"), tools_on(small, s, "nearest")
            ), s
        for s in A.OUT:
            m, o = round(h.SMALL * s), (h.SMALL - round(h.SMALL * s)) // 2
            hi = {}
            for name in ("nearest", "lowpass"):
                for idx in (5, 6):  # noise, zone plate
                    c = tools_on(small[idx : idx + 1], s, name)[0, o : o + m, o : o + m, 0].astype(float)  # fmt: skip
                    f = np.abs(np.fft.fftshift(np.fft.fft2(c - c.mean()))) ** 2
                    r = np.hypot(
                        *np.meshgrid(np.arange(m) - m // 2, np.arange(m) - m // 2)
                    )
                    hi[name, idx] = f[r > m / 4].sum() / f.sum()
            assert all(hi["lowpass", i] < hi["nearest", i] for i in (5, 6)), (s, hi)
        print("PASS lowpass: equals nearest at s >= 1; at every zoom-out strength it leaves less power in the upper half of the band than nearest, on noise and on a zone plate")  # fmt: skip
        # 6. training path = test path, for an image whose random crop is the whole 448 px image;
        # both on the same device, as in the run (cross-device differences: `check`, not a gate)
        dev = _device()
        for s in A.OUT + A.IN:
            for arm in ("nearest", "lowpass"):
                for i in range(len(big)):
                    z = (
                        torch.from_numpy(big[i : i + 1])
                        .to(dev)
                        .permute(0, 3, 1, 2)
                        .float()
                    )
                    tr = _train_one(z, True, s, arm).permute(1, 2, 0).cpu().numpy().astype(np.uint8)  # fmt: skip
                    assert np.array_equal(tr, tools_on(small[i : i + 1], s, arm)[0]), (s, arm, i)  # fmt: skip
            z = torch.from_numpy(big).to(dev).permute(0, 3, 1, 2).float()
            tr = np.stack([_train_one(z[i : i + 1], True, s, "reference").round().clamp(0, 255).permute(1, 2, 0).cpu().numpy() for i in range(len(big))]).astype(np.uint8)  # fmt: skip
            assert np.array_equal(tr, reference(big, s)), ("reference", s)
        print("PASS training equals testing: on a whole-image crop, the training path of nearest, lowpass and reference returns exactly the test image")  # fmt: skip
    # 7. sigma
    assert abs(sigma(0.25) - 1.9365) < 1e-3 and abs(sigma(0.375) - 1.2360) < 1e-3 and sigma(1.5) == 0  # fmt: skip
    print("PASS sigma: 1.94 px at 0.25, 1.24 at 0.375, 0 at zoom in")


def check():
    """Stage 1 checks that need a GPU: the local ones, then the replay of experiment 31's batch."""
    import torch

    local()
    big, y, _ = G.smoke_data(64, 1)
    xs = G.Host(torch.from_numpy(big))
    for step in range(3):
        j = torch.arange(32 * (step % 2), 32 * (step % 2) + 32, device="cuda")
        outs, states = {}, {}
        for arm in ("none31",) + ARMS:
            g = torch.Generator("cuda").manual_seed(7 + step)
            g2 = torch.Generator("cuda").manual_seed(1007 + step)
            outs[arm] = G.batch(xs, j, g, g2, "none") if arm == "none31" else batch(xs, j, g, g2, arm)  # fmt: skip
            states[arm] = (g.get_state(), g2.get_state())
        assert torch.equal(outs["none"], outs["none31"]), (
            "none differs from experiment 31's"
        )
        for arm in ARMS:
            assert all(torch.equal(a_, b_) for a_, b_ in zip(states[arm], states["none31"])), (arm, "generator state")  # fmt: skip
        g2 = torch.Generator("cuda").manual_seed(1007 + step)
        zoom = (torch.rand(32, device="cuda", generator=g2) < SHARE).cpu().numpy()
        for arm in NEW:
            diff = (outs[arm] - outs["none"]).abs().flatten(1).amax(1).cpu().numpy()
            assert (diff[~zoom] == 0).all(), (
                arm,
                "differs from none where no zoom was drawn",
            )
            assert (diff[zoom] > 0).mean() >= 0.9, (
                arm,
                "equals none where a zoom was drawn",
            )  # a scale near 1 may change nothing
    pb, _ = patterns()
    ps = h.shrink(pb)
    diffs = {}
    for s in A.STEPS + (A.V_IN,):
        for name in A.paths(s)[: -len(A.TRUTHS)]:
            diffs[f"{s:g} {name}"] = int((tools_on(ps, s, name) != tools_on(ps, s, name, device="cpu")).sum())  # fmt: skip
        diffs[f"{s:g} reference"] = int((reference(pb, s) != reference(pb, s, device="cpu")).sum())  # fmt: skip
    print(
        f"INFO GPU against CPU, differing pixel values out of {ps.size} (not a gate): {diffs}"
    )
    print("PASS replay: `none` equals experiment 31's batch bit for bit with the same generator states; every new arm equals `none` where no zoom is drawn and differs where one is")  # fmt: skip


def smoke():
    """Stage 1: train the new arms and `none` on random data (both networks, 2 seeds, 2 epochs),
    score them under every path, and run the registered analysis on the result."""
    assert SMOKE, "random data only"
    x, y, _ = G.smoke_data(320, 2)
    big, yc, data = G.smoke_data(200, 3)
    scores, t0 = {}, time.time()
    for net in G.NETS:
        train(x, y, net, arms=ARMS)
        scores |= score(net, big, yc, data, "smoke", ckpt_none=CKPT)
        print(f"{net} trained and scored, {time.time() - t0:.0f} s", flush=True)
    scores["meta|smoke|short_side"] = short_sides(data)
    scores["meta|smoke|test_sha256"] = np.array(A.test_sha(range(len(yc))))
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS / "r17_smoke.npz", **scores)
    txt = A.report(scores, ("smoke",), tuple(G.NETS), len(SEEDS), {"smoke": len(yc)}, unchanged_check=False, draws=2000, secondary_draws=200)  # fmt: skip
    print("PASS validate and report: complete scores for every key; the report ran")
    print(f"  enlarged zoom-in images in the reference arm: {STATS}")
    clean = np.mean([scores[A.key("smoke", n, 1, "clean")].mean() for n in G.NETS])
    print(f"  smoke clean accuracy {100 * clean:.1f}% (labels in the red channel; above chance {100 / h.CLASSES:.1f}% means training works)")  # fmt: skip
    print("\n" + txt)
    return txt


def bench(net, steps):
    """Seconds per training step at batch 32 on 448 px images, for every arm of this experiment
    (as r16_grid.bench, with this batch): the cost estimate of stage 3."""
    import torch

    G.use(net)
    x, y, _ = G.smoke_data(32 * (steps + 5), 4)
    xs, yy = G.Host(torch.from_numpy(x)), torch.from_numpy(y).long().cuda()
    net_ = h.network()
    opt = torch.optim.SGD(net_.parameters(), lr=1e-3)
    times = {}
    for arm in ARMS:
        g, g2 = (
            torch.Generator("cuda").manual_seed(0),
            torch.Generator("cuda").manual_seed(1),
        )
        for i in range(steps + 5):
            if i == 5:
                torch.cuda.synchronize()
                t0 = time.time()
            j = torch.arange(32 * i, 32 * (i + 1), device="cuda")
            xb = batch(xs, j, g, g2, arm).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda"):
                loss = torch.nn.functional.cross_entropy(net_(xb), yy[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        times[arm] = (time.time() - t0) / steps
    return {"gpu": torch.cuda.get_device_name(), "net": net, "seconds_per_step": times}


# ---------------------------------------------------------------------------------------------
# stage 2: checkpoints, reuse, damage table and images, on calibration only


EXACT_REPLAY = ("resnet50",)  # amendment 1: DINOv2's GPU training is not reproducible


def stage2(name):
    """On one dataset's calibration split. No test image is opened; the test list is read as
    names only, for its SHA-256. Checks:
    - the 30 reused `none` networks: their hashes, and their clean accuracy, which must match
      experiment 31's record within one image;
    - every path: content in place, not degenerate (the damage table is reported only);
    - the strata of k;
    - for DTD, the replay: `none` retrained under this code (seed 100, both networks) in a new
      folder, whose correctness must equal the reused network's on every calibration image.
    Amendment 1 (2027-01-02): DINOv2's training on the GPU is not reproducible (the backward
    passes of Flash Attention and of the bicubic position-embedding interpolation have no
    deterministic implementation), so its replay is reported, not gated: images that differ in
    each direction and the accuracy difference. ResNet-50's replay keeps the gate. New gate: the
    scoring path's clean correctness equals a direct prediction (experiment 31's clean scoring
    call) of the same reused weights on every seed and image. The data files' SHA-256 is
    recorded, and every run also writes a timestamped record, so no run is overwritten.
    Diagnostics are saved first, with a pass record on the volume; then any failure stops."""
    import hashlib
    import pickle

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    root = G.setup(name)
    c = np.load(root / "stage2" / "cal.npz")
    big, yc = c["x"], c["y"]
    data = pickle.load(open(root / "stage2" / "cal_orig.pkl", "rb"))
    small = h.shrink(big)
    fail = []
    out = {"name": name, "n_cal": len(yc), "short_side": np.percentile(short_sides(data), [10, 50, 90]).tolist()}  # fmt: skip
    if not SMOKE:
        names = [n for n, _ in json.loads((root / "lists.json").read_text())["test"]]
        out["test_sha256"], out["n_test"] = A.test_sha(names), len(names)
    out["hash"] = {f"{net}_none_s{sd}": hashlib.sha256((CKPT31 / name / f"{net}_none_s{sd}.pt").read_bytes()).hexdigest() for net in G.NETS for sd in SEEDS}  # fmt: skip
    out["data_sha256"] = {p: hashlib.sha256((root / "stage2" / p).read_bytes()).hexdigest() for p in ("cal.npz", "cal_orig.pkl", "fit.npz")}  # fmt: skip
    deg = {}
    with Pool(8) as pool:
        for s, path in image_sets()[1:]:
            z = changed(pool, big, small, data, s, path).astype(float)
            inside = z
            if s < 1:
                m, o = round(h.SMALL * s), (h.SMALL - round(h.SMALL * s)) // 2
                inside = z[:, o : o + m, o : o + m]
                outside = z.copy()
                outside[:, o : o + m, o : o + m] = 0
                if outside.max() != 0:
                    fail.append(f"{s:g} {path}: content outside its place")
            ratio = float(inside.var(axis=(1, 2, 3)).mean() / small.astype(float).var(axis=(1, 2, 3)).mean())  # fmt: skip
            deg[f"{s:g} {path}"] = round(ratio, 3)
            if ratio < 0.25:
                fail.append(f"{s:g} {path}: variance ratio {ratio:.3f} below 0.25")
    out["variance_ratio"] = deg
    sc = {}
    for net in G.NETS:
        sc |= score(net, big, yc, data, name, ckpt_none=CKPT31 / name, arms=("none",))
    out["none_cal"] = {k: round(100 * float(v.mean()), 3) for k, v in sc.items()}
    out["none_clean_by_seed"] = {}
    for net in G.NETS:
        x = sc[A.key(name, net, 1, "clean")][:, 0]
        for i, sd in enumerate(SEEDS):
            got, rec = 100 * float(x[i].mean()), gate31(name, net, sd)
            out["none_clean_by_seed"][f"{net} {sd}"] = [round(got, 3), rec]
            if not SMOKE and abs(got - rec) > 100 / len(yc) + 0.005:
                fail.append(f"{net} seed {sd}: none's clean accuracy {got:.3f} differs from experiment 31's record {rec}")  # fmt: skip
    out["clean_path_mismatch"] = {}
    for net in G.NETS:
        G.use(net)
        direct = h.predict(h.load([CKPT31 / name / f"{net}_none_s{sd}.pt" for sd in SEEDS]), small, yc)[0]  # fmt: skip
        k = int(
            (np.asarray(direct, bool) != sc[A.key(name, net, 1, "clean")][:, 0]).sum()
        )
        out["clean_path_mismatch"][net] = k
        if k:
            fail.append(f"{net}: the scoring path differs from a direct prediction on {k} (seed, image) pairs")  # fmt: skip
    if name == "dtd":
        run = CKPT / "replay" / name / stamp
        f = np.load(root / "stage2" / "fit.npz")
        agree, split = {}, {}
        for net in G.NETS:
            train(f["x"], f["y"], net, seeds=(100,), arms=("none",), ckpt=run)
            a = np.asarray(h.predict(h.load([CKPT31 / name / f"{net}_none_s100.pt", run / f"{net}_none_s100.pt"]), small, yc)[0], bool)  # fmt: skip
            old_only, new_only = int((a[0] & ~a[1]).sum()), int((~a[0] & a[1]).sum())
            agree[net] = old_only + new_only
            split[net] = {"right only for experiment 31's network": old_only, "right only for the replay": new_only, "accuracy, replay minus experiment 31 (points)": round(100 * (new_only - old_only) / len(yc), 3), "gated": net in EXACT_REPLAY}  # fmt: skip
            if agree[net] and net in EXACT_REPLAY:
                fail.append(f"replay {net}: {agree[net]} calibration images differ")
        out["replay_folder"], out["replay_disagreements"], out["replay_split"] = str(run), agree, split  # fmt: skip
    out["fail"], out["pass"], out["run"] = fail, not fail, stamp
    text = json.dumps(out, indent=1)
    (RESULTS / f"summary_r17_stage2_{name}.txt").write_text(text + "\n")
    np.savez_compressed(RESULTS / f"r17_stage2_{name}.npz", **sc)
    (CKPT / "stage2").mkdir(parents=True, exist_ok=True)
    (CKPT / "stage2" / f"{name}.json").write_text(text)
    (CKPT / "stage2" / "runs").mkdir(exist_ok=True)
    (CKPT / "stage2" / "runs" / f"{name}_{stamp}.json").write_text(text)
    print(text, flush=True)
    if fail:
        raise SystemExit(f"stage 2 failed for {name}: {fail}")
    return out


# ---------------------------------------------------------------------------------------------
# stage 3: the registered run

DATASETS = ("food101", "dtd", "caltech256")


def gate31(name, net, seed):
    """Experiment 31's recorded clean calibration accuracy of `none` (two decimals)."""
    if SMOKE:
        return 0.0
    return json.loads((CKPT31 / name / f"gate_{net}_s{seed}.json").read_text())["clean_cal"]["none"]  # fmt: skip


def preflight(kind):
    """Before training ("train"): stage 2 passed on all three datasets. Before test scoring
    ("test"): also all 30 gates passed, all 90 new networks exist, and all 30 reused networks
    exist with the hashes stage 2 recorded. Raises on any problem."""
    import hashlib

    bad, rec = [], {}
    for d in DATASETS:
        m = CKPT / "stage2" / f"{d}.json"
        rec[d] = json.loads(m.read_text()) if m.exists() else {}
        if not rec[d].get("pass"):
            bad.append(f"stage 2 not passed: {d}")
    if kind == "test":
        for d in DATASETS:
            for n in G.NETS:
                for sd in SEEDS:
                    g = CKPT / d / f"gate_{n}_s{sd}.json"
                    if not g.exists() or not json.loads(g.read_text()).get("pass"):
                        bad.append(f"gate not passed: {d} {n} {sd}")
                    bad += [f"missing: {d} {n} {arm} {sd}" for arm in NEW if not (CKPT / d / f"{n}_{arm}_s{sd}.pt").exists()]  # fmt: skip
                    f = CKPT31 / d / f"{n}_none_s{sd}.pt"
                    if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != rec[d].get("hash", {}).get(f"{n}_none_s{sd}"):  # fmt: skip
                        bad.append(f"reused none missing or changed: {d} {n} {sd}")
    if bad:
        raise SystemExit(f"{kind} refused, {len(bad)} problems: {bad[:6]}")
    print(f"PASS preflight {kind}")
    return True


def fit_seed(name, net, seed):
    """The 3 new arms of one network and seed on fit, then the gate on cal (held out): finite
    weights, and each arm's correct calibration images at least the reused `none`'s (scored now,
    exactly) minus a tenth of the images, that is at most 10 points below. A failed gate stops
    the run: the job fails."""
    import torch

    preflight("train")
    d = G.setup(name) / "stage2"
    f = np.load(d / "fit.npz")
    print(f"{name} {net} seed {seed}: {len(f['y'])} training images", flush=True)
    train(f["x"], f["y"], net, seeds=(seed,), ckpt=CKPT / name)
    c = np.load(d / "cal.npz")
    files = [CKPT / name / f"{net}_{arm}_s{seed}.pt" for arm in NEW]
    finite = all(bool(torch.isfinite(v.float()).all()) for f_ in files for v in torch.load(f_, weights_only=True).values())  # fmt: skip
    right = h.predict(h.load([CKPT31 / name / f"{net}_none_s{seed}.pt"] + files), h.shrink(c["x"]), c["y"])[0]  # fmt: skip
    n, k = right.shape[1], [int(v) for v in right.sum(1)]
    within = {arm: 10 * (k[0] - k[i + 1]) <= n for i, arm in enumerate(NEW)}
    stats = {}
    for arm in NEW:
        sf = CKPT / name / f"{net}_{arm}_s{seed}.stats.json"
        stats[arm] = json.loads(sf.read_text()) if sf.exists() else None
    gate = {"finite": finite, "n_cal": n, "correct": dict(zip(("none",) + NEW, k)), "none_record_31": gate31(name, net, seed), "within_10_points": within, "stats": stats}  # fmt: skip
    gate["pass"] = finite and all(within.values())
    (CKPT / name / f"gate_{net}_s{seed}.json").write_text(json.dumps(gate))
    print(f"gate {name} {net} seed {seed}: {gate}", flush=True)
    if not gate["pass"]:
        raise SystemExit(f"gate failed: {name} {net} seed {seed}")
    return gate


def score_test(name, net):
    """Scores of one dataset and network on its test list (decoded in experiment 31). Refuses to
    run twice, or before the preflight for testing passes (all 90 networks, all 30 gates)."""
    import pickle

    root = G.setup(name)
    f = RESULTS / f"r17_test_{name}_{net}.npz"
    if f.exists():
        raise SystemExit(f"{f.name} exists: the test images are scored once")
    preflight("test")
    d = np.load(root / "test" / "test.npz")
    data = pickle.load(open(root / "test" / "orig.pkl", "rb"))
    s = score(net, d["x"], d["y"], data, name, ckpt=CKPT / name, ckpt_none=CKPT31 / name, log=lambda m: print(m, flush=True))  # fmt: skip
    s[f"meta|{name}|short_side"] = short_sides(data)
    s[f"meta|{name}|test_sha256"] = np.array(A.test_sha(d["name"]))
    small = h.shrink(d["x"])
    with Pool(8) as pool:
        s[f"meta|{name}|s1_pixel|orig_box"] = np.array(abs(orig_box(pool, data, 1).astype(int) - small).mean())  # fmt: skip
    s[f"meta|{name}|s1_pixel|reference"] = np.array(abs(reference(d["x"], 1).astype(int) - small).mean())  # fmt: skip
    tmp = f.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **s)
    tmp.rename(f)
    return f.name


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "local":
        local()
    elif step == "check":
        check()
    elif step == "smoke":
        print(smoke())
    else:
        raise SystemExit(f"unknown step {step}")
