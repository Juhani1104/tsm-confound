"""Experiment 31: train and score the grid on one dataset. GPU.

usage: SMOKE=1 python -I src/r16_grid.py check     stage 1 checks on random data
       SMOKE=1 python -I src/r16_grid.py smoke     stage 1: every arm, both networks, 2 seeds, 2 epochs
       python -I src/r16_grid.py bench NET STEPS   seconds per training step, for the cost estimate

Rules: experiments/31-grid.md. The test changes are the functions of experiments 24 and 30,
called here, not rewritten: h.changed (rotation, Pillow; reference on the 448 px image),
r15_headroom.lowres (lower resolution) and r15_headroom._orig (orig_box). New here: orig_box for
rotation (the original file's central square at full resolution, rotated with Pillow bicubic,
then reduced to 224 px with Pillow BOX), and one batch function for all 7 arms, so that `none`
is shared by both changes (the crops, flips and colours come from g, the change from g2, and every
arm draws every number).
"""

import io
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_headroom as h

RESNET = (h.network, h.fit)
import r15_headroom as p15  # noqa: E402  (also sets up r12, r14 and r14_truths)

# isort: split
# the order is part of the setup: r10 must come after r15 (both set h.W)
import r10_headroom  # noqa: E402, F401  (replaces h.network and h.fit; undone below)

DINO = (h.network, h.fit)
assert DINO[0] is not RESNET[0] and DINO[1] is not RESNET[1], (
    "DINOv2 builder not installed"
)
h.network, h.fit = RESNET
import r16_analysis as A  # noqa: E402
from r7_train import rotate_tool, theta  # noqa: E402

from paths import RESULTS, ROOT  # noqa: E402

SMOKE = h.SMOKE
ARMS = ("none", "rot_nearest", "rot_bilinear", "rot_reference", "ds_nearest", "ds_bilinear", "ds_reference")  # fmt: skip
OF = {"rotate": ARMS[:4], "lowres": (ARMS[0],) + ARMS[4:]}
SHARE, MAX_ANGLE, MIN_FACTOR = 0.5, 20.0, 0.25
NETS = {"resnet50": (RESNET, 0.01), "dinov2": (DINO, 1e-5)}
SEEDS = (100, 101) if SMOKE else (100, 101, 102, 103, 104)
CKPT = ROOT / "ckpt" / ("r16_smoke" if SMOKE else "r16")


def use(net):
    """Make h build and train `net`: its network, its recipe, its learning rate."""
    (h.network, h.fit), h.LR = NETS[net]


class Host:
    """Images in host memory; indexing with GPU indices returns them on the GPU (as r9_train)."""

    def __init__(self, x):
        self.x = x

    def __len__(self):
        return len(self.x)

    def __getitem__(self, j):
        return self.x[j.cpu()].cuda(non_blocking=True)


def batch(x, j, g, g2, arm):
    """Training images for one batch of any arm.

    Crops (area 0.5 to 1 of the 448 px image), flips and colours: as h.crops, from g.
    The change, from g2: with probability SHARE, a rotation by U[-MAX_ANGLE, MAX_ANGLE] as
    r8_train.batch, or a lower resolution with factor U[MIN_FACTOR, 1] as r12_headroom.batch.
    Every arm draws every number, so arms of a seed differ only where the change is applied."""
    import torch
    from torch.nn import functional as F

    n = len(j)
    u = torch.rand(n, 4, device="cuda", generator=g)
    col = torch.rand(n, 2, 1, 1, 1, device="cuda", generator=g)
    apply = torch.rand(n, device="cuda", generator=g2) < SHARE
    angle = (torch.rand(n, device="cuda", generator=g2) * 2 - 1) * MAX_ANGLE
    factor = MIN_FACTOR + (1 - MIN_FACTOR) * torch.rand(n, device="cuda", generator=g2)
    if arm == "none":
        apply[:] = False
    kind, _, tool = arm.partition("_")
    size = (h.SMALL * factor).round().long().tolist()
    s = (h.BIG * (0.5 + 0.5 * u[:, 0]) ** 0.5).round().long()
    a = (u[:, 1] * (h.BIG - s + 1)).long()
    b = (u[:, 2] * (h.BIG - s + 1)).long()
    xs = x[j]
    out = torch.empty(n, 3, h.SMALL, h.SMALL, device="cuda")
    for i in range(n):
        if kind == "rot" and tool == "reference" and apply[i]:
            continue
        z = xs[i : i + 1, a[i] : a[i] + s[i], b[i] : b[i] + s[i]].permute(0, 3, 1, 2).float()  # fmt: skip
        if kind == "ds" and apply[i] and size[i] < h.SMALL:
            if tool != "reference":
                z = p15.ds.resize(z, h.SMALL, "antialias")
            out[i] = p15.ds.resize(p15.ds.resize(z, size[i], tool), h.SMALL, "bilinear")[0]  # fmt: skip
        else:
            out[i] = F.interpolate(z, (h.SMALL, h.SMALL), mode="bilinear", antialias=True)[0]  # fmt: skip
    if kind == "rot" and apply.any():
        k = apply.nonzero()[:, 0]
        if tool == "reference":
            half = h.BIG / 2
            t = theta(angle[k], s[k] / h.BIG, (b[k] + s[k] / 2) / half - 1, (a[k] + s[k] / 2) / half - 1)  # fmt: skip
            z = xs[k].permute(0, 3, 1, 2).float()
            z = F.grid_sample(z, F.affine_grid(t, z.shape, align_corners=False), "bicubic", "zeros", align_corners=False)  # fmt: skip
            out[k] = F.interpolate(z.clamp(0, 255), (h.SMALL, h.SMALL), mode="bilinear", antialias=True)  # fmt: skip
        else:
            out[k] = rotate_tool(out[k].round(), angle[k], tool)
    flip = u[:, 3] < 0.5
    out[flip] = out[flip].flip(3)
    out = (out - 118) * (0.8 + 0.4 * col[:, 0]) + 118 + 50 * (col[:, 1] - 0.5)
    return out.clamp(0, 255)


def train(x, y, net, seeds=SEEDS, arms=ARMS, ckpt=CKPT):
    """Fine-tune every arm and seed not yet saved. x: (n, 448, 448, 3) uint8 on the host."""
    import torch

    use(net)
    xs, yy = Host(torch.from_numpy(x)), torch.from_numpy(y).long().cuda()
    ckpt.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for arm in arms:
            f = ckpt / f"{net}_{arm}_s{seed}.pt"
            if f.exists():
                continue
            g2 = torch.Generator("cuda").manual_seed(1000 + seed)
            h.fit(xs, yy, seed, lambda x, j, g, arm=arm, g2=g2: batch(x, j, g, g2, arm), f)  # fmt: skip


def _rot_orig(job):
    """orig_box for rotation: the original's central square at full resolution, rotated with
    Pillow bicubic (h.warp), reduced to 224 px with Pillow BOX."""
    from PIL import Image

    data, v, sign = job
    out = []
    for b in data:
        im = Image.open(io.BytesIO(b)).convert("RGB")
        k = min(im.size)
        x0, y0 = (im.width - k) // 2, (im.height - k) // 2
        sq = im.crop((x0, y0, x0 + k, y0 + k))
        if v:
            sq = h.warp(sq, "rotate", v, sign, "bicubic")
        out.append(np.asarray(sq.resize((h.SMALL, h.SMALL), Image.Resampling.BOX)))
    return np.stack(out)


def changed(pool, big, small, data, change, v, sign, tool):
    """224 px uint8 images after one change, by one implementation or truth."""
    if change == "rotate":
        if tool == "orig_box":
            return np.concatenate(pool.map(_rot_orig, [(data[i : i + 16], v, sign) for i in range(0, len(data), 16)]))  # fmt: skip
        return h.changed(pool, big, small, "rotate", v, sign, tool)
    if tool == "orig_box":
        made = np.concatenate(pool.map(p15._orig, [(data[i : i + 16], v) for i in range(0, len(data), 16)]))  # fmt: skip
        return p15.tr.up(made[:, 0])
    return p15.lowres(big, small, v, tool)


def score(net, big, y, data, dataset, seeds=SEEDS, ckpt=CKPT, log=print, of=OF):
    """{key: (seed, arm, image) bool} for one dataset and network, every key of r16_analysis.
    of: the arms scored under each change (stage 2 scores fewer)."""
    use(net)
    small = h.shrink(big)
    res = {}
    with Pool(8) as pool:
        for change in A.CHANGES:
            arms = of[change]
            nets = h.load(
                [ckpt / f"{net}_{arm}_s{s}.pt" for s in seeds for arm in arms]
            )
            shape = (len(seeds), len(arms), len(y))

            def pred(z, nets=nets, shape=shape):
                return h.predict(nets, z, y)[0].reshape(shape)

            res[f"{dataset}|{net}|{change}|0|+1|clean"] = pred(small)
            for v in A.STRENGTHS[change]:
                for sign in A.SIGNS[change]:
                    for tool in A.TOOLS[change] + A.TRUTHS:
                        z = changed(pool, big, small, data, change, v, sign, tool)
                        res[f"{dataset}|{net}|{change}|{v}|{sign:+d}|{tool}"] = pred(z)
                log(f"scored {dataset} {net} {change} {v}")
            del nets
    return res


# ---------------------------------------------------------------------------------------------
# stage 1


def smoke_data(n, seed):
    """Random 448 px images whose red channel carries the label, as the smoke data of R15."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 256, (n, 28, 28, 3), np.uint8).repeat(16, 1).repeat(16, 2)
    y = np.arange(n) % h.CLASSES
    x[..., 0] = (y * (250 // h.CLASSES)).astype(np.uint8)[:, None, None]
    return x, y, [p15.png(i) for i in x]


def check():
    """Stage 1 checks that need a GPU. Each prints PASS or raises."""
    import torch

    big, y, data = smoke_data(64, 1)
    small = h.shrink(big)
    disc = (lambda g: ((g[:, None] ** 2 + g[None] ** 2) <= h.RADIUS**2))(np.arange(h.SMALL) + 0.5 - h.SMALL / 2)  # fmt: skip
    gap = {}
    with Pool(8) as pool:
        # 1. size 0 returns the clean image for every tool (rotation 0; factor 1)
        for tool in A.TOOLS["rotate"]:
            assert np.array_equal(changed(pool, big, small, data, "rotate", 0, 1, tool), small), tool  # fmt: skip
        for tool in A.TOOLS["lowres"]:
            assert np.array_equal(changed(pool, big, small, data, "lowres", 1, 1, tool), small), tool  # fmt: skip
        # truths at size 0, exactly: the rotation reference is the clean image; orig_box is the
        # original reduced with Pillow BOX (smoke originals are PNGs of the 448 px arrays)
        from PIL import Image

        assert np.array_equal(
            changed(pool, big, small, data, "rotate", 0, 1, "reference"), small
        )
        box = np.stack([np.asarray(Image.fromarray(i).resize((h.SMALL, h.SMALL), Image.Resampling.BOX)) for i in big])  # fmt: skip
        for change, v0 in (("rotate", 0), ("lowres", 1)):
            assert np.array_equal(changed(pool, big, small, data, change, v0, 1, "orig_box"), box), change  # fmt: skip
        d = abs(changed(pool, big, small, data, "lowres", 1, 1, "reference").astype(int) - small)[:, disc].mean()  # fmt: skip
        print("PASS size 0: every implementation returns the clean image; rotation reference exact;"
              f" orig_box equals Pillow BOX exactly; lowres reference (bicubic, another filter) {d:.2f} levels from clean")  # fmt: skip
        # 2. at the primary strength every implementation differs from the clean image and the truth
        for change in A.CHANGES:
            v = A.PRIMARY[change]
            truth = changed(pool, big, small, data, change, v, 1, "reference").astype(
                int
            )
            for tool in A.TOOLS[change] + ("orig_box",):
                z = changed(pool, big, small, data, change, v, 1, tool).astype(int)
                gap[change, tool] = abs(z - truth)[:, disc].mean()
                assert abs(z - small)[:, disc].mean() > 1, (change, tool)
                if tool != "orig_box":
                    assert gap[change, tool] > 0.1, (change, tool)
        print("PASS primary strength: every implementation changes the image and differs from the reference;",
              {f"{c} {t}": round(float(g), 2) for (c, t), g in gap.items()})  # fmt: skip
    # 3. GPU training rotation against the Pillow test rotation (as r8_train.check)
    with Pool(8) as pool:
        for mode in ("nearest", "bilinear"):
            pil = h.changed(pool, None, small, "rotate", 15, 1, mode).astype(int)
            z = torch.from_numpy(small).cuda().permute(0, 3, 1, 2).float()
            gpu = rotate_tool(z, torch.full((len(z),), 15.0, device="cuda"), mode).permute(0, 2, 3, 1).cpu().numpy().astype(int)  # fmt: skip
            e = abs(gpu - pil)[:, disc].mean()
            assert e < 1.0, (mode, e)
    print("PASS training rotation matches the Pillow test rotation within 1 level (nearest, bilinear, 15 degrees)")  # fmt: skip
    # 4. arms of a seed differ only where the change is drawn
    xs = Host(torch.from_numpy(big))
    j = torch.arange(32, device="cuda")
    outs = {}
    for arm in ARMS:
        g = torch.Generator("cuda").manual_seed(7)
        g2 = torch.Generator("cuda").manual_seed(1007)
        outs[arm] = batch(xs, j, g, g2, arm)
    g2 = torch.Generator("cuda").manual_seed(1007)
    apply = (torch.rand(32, device="cuda", generator=g2) < SHARE).cpu().numpy()
    g2 = torch.Generator("cuda").manual_seed(1007)
    torch.rand(32, device="cuda", generator=g2)
    torch.rand(32, device="cuda", generator=g2)
    fac = (
        (MIN_FACTOR + (1 - MIN_FACTOR) * torch.rand(32, device="cuda", generator=g2))
        .cpu()
        .numpy()
    )
    changed_ds = apply & ((h.SMALL * fac).round() < h.SMALL)
    for arm in ARMS[1:]:
        diff = (outs[arm] - outs["none"]).abs().flatten(1).amax(1).cpu().numpy()
        want = changed_ds if arm.startswith("ds") else apply
        assert (diff[~want] == 0).all(), (
            arm,
            "differs from none where no change was drawn",
        )
        assert (diff[want] > 0).all(), (arm, "equals none where a change was drawn")
    print(f"PASS shared randomness: every arm equals `none` on the {int((~apply).sum())} undrawn images and differs on the drawn ones")  # fmt: skip


def smoke():
    """Stage 1: train every arm on random data (both networks, 2 seeds, 2 epochs), score a
    calibration set under every change, and run the registered analysis on the result."""
    assert SMOKE, "random data only"
    x, y, _ = smoke_data(320, 2)
    big, yc, data = smoke_data(200, 3)
    scores, t0 = {}, time.time()
    for net in NETS:
        train(x, y, net)
        scores |= score(net, big, yc, data, "smoke")
        print(f"{net} trained and scored, {time.time() - t0:.0f} s", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "r16_smoke.npz"
    np.savez_compressed(out, **scores)
    A.validate(
        scores,
        ("smoke",),
        tuple(NETS),
        len(SEEDS),
        {"smoke": len(yc)},
        unchanged_check=False,
    )
    print("PASS validate: complete scores for every cell")
    st = A.primary(scores, ("smoke",), tuple(NETS))
    for k in (("H1", "reference"), ("H2", "reference")):
        print(f"  smoke {k[0]} under {k[1]}: {st[k]['mean']:+.2f} (random data: any value; the run is what is checked)")  # fmt: skip
    clean = np.mean([scores[f"smoke|{n}|rotate|0|+1|clean"].mean() for n in NETS])
    print(f"  smoke clean accuracy {100 * clean:.1f}% (labels are in the red channel, so above chance {100 / h.CLASSES:.1f}% means training works)")  # fmt: skip
    return out


def bench(net, steps):
    """Seconds per training step at batch 32 on 448 px images, for the cost estimate."""
    import torch

    use(net)
    x, y, _ = smoke_data(32 * (steps + 5), 4)
    xs, yy = Host(torch.from_numpy(x)), torch.from_numpy(y).long().cuda()
    net_ = h.network()
    opt = torch.optim.SGD(net_.parameters(), lr=1e-3)
    g, g2 = (
        torch.Generator("cuda").manual_seed(0),
        torch.Generator("cuda").manual_seed(1),
    )
    times = {}
    for arm in ("none", "rot_reference", "ds_nearest"):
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
# stage 2: calibration on the training data of one candidate dataset


def calibrate(name):
    """`none`, `rot_nearest` and `ds_nearest` (ResNet-50, seed 0) trained on fit, `none` trained a
    second time, all measured on cal. Eligibility (clean accuracy of `none`), the damage table,
    the difficulty-matched pairs and the repeat. Returns the report and a summary."""
    import pickle

    import r16_data as D

    d = D.root(name) / "stage2"
    info = json.loads((d / "done.json").read_text())
    h.CLASSES = info["classes"]
    ck = ROOT / "ckpt" / "r16_stage2" / name
    of = {"rotate": ("none", "rot_nearest"), "lowres": ("none", "ds_nearest")}
    f = np.load(d / "fit.npz")
    print(f"{name}: {info}", flush=True)
    train(f["x"], f["y"], "resnet50", seeds=(0,), arms=("none", "rot_nearest", "ds_nearest"), ckpt=ck)  # fmt: skip
    train(f["x"], f["y"], "resnet50", seeds=(0,), arms=("none",), ckpt=ck / "repeat")
    del f
    c = np.load(d / "cal.npz")
    big, y = c["x"], c["y"]
    data = pickle.load(open(d / "cal_orig.pkl", "rb"))
    s = score("resnet50", big, y, data, name, seeds=(0,), ckpt=ck, of=of)
    rep = score("resnet50", big, y, data, name, seeds=(0,), ckpt=ck / "repeat", of={"rotate": ("none",), "lowres": ("none",)})  # fmt: skip
    np.savez_compressed(RESULTS / f"r16_stage2_{name}.npz", **s)

    def acc(change, v, tool, arm=0, src=s):
        key = f"{name}|resnet50|{change}|{v}|{{}}|{tool}"
        return 100 * np.mean([src[key.format(f"{g:+d}")][0, arm].mean() for g in (A.SIGNS[change] if v else (1,))])  # fmt: skip

    out = {"name": name, "n_cal": len(y)}
    clean = acc("rotate", 0, "clean")
    out["clean_none"] = clean
    out["eligible"] = bool(50 <= clean <= 97)
    lines = [f"{name}: {len(y)} calibration images; clean accuracy of none {clean:.2f} -> {'ELIGIBLE' if out['eligible'] else 'NOT ELIGIBLE'} (rule 4: 50 to 97)"]  # fmt: skip
    lines.append(
        "damage to none (points; clean minus changed), and excess damage (minus the reference)"
    )
    matched = []
    for change in A.CHANGES:
        for v in A.STRENGTHS[change]:
            dmg = {t: clean - acc(change, v, t) for t in A.TOOLS[change] + A.TRUTHS}
            out[f"damage|{change}|{v}"] = dmg
            row = "  ".join(f"{t} {dmg[t]:+.2f} ({dmg[t] - dmg['reference']:+.2f})" for t in A.TOOLS[change] + ("orig_box",))  # fmt: skip
            lines.append(f"  {change} {v}: reference {dmg['reference']:+.2f} | {row}")
            trained = ("nearest", "bilinear", "reference")
            for i, a in enumerate(trained):
                for b in trained[i + 1 :]:
                    if abs(dmg[a] - dmg[b]) < 1:
                        matched.append((change, v, a, b))
            arm = "rot_nearest" if change == "rotate" else "ds_nearest"
            for truth in A.TRUTHS:
                g_tool = acc(change, v, "nearest", 1) - acc(change, v, "nearest", 0)
                g_truth = acc(change, v, truth, 1) - acc(change, v, truth, 0)
                out[f"inflation|{change}|{v}|{truth}"] = g_tool - g_truth
            lines.append(f"    {arm}: gain with nearest {g_tool:+.2f}, with the reference {acc(change, v, 'reference', 1) - acc(change, v, 'reference', 0):+.2f}; inflation {out[f'inflation|{change}|{v}|reference']:+.2f} (reference), {out[f'inflation|{change}|{v}|orig_box']:+.2f} (orig_box)")  # fmt: skip
    out["matched_pairs"] = matched
    lines.append(f"difficulty-matched pairs (|damage difference| < 1 among nearest, bilinear, reference): {matched or 'none'}")  # fmt: skip
    k0 = f"{name}|resnet50|rotate|0|+1|clean"
    agree = float((s[k0][0, 0] == rep[k0][0, 0]).mean())
    c2 = 100 * rep[k0][0, 0].mean()
    out["repeat"] = {
        "clean_first": clean,
        "clean_second": float(c2),
        "agreement": agree,
    }
    lines.append(f"repeat of none, seed 0: clean {clean:.2f} and {c2:.2f}; predictions agree on {100 * agree:.1f}% of images (GPU training is not bit-reproducible)")  # fmt: skip
    text = "\n".join(lines)
    (RESULTS / f"summary_r16_stage2_{name}.txt").write_text(text + "\n")
    print(text, flush=True)
    return text, out


# ---------------------------------------------------------------------------------------------
# stage 3: the registered run


def setup(name):
    """h for this dataset: its classes. Returns the data folder."""
    import r16_data as D

    info = json.loads((D.root(name) / "stage2" / "done.json").read_text())
    h.CLASSES = info["classes"]
    return D.root(name)


def todo(name):
    return [(net, arm, s) for net in NETS for s in SEEDS for arm in ARMS if not (CKPT / name / f"{net}_{arm}_s{s}.pt").exists()]  # fmt: skip


STAGE2 = {
    "food101": 68.49,
    "dtd": 65.96,
    "caltech256": 79.92,
    "smoke": 0.0,
}  # clean, `none`, cal


def fit_seed(name, net, seed):
    """All 7 arms of one network and seed on fit, then the gate on cal (held out): finite weights,
    clean accuracy at most 10 points below stage 2's `none`. Writes the gate to the checkpoints."""
    import torch

    d = setup(name) / "stage2"
    f = np.load(d / "fit.npz")
    print(f"{name} {net} seed {seed}: {len(f['y'])} training images", flush=True)
    train(f["x"], f["y"], net, seeds=(seed,), ckpt=CKPT / name)
    c = np.load(d / "cal.npz")
    files = [CKPT / name / f"{net}_{arm}_s{seed}.pt" for arm in ARMS]
    finite = all(bool(torch.isfinite(v.float()).all()) for f_ in files for v in torch.load(f_, weights_only=True).values())  # fmt: skip
    acc = h.predict(h.load(files), h.shrink(c["x"]), c["y"])[0].reshape(len(ARMS), -1).mean(1) * 100  # fmt: skip
    gate = {
        "finite": finite,
        "clean_cal": dict(zip(ARMS, [round(float(a), 2) for a in acc])),
        "floor": STAGE2[name] - 10,
    }
    gate["pass"] = finite and bool(acc.min() >= gate["floor"])
    (CKPT / name / f"gate_{net}_s{seed}.json").write_text(json.dumps(gate))
    print(f"gate {name} {net} seed {seed}: {gate}", flush=True)
    return gate


def decode_test(name):
    """The test list, decoded here for the first time, once every network of the dataset exists."""
    import pickle

    import r16_data as D

    root = setup(name)
    missing = todo(name)
    if missing:
        raise SystemExit(f"test images stay closed: {len(missing)} networks of {name} are not trained")  # fmt: skip
    gates = [CKPT / name / f"gate_{n}_s{s}.json" for n in NETS for s in SEEDS]
    bad = [
        g.name for g in gates if not g.exists() or not json.loads(g.read_text())["pass"]
    ]
    if bad:
        raise SystemExit(f"test images stay closed: gate not passed for {bad}")
    out = root / "test"
    if (out / "done.json").exists():
        return json.loads((out / "done.json").read_text())
    out.mkdir(exist_ok=True)
    if SMOKE:  # no archive: the smoke calibration set stands in for a test list
        c = np.load(root / "stage2" / "cal.npz")
        np.savez(out / "test.npz", x=c["x"], y=c["y"], name=c["name"])
        (out / "orig.pkl").write_bytes((root / "stage2" / "cal_orig.pkl").read_bytes())
        (out / "done.json").write_text(json.dumps({"test": len(c["y"])}))
        return {"test": len(c["y"])}
    rows = json.loads((root / "lists.json").read_text())["test"]
    data = D._members(name, {n for n, _ in rows})
    with Pool(8) as pool:
        dec = pool.map(D._decode, [data[n] for n, _ in rows], 16)
    np.savez(out / "test.npz", x=np.stack([d[0] for d in dec]), y=np.array([c for _, c in rows]), name=np.array([n for n, _ in rows]))  # fmt: skip
    with open(out / "orig.pkl", "wb") as f:
        pickle.dump([data[n] for n, _ in rows], f)
    info = {
        "test": len(rows),
        "short_side_median": float(np.median([d[1] for d in dec])),
    }
    (out / "done.json").write_text(json.dumps(info))
    return info


def score_test(name, net):
    """Scores of one dataset and network on its test list. Refuses to run twice."""
    import pickle

    root = setup(name)
    f = RESULTS / f"r16_test_{name}_{net}.npz"
    if f.exists():
        raise SystemExit(f"{f.name} exists: the test images are scored once")
    d = np.load(root / "test" / "test.npz")
    data = pickle.load(open(root / "test" / "orig.pkl", "rb"))
    s = score(net, d["x"], d["y"], data, name, ckpt=CKPT / name, log=lambda m: print(m, flush=True))  # fmt: skip
    tmp = f.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **s)
    tmp.rename(f)
    return f.name


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "check":
        check()
    elif step == "smoke":
        smoke()
    elif step == "bench":
        print(json.dumps(bench(sys.argv[2], int(sys.argv[3]))))
