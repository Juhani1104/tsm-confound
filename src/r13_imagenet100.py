"""R13, step 1: experiment 26 (R11) on ImageNet-100, on rented GPUs.

usage: modal run src/r13_modal.py --step prepare | lr | arms | measure      (see src/r13_modal.py)
       SMOKE=1 python -I src/r13_imagenet100.py smoke     all of step 1 on random images, locally

Exploratory design calibration for a registered experiment. R11 found the inflation with
torchvision's default TrivialAugmentWide on Imagewoof: 10 classes, 9,025 training images, and
test images that earlier experiments had scored. This step sets up the same comparison on
ImageNet-100, whose test images have never been opened.

Data, fixed before anything was trained:
- ImageNet-1k (ILSVRC 2012) as parquet on Hugging Face (REPO at revision REV). The shards and
  their sha256 are listed in index/imagenet1k_parquet.json and checked after each download.
- The 100 classes of CMC (Tian et al. 2020; HobbitLong/CMC imagenet100.txt, md5
  9974508e5d4cc0098b70e8b6a0fe6067) in index/imagenet100.txt. Labels 0-99 follow the sorted
  wnids. Hugging Face's labels are mapped through its classes.py, which is parsed, not run.
- Official train images of these classes: 50 per class (seed SPLIT_SEED) are the validation
  images of this step, the rest its training images. The registered run trains on all of them.
- Official validation images of these classes are the test images. They are kept as downloaded
  (the original JPEG bytes), counted, and not decoded here.
- Every image is cut to its central square and resized to 448 px (bicubic), as in R8-R11, then
  kept as JPEG quality 95 without chroma subsampling: the training images would take 76 GB as
  arrays. They are decoded by torchvision (libjpeg-turbo, DECODERS threads), for training and
  for measuring alike, then moved to the GPU.

Training is R11's (pretrained ResNet-50 V1, 224 px input, disc mask, SGD with momentum 0.9,
cosine schedule, weight decay 1e-4, label smoothing 0.1, crops, flips and colours, one
TrivialAugmentWide operation per image in the TA arms, its own random stream), except batch 128
and EPOCHS epochs over the larger set. The learning rate is chosen from LRS by the clean
validation accuracy of the network without augmentation, seed 0; nothing else is selected.
Arms none, ta_nearest, ta_bilinear, ta_reference; seeds 0 and 1. The measure is R11's step 1.
"""

import ast
import hashlib
import io
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r7_train as r7
import r8_headroom as h
import r8_train as t
import r11_headroom as a

from paths import DATA, INDEX, RESULTS, ROOT

SHARDS = json.loads((INDEX / "imagenet1k_parquet.json").read_text())
REPO, REV = SHARDS["repo"], SHARDS["revision"]
WNIDS = sorted((INDEX / "imagenet100.txt").read_text().split())
assert len(set(WNIDS)) == 100
VAL_PER_CLASS = 2 if h.SMOKE else 50
SPLIT_SEED = 20261226
QUALITY = 95
LRS = (0.01, 0.02, 0.04)
SEEDS = (0, 1)
ARMS = ("none", "ta_nearest", "ta_bilinear", "ta_reference")
DECODERS = 12
_POOL = None

h.CLASSES = 100
h.D = DATA / "imagenet100"
h.W = h.D / ("smoke" if h.SMOKE else "v1")
h.BATCH = 16 if h.SMOKE else 128
h.EPOCHS = 1 if h.SMOKE else 3
CKPT = ROOT / "ckpt" / ("r13_smoke" if h.SMOKE else "r13_headroom")
OUT = RESULTS / f"r13_headroom{'_smoke' if h.SMOKE else ''}.npz"


def square_jpeg(raw):
    """Image bytes -> central square at 448 px (bicubic), as JPEG quality 95, 4:4:4."""
    from PIL import Image

    buf = io.BytesIO()
    h.square(Image.open(io.BytesIO(raw))).save(buf, "JPEG", quality=QUALITY, subsampling=0)  # fmt: skip
    return buf.getvalue()


def pack(blobs):
    off = np.zeros(len(blobs) + 1, np.int64)
    off[1:] = np.cumsum([len(b) for b in blobs])
    data = np.empty(off[-1], np.uint8)
    for i, b in enumerate(blobs):
        data[off[i] : off[i + 1]] = np.frombuffer(b, np.uint8)
    return data, off


def hf_labels():
    """wnid -> Hugging Face label, from the order of IMAGENET2012_CLASSES in its classes.py."""
    from huggingface_hub import hf_hub_download

    src = Path(hf_hub_download(REPO, "classes.py", repo_type="dataset", revision=REV)).read_text()  # fmt: skip
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "IMAGENET2012_CLASSES":  # fmt: skip
            v = node.value
            v = v.args[0] if isinstance(v, ast.Call) else v
            keys = list(dict(ast.literal_eval(v)))
            assert len(keys) == 1000 and keys == sorted(keys)
            return {k: i for i, k in enumerate(keys)}
    raise RuntimeError("IMAGENET2012_CLASSES not found")


def shard(name, sha256):
    """One parquet shard -> the images of the 100 classes, in h.D/parts.

    Training images are stored as square_jpeg; validation (test) images as downloaded.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    kind = Path(name).name.split("-")[0]
    f = hf_hub_download(REPO, name, repo_type="dataset", revision=REV, local_dir="/tmp/hf")  # fmt: skip
    s = hashlib.sha256()
    with open(f, "rb") as fh:
        while b := fh.read(2**24):
            s.update(b)
    assert s.hexdigest() == sha256, name
    hf = hf_labels()
    want = {hf[c]: i for i, c in enumerate(WNIDS)}
    tab = pq.read_table(f, columns=["image", "label"])
    lab = tab["label"].to_numpy()
    rows = np.nonzero(np.isin(lab, list(want)))[0]
    img = tab["image"].take(rows).to_pylist()
    y = np.array([want[k] for k in lab[rows]], np.int64)
    names = [Path(r["path"]).name for r in img]
    raw = [r["bytes"] for r in img]
    checked = 0
    if kind == "train":
        for n, k in zip(names, y):  # train file names start with their wnid
            if n.startswith("n") and "_" in n:
                assert n.split("_")[0] == WNIDS[k], (n, WNIDS[k])
                checked += 1
        with Pool(4) as pool:
            raw = pool.map(square_jpeg, raw, 8)
    data, off = pack(raw)
    out = h.D / "parts" / f"{Path(name).stem}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".tmp.npz"), data=data, off=off, y=y, name=np.array(names))
    out.with_suffix(".tmp.npz").rename(out)
    os.remove(f)
    return kind, len(lab), len(y), checked


def assemble():
    """Parts -> one store per kind: train (with the validation split) and test (undecoded)."""
    h.W.mkdir(parents=True, exist_ok=True)
    for kind, store in (("train", "train"), ("validation", "test")):
        expect = [Path(r["name"]).stem for r in SHARDS["shards"] if Path(r["name"]).name.startswith(kind + "-")]  # fmt: skip
        parts = [np.load(h.D / "parts" / f"{p}.npz") for p in expect]
        blobs, y, names = [], [], []
        for d in parts:
            data, off = d["data"], d["off"]
            blobs += [data[off[i] : off[i + 1]] for i in range(len(off) - 1)]
            y.append(d["y"])
            names += list(d["name"])
        y = np.concatenate(y)
        assert len(set(names)) == len(names), "duplicate file names"
        order = sorted(range(len(y)), key=lambda i: (y[i], names[i]))
        data, off = pack([blobs[i] for i in order])
        y, names = y[order], np.array([names[i] for i in order])
        n = np.bincount(y, minlength=100)
        meta = dict(off=off, y=y, name=names)
        if store == "train":
            part = np.zeros(len(y), np.int64)
            rng = np.random.default_rng(SPLIT_SEED)
            for c in range(100):
                k = np.nonzero(y == c)[0]
                part[k[np.sort(rng.permutation(len(k))[:VAL_PER_CLASS])]] = 1
            meta["part"] = part
        np.save(h.W / f"{store}_data.npy", data)
        np.savez(h.W / f"{store}.npz", **meta)
        print(f"{store}: {len(y)} images, {n.min()} to {n.max()} per class, {data.nbytes / 1e9:.2f} GB"
              + (" (not decoded)" if store == "test" else f", {meta['part'].sum()} for validation"), flush=True)  # fmt: skip


class Jpeg:
    """Stored images; indexing with any indices decodes them: (n, 448, 448, 3) uint8 on the GPU."""

    def __init__(self, store, part=None):
        import torch

        m = np.load(h.W / f"{store}.npz")
        self.keep = np.arange(len(m["y"])) if part is None else np.nonzero(m["part"] == part)[0]  # fmt: skip
        self.off = m["off"]
        self.y = m["y"][self.keep]
        self.data = torch.from_numpy(np.load(h.W / f"{store}_data.npy"))

    def __len__(self):
        return len(self.keep)

    def one(self, i):
        from torchvision.io import ImageReadMode, decode_jpeg

        return decode_jpeg(self.data[self.off[i] : self.off[i + 1]], ImageReadMode.RGB)

    def __getitem__(self, j):
        import torch

        idx = self.keep[np.asarray(j.cpu() if hasattr(j, "cpu") else j)]
        z = torch.stack(list(_threads().map(self.one, idx)))
        return z.cuda().permute(0, 2, 3, 1)

    def arrays(self):
        out = [self[np.arange(i, min(i + 256, len(self)))].cpu().numpy() for i in range(0, len(self), 256)]  # fmt: skip
        return np.concatenate(out)


def _threads():
    from concurrent.futures import ThreadPoolExecutor

    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(DECODERS)
    return _POOL


def done():
    """Stops the decoding threads, so that a rented machine can shut down at once."""
    global _POOL
    if _POOL is not None:
        _POOL.shutdown()
        _POOL = None


def smoke():
    """Random images through the whole of step 1, on the local GPU."""
    assert h.SMOKE
    rng = np.random.default_rng(1)
    h.W.mkdir(parents=True, exist_ok=True)
    y = np.repeat(np.arange(100), 6)
    x = rng.integers(0, 256, (len(y), 28, 28, 3), np.uint8).repeat(16, 1).repeat(16, 2)
    x[..., 0] = (y * 2.5).astype(np.uint8)[:, None, None]
    from PIL import Image

    blobs = []
    for im in x:
        buf = io.BytesIO()
        Image.fromarray(im).save(buf, "JPEG", quality=QUALITY, subsampling=0)
        blobs.append(buf.getvalue())
    data, off = pack(blobs)
    part = np.zeros(len(y), np.int64)
    part[::3] = 1
    np.save(h.W / "train_data.npy", data)
    np.savez(h.W / "train.npz", off=off, y=y, name=np.arange(len(y)).astype(str), part=part)  # fmt: skip
    valarrays()
    for lr in LRS:
        fit("none", 0, lr)
    lr = pick_lr()
    for seed in SEEDS:
        for arm in ARMS:
            fit(arm, seed, lr)
    measure()


def ckpt(arm, seed, lr):
    return CKPT / f"{arm}_s{seed}_lr{lr}.pt"


def fit(arm, seed, lr):
    """One network on the training images of this step."""
    import torch

    f = ckpt(arm, seed, lr)
    if f.exists():
        return
    x = Jpeg("train", part=0)
    y = torch.from_numpy(x.y).long().cuda()
    print(f"{arm} seed {seed} lr {lr}: {len(x)} training images", flush=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    h.LR = lr
    g2 = torch.Generator("cuda").manual_seed(1000 + seed)
    h.fit(x, y, seed, lambda x, j, g: a.batch(x, j, g, g2, arm), f)


def valarrays():
    """The validation images of this step, decoded once, as h.W/val.npz (used by measure)."""
    if not (h.W / "val.npz").exists():
        v = Jpeg("train", part=1)
        np.savez(h.W / "val.npz", x=v.arrays(), y=v.y, name=np.load(h.W / "train.npz")["name"][v.keep])  # fmt: skip


def pick_lr():
    """The learning rate of the network without augmentation (seed 0) with the best clean accuracy."""
    d = np.load(h.W / "val.npz")
    small = h.shrink(d["x"])
    nets = h.load([ckpt("none", 0, lr) for lr in LRS])
    acc = 100 * h.predict(nets, small, d["y"])[0].mean(1)
    for lr, v in zip(LRS, acc):
        print(f"lr {lr}: clean validation accuracy {v:.2f}")
    lr = LRS[int(np.argmax(acc))]
    (h.W / "lr.json").write_text(json.dumps({"lr": lr, "accuracy": dict(zip(map(str, LRS), acc.tolist()))}))  # fmt: skip
    print(f"chosen lr {lr}")
    return lr


def measure():
    """R11's step-1 measure, for both seeds; results in the layout of r7_train.Table."""
    d = np.load(h.W / "val.npz")
    big, y = d["x"], d["y"]
    lr = json.loads((h.W / "lr.json").read_text())["lr"]
    nets = h.load([ckpt(arm, s, lr) for s in SEEDS for arm in ARMS])
    shape = (len(SEEDS), len(ARMS), len(y))
    small = h.shrink(big)
    res = {"right|clean": h.predict(nets, small, y)[0].reshape(shape)}
    with Pool(8) as pool:
        for op, v in a.CHANGES:
            for s in (1, -1):
                for tool in a.TOOLS:
                    z = h.changed(pool, big, small, op, v, s, tool)
                    res[f"right|{op}|{v}|{s:+d}|{tool}"] = h.predict(nets, z, y)[0].reshape(shape)  # fmt: skip
    np.savez_compressed(
        OUT, y=y, arms=np.array(ARMS), seeds=np.array(SEEDS), lr=lr, **res
    )
    report()


def report():
    d = np.load(OUT)
    d = {k: d[k] for k in d.files}
    assert tuple(r7.ARMS) == (
        "none",
        "nearest",
        "bilinear",
        "reference",
    )  # = ARMS without ta_
    q = r7.Table(d, "right")
    print(
        f"{len(d['y'])} validation images, seeds {SEEDS}, learning rate {float(d['lr'])}"
    )
    print(
        "points of accuracy, mean of the two directions; [95% over images] [95% over seeds]"
    )
    print(" accuracy without a change")
    for arm in r7.ARMS:
        q.line(arm, q.acc(arm, "clean"))
    for op, v in a.CHANGES:
        print(f" {op} {v}")
        for tool in a.TOOLS:
            q.line(f"damage none, {tool}", q.acc("none", "clean") - q.acc("none", tool, op, v))  # fmt: skip
        for arm in r7.ARMS[1:]:
            for tool in a.TOOLS:
                q.line(f"gain ta_{arm} on {tool}", q.gain(arm, tool, op, v))
            for tool in ("nearest", "bilinear"):
                q.line(
                    f"inflation ta_{arm} on {tool}", q.inflation(arm, op, v, tool=tool)
                )
        for tool in ("nearest", "reference"):
            q.line(f"ta_nearest - ta_reference on {tool}", q.acc("nearest", tool, op, v) - q.acc("reference", tool, op, v))  # fmt: skip


if __name__ == "__main__":
    {"smoke": smoke, "report": report, "check": t.check}[sys.argv[1]]()
