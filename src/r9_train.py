"""R9, registered run: experiment 23 (R8) repeated on Imagewoof.

usage: python -I src/r9_train.py check | train | test | report      (SMOKE=1: random data)

Rules: experiments/24-r9-imagewoof.md. Everything is src/r8_train.py, with the data of
src/r9_headroom.py; training images stay in host memory.
"""

import sys
import tarfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_headroom as h
import r8_train as t
import r9_headroom  # noqa: F401  (switches r8_headroom to Imagewoof)

from paths import RESULTS, ROOT

t.CKPT = ROOT / "ckpt" / ("r9_train_smoke" if h.SMOKE else "r9_train")
t.OUT = RESULTS / f"r9_test{'_smoke' if h.SMOKE else ''}.npz"


class Host:
    """Images in host memory; indexing with GPU indices returns them on the GPU."""

    def __init__(self, x):
        self.x = x

    def __len__(self):
        return len(self.x)

    def __getitem__(self, j):
        return self.x[j.cpu()].cuda(non_blocking=True)


def stream(files):
    """The arrays "x" of uncompressed .npz files, concatenated, read in pieces into one array.

    Memory holds one copy of the images. The first registered attempt (np.concatenate, then
    pin_memory, which rounds 5.4 GB up to 8 GB) was stopped for lack of memory. Pinning gave
    nothing: Host indexes the buffer, and an indexed copy is not pinned. The zip CRC of every
    array is checked.
    """
    import zipfile

    heads = []
    for f in files:
        z = zipfile.ZipFile(f)
        assert z.getinfo("x.npy").compress_type == zipfile.ZIP_STORED
        a = z.open("x.npy")
        v = np.lib.format.read_magic(a)
        fmt = np.lib.format
        read = fmt.read_array_header_1_0 if v == (1, 0) else fmt.read_array_header_2_0
        shape, fortran, dtype = read(a)
        assert not fortran
        heads.append((z, a, shape, dtype))
    shape, dtype = heads[0][2][1:], heads[0][3]
    assert all(s[1:] == shape and d == dtype for _, _, s, d in heads)
    n = sum(s[0] for _, _, s, _ in heads)
    x = np.empty((n, *shape), dtype)
    buf = memoryview(x.reshape(-1).view(np.uint8))
    at = 0
    for z, a, s, d in heads:
        end = at + int(np.prod(s)) * d.itemsize
        while at < end:
            k = a.readinto(buf[at : min(end, at + 2**26)])
            assert k > 0, "file ended early"
            at += k
        assert a.read(1) == b""  # reaching the end checks the CRC
        z.close()
    assert at == len(buf)
    return x


def train():
    import torch

    parts = [h.W / f"{k}.npz" for k in ("train", "val")]
    x = Host(torch.from_numpy(stream(parts)))
    y = torch.from_numpy(np.concatenate([np.load(f)["y"] for f in parts])).long().cuda()
    print(f"{len(x)} training images", flush=True)
    t.CKPT.mkdir(parents=True, exist_ok=True)
    for seed in t.SEEDS:
        for arm in t.ARMS:
            f = t.CKPT / f"{arm}_s{seed}.pt"
            if not f.exists():
                h.fit(x, y, seed, lambda x, j, g, arm=arm: t.batch(x, j, g, arm), f)


def read_test():
    """The official val folder: decoded here for the first time."""
    if h.SMOKE:
        d = np.load(h.W / "val.npz")
        return d["x"], d["y"]
    classes, files = set(), []
    with tarfile.open(h.D / "imagewoof2.tgz", "r|gz") as tar:
        for m in tar:
            if m.isfile() and m.name.endswith(".JPEG"):
                _, part, cls, name = m.name.split("/")
                classes.add(cls)
                if part == "val":
                    files.append((cls, name, tar.extractfile(m).read()))
    classes = sorted(classes)
    files.sort()
    with Pool(8) as pool:
        x = np.stack(pool.map(h._decode, [f[2] for f in files], 16))
    return x, np.array([classes.index(f[0]) for f in files])


def test():
    todo = [(arm, s) for s in t.SEEDS for arm in t.ARMS]
    missing = [k for k in todo if not (t.CKPT / f"{k[0]}_s{k[1]}.pt").exists()]
    if missing:
        sys.exit(f"test images stay closed: {len(missing)} models are not trained yet")
    if t.OUT.exists():
        sys.exit(f"{t.OUT.name} exists: the test images are scored once")
    nets = h.load([t.CKPT / f"{arm}_s{s}.pt" for arm, s in todo])
    big, y = read_test()
    shape = (len(t.SEEDS), len(t.ARMS), len(y))

    def score(z):
        right, prob = h.predict(nets, z, y)
        return right.reshape(shape), prob.reshape(shape)

    small = h.shrink(big)
    res = {}
    res["right|clean"], res["prob|clean"] = score(small)
    with Pool(8) as pool:
        for op, v, s in t.TEST:
            for tool in t.TOOLS:
                z = h.changed(pool, big, small, op, v, s, tool)
                res[f"right|{op}|{v}|{s:+d}|{tool}"], res[f"prob|{op}|{v}|{s:+d}|{tool}"] = score(z)  # fmt: skip
            print(f"scored {op} {v} {s:+d}", flush=True)
    np.savez_compressed(t.OUT, y=y, **res)
    print(f"scored {len(y)} test images", flush=True)


if __name__ == "__main__":
    {"check": t.check, "train": train, "test": test, "report": t.report}[sys.argv[1]]()
