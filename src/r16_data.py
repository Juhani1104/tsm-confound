"""Experiment 31: candidate datasets. Download, official lists, and the training data only.

usage: python -I src/r16_data.py download NAME    the archive, with its size, md5 and sha256 recorded
       python -I src/r16_data.py prepare NAME     training images only: fit and cal arrays at 448 px

Rules (experiments/31-grid.md): the test list is read as names only. No test image is decoded
here. Training lists over 20,000 images and test lists over 10,000 are reduced to a fixed random
order per class (seed 20270101), keeping class proportions. Calibration: within each class, in
name order, every fifth image (positions 5, 10, ...) is cal and the rest is fit.

SUN397 is the first candidate. Its official address returned 404 on 2026-12-31, so it fails
eligibility rule 3, and the loaders below start with Food-101.
"""

import hashlib
import io
import json
import os
import pickle
import sys
import tarfile
import urllib.request
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA

SPECS = {
    "food101": (
        "http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz",
        "85eeb15f3717b99a5da872d97d918f87",
    ),  # fmt: skip
    "dtd": (
        "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz",
        "fff73e5086ae6bdbea199a49dfb8a4c1",
    ),  # fmt: skip
    "caltech256": (
        "https://data.caltech.edu/records/nyy15-4j048/files/256_ObjectCategories.tar",
        "67b4f42ca05d46448c6bb8ecd2220f6d",
    ),  # fmt: skip
    "cub": (
        "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz",
        None,
    ),
}
ORDER = ("sun397", "food101", "dtd", "caltech256", "cub")
TRAIN_CAP, TEST_CAP, SEED = 20000, 10000, 20270101


def root(name):
    return DATA / "r16" / name


def archive(name):
    return root(name) / SPECS[name][0].rsplit("/", 1)[1]


def download(name):
    url, md5 = SPECS[name]
    f = archive(name)
    f.parent.mkdir(parents=True, exist_ok=True)
    rec = root(name) / "archive.json"
    if rec.exists():
        return json.loads(rec.read_text())
    h5, h256, n = hashlib.md5(usedforsecurity=False), hashlib.sha256(), 0
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=120) as src, open(f.with_suffix(".part"), "wb") as out:  # fmt: skip
        while buf := src.read(1 << 22):
            h5.update(buf)
            h256.update(buf)
            out.write(buf)
            n += len(buf)
    if md5 and h5.hexdigest() != md5:
        raise ValueError(
            f"{name}: md5 {h5.hexdigest()} differs from the published {md5}"
        )
    f.with_suffix(".part").rename(f)
    info = {"url": url, "bytes": n, "md5": h5.hexdigest(), "sha256": h256.hexdigest(), "published_md5": md5}  # fmt: skip
    rec.write_text(json.dumps(info, indent=1))
    return info


def _members(name, want):
    """{member name: bytes} for the members named in want, one pass over the archive."""
    got = {}
    with tarfile.open(archive(name), "r|*") as tar:
        for m in tar:
            if m.isfile() and m.name in want:
                got[m.name] = tar.extractfile(m).read()
    missing = set(want) - set(got)
    if missing:
        raise ValueError(
            f"{name}: {len(missing)} members missing, e.g. {sorted(missing)[:2]}"
        )
    return got


def _names(name):
    with tarfile.open(archive(name), "r|*") as tar:
        return [m.name for m in tar if m.isfile()]


def lists(name):
    """{"train": [(member, label)], "test": [...]}, sorted, and the class names."""
    if name == "food101":
        t = _members(name, {"food-101/meta/train.txt", "food-101/meta/test.txt", "food-101/meta/classes.txt"})  # fmt: skip
        classes = t["food-101/meta/classes.txt"].decode().split()
        out = {}
        for k in ("train", "test"):
            rows = t[f"food-101/meta/{k}.txt"].decode().split()
            out[k] = sorted((f"food-101/images/{r}.jpg", classes.index(r.split("/")[0])) for r in rows)  # fmt: skip
        return out, classes
    if name == "dtd":
        want = {f"dtd/labels/{k}1.txt" for k in ("train", "val", "test")}
        t = _members(name, want)
        rows = {k: t[f"dtd/labels/{k}1.txt"].decode().split() for k in ("train", "val", "test")}  # fmt: skip
        classes = sorted({r.split("/")[0] for r in rows["test"]})

        def lab(rs):
            return sorted(
                (f"dtd/images/{r}", classes.index(r.split("/")[0])) for r in rs
            )

        return {
            "train": lab(rows["train"] + rows["val"]),
            "test": lab(rows["test"]),
        }, classes
    if name == "caltech256":
        files = [
            n
            for n in _names(name)
            if n.lower().endswith(".jpg") and "257.clutter" not in n
        ]
        classes = sorted({n.split("/")[1] for n in files})
        out = {"train": [], "test": []}
        for c, cls in enumerate(classes):
            mine = sorted(n for n in files if n.split("/")[1] == cls)
            out["train"] += [(n, c) for n in mine[:60]]
            out["test"] += [(n, c) for n in mine[60:]]
        return {k: sorted(v) for k, v in out.items()}, classes
    if name == "cub":
        base = "CUB_200_2011/"
        t = _members(name, {base + f for f in ("images.txt", "image_class_labels.txt", "train_test_split.txt", "classes.txt")})  # fmt: skip
        path = dict(r.split() for r in t[base + "images.txt"].decode().splitlines() if r.strip())  # fmt: skip
        lab = dict(r.split() for r in t[base + "image_class_labels.txt"].decode().splitlines() if r.strip())  # fmt: skip
        tr = dict(r.split() for r in t[base + "train_test_split.txt"].decode().splitlines() if r.strip())  # fmt: skip
        classes = [r.split()[1] for r in t[base + "classes.txt"].decode().splitlines() if r.strip()]  # fmt: skip
        out = {"train": [], "test": []}
        for i, p in path.items():
            out["train" if tr[i] == "1" else "test"].append((base + "images/" + p, int(lab[i]) - 1))  # fmt: skip
        return {k: sorted(v) for k, v in out.items()}, classes
    raise ValueError(name)


def reduce(rows, cap, n_classes):
    """At most cap rows, keeping class proportions, in a fixed random order per class."""
    if len(rows) <= cap:
        return rows
    rng = np.random.default_rng(SEED)
    keep = []
    for c in range(n_classes):
        mine = [r for r in rows if r[1] == c]
        k = round(cap * len(mine) / len(rows))
        keep += [mine[i] for i in sorted(rng.permutation(len(mine))[:k])]
    return sorted(keep)


def calibration(rows, n_classes):
    fit, cal = [], []
    for c in range(n_classes):
        mine = sorted(r for r in rows if r[1] == c)
        for i, r in enumerate(mine):
            (cal if i % 5 == 4 else fit).append(r)
    return sorted(fit), sorted(cal)


def _decode(b):
    from PIL import Image

    import r8_headroom as h

    im = Image.open(io.BytesIO(b))
    return np.asarray(h.square(im)), min(im.size)


def prepare(name):
    out = root(name) / "stage2"
    if (out / "done.json").exists():
        return json.loads((out / "done.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    rows, classes = lists(name)
    train = reduce(rows["train"], TRAIN_CAP, len(classes))
    test = reduce(rows["test"], TEST_CAP, len(classes))
    fit, cal = calibration(train, len(classes))
    (root(name) / "lists.json").write_text(json.dumps({"classes": classes, "train": train, "test": test}))  # fmt: skip
    data = _members(name, {n for n, _ in train})  # training members only
    info = {"name": name, "classes": len(classes), "train_official": len(rows["train"]), "test_official": len(rows["test"]),  # fmt: skip
            "train": len(train), "test": len(test), "fit": len(fit), "cal": len(cal)}  # fmt: skip
    with Pool(8) as pool:
        for part, rs in (("fit", fit), ("cal", cal)):
            dec = pool.map(_decode, [data[n] for n, _ in rs], 16)
            x = np.stack([d[0] for d in dec])
            short = np.array([d[1] for d in dec])
            np.savez(out / f"{part}.npz", x=x, y=np.array([c for _, c in rs]), name=np.array([n for n, _ in rs]))  # fmt: skip
            info[f"{part}_short_side_median"] = float(np.median(short))
            info[f"{part}_short_below_448"] = int((short < 448).sum())
            if part == "cal":
                with open(out / "cal_orig.pkl", "wb") as f:
                    pickle.dump([data[n] for n, _ in rs], f)
            del x, dec
    (out / "done.json").write_text(json.dumps(info, indent=1))
    return info


if __name__ == "__main__":
    step, name = sys.argv[1], sys.argv[2]
    print(json.dumps({"download": download, "prepare": prepare}[step](name), indent=1))
