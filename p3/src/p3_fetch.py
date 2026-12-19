"""Fetch CIFAR-10 and unpack the training batches only, then fix the sample.

usage: python src/p3_fetch.py            download, check md5, unpack data_batch_1..5
       python src/p3_fetch.py --select   write index/cifar10_p3.json (already done)

The archive (163 MB) is checked against the md5 published on the CIFAR-10 page before
anything in it is opened. test_batch is never extracted: only the five training batches
and batches.meta (the class names) are written to data/cifar-10-batches-py/.

--select draws the same number of images per class from the 50000 training images with
numpy's default_rng(select_seed). An index is the image's position when the five batches
are read in order 1..5. The smoke sample is the first two picks of each class.
"""

import hashlib
import json
import os
import sys
import tarfile
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p3_common import BATCHES, CONFIG, DATA, INDEX, TRAIN_FILES, load_train  # noqa: E402

KEEP = set(TRAIN_FILES) | {"batches.meta"}


def fetch():
    DATA.mkdir(parents=True, exist_ok=True)
    tgz = DATA / "dl" / "cifar-10-python.tar.gz"
    tgz.parent.mkdir(exist_ok=True)
    if not tgz.exists():
        urllib.request.urlretrieve(CONFIG["archive_url"], tgz)
    md5 = hashlib.md5(tgz.read_bytes()).hexdigest()
    if md5 != CONFIG["archive_md5"]:
        sys.exit(f"md5 mismatch: {md5}")
    BATCHES.mkdir(exist_ok=True)
    with tarfile.open(tgz) as tar:
        for m in tar:
            name = m.name.split("/")[-1]
            if m.isfile() and name in KEEP:
                (BATCHES / name).write_bytes(tar.extractfile(m).read())
    print("unpacked", sorted(p.name for p in BATCHES.iterdir()))


def select():
    x, y = load_train()
    rng = np.random.default_rng(CONFIG["select_seed"])
    n, ns = CONFIG["per_class_full"], CONFIG["per_class_smoke"]
    full, smoke = [], []
    for c in range(10):
        pick = rng.choice(np.flatnonzero(y == c), n, replace=False)
        full += pick.tolist()
        smoke += pick[:ns].tolist()
    out = {
        "note": "positions in CIFAR-10 data_batch_1..5 read in order; training set only",
        "select_seed": CONFIG["select_seed"],
        "train_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
        "labels_full": y[full].tolist(),
        "smoke": smoke,
        "full": full,
    }
    json.dump(out, open(INDEX, "w"))
    print("wrote", INDEX, len(full), "full,", len(smoke), "smoke")


if __name__ == "__main__":
    select() if "--select" in sys.argv else fetch()
