"""R15, registered run: experiment 30. Must a held-out test implementation also antialias, and
does the choice it makes hold under a truth that our code did not make?

usage: python -I src/r15_train.py train     4 arms x 8 seeds (GPU)
       python -I src/r15_train.py test      decodes the official test list once and scores it
       python -I src/r15_train.py report    the registered tests and the secondary results
       SMOKE=1 ...                          the same on random data, in a separate folder

Rules: experiments/30-r15-antialias.md. Everything is src/r15_headroom.py (data, arms, tests and
analysis), with seeds 10-17, training on the official trainval list (3,680 images, the train and
val arrays of step 1 together), and the official test list (3,669 images) decoded and scored
once.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_headroom as h
import r15_headroom as a
from r9_train import stream

from paths import RESULTS, ROOT

SEEDS = (10, 11) if h.SMOKE else tuple(range(10, 18))
CKPT = ROOT / "ckpt" / ("r15_train_smoke" if h.SMOKE else "r15_train")
OUT = RESULTS / f"r15_test{'_smoke' if h.SMOKE else ''}.npz"


def train():
    import torch

    parts = [h.W / f"{k}.npz" for k in ("train", "val")]
    x = torch.from_numpy(stream(parts))
    y = torch.from_numpy(np.concatenate([np.load(f)["y"] for f in parts])).long().cuda()
    a.fit(x, y, SEEDS, CKPT)


def test():
    todo = [(arm, s) for s in SEEDS for arm in a.ARMS]
    missing = [k for k in todo if not (CKPT / f"{k[0]}_s{k[1]}.pt").exists()]
    if missing:
        sys.exit(f"test images stay closed: {len(missing)} models are not trained yet")
    if OUT.exists():
        sys.exit(f"{OUT.name} exists: the test images are scored once")
    nets = h.load([CKPT / f"{arm}_s{s}.pt" for arm, s in todo])
    if h.SMOKE:
        d = np.load(h.W / "val.npz")
        big, y, data = d["x"], d["y"], [a.png(x) for x in d["x"]]
    else:
        big, y, _, data, short = a.read(a.lists()["test"])
        print(f"short side below 448 px: {(short < h.BIG).sum()}, below 224: {(short < h.SMALL).sum()}", flush=True)  # fmt: skip
    res = a.score_all(nets, big, y, data, SEEDS, lambda m: print(m, flush=True))
    np.savez_compressed(OUT, y=y, arms=np.array(a.ARMS), **res)
    print(f"scored {len(y)} test images", flush=True)


def report():
    a.Analysis(dict(np.load(OUT))).report()


if __name__ == "__main__":
    {"train": train, "test": test, "report": report}[sys.argv[1]]()
