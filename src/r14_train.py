"""R14, registered run: experiment 29. Does a test with an implementation that no candidate was
trained with give the right estimate and the right choice, where the training tool does not?

usage: python -I src/r14_train.py train     7 arms x 5 seeds (GPU)
       python -I src/r14_train.py test      decodes the official test split once and scores it
       python -I src/r14_train.py report    the registered test (C) and the secondary results
       SMOKE=1 ...                          the same on random data, in a separate folder

Rules: experiments/29-r14-choice.md. Everything is src/r14_headroom.py (data, arms, tests and
analysis), with seeds 10-14, training on the official train and val splits (6,667 images), and
the official test split (3,333 images) decoded and scored once.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8_headroom as h
import r14_headroom as a
from r9_train import stream

from paths import RESULTS, ROOT

SEEDS = (10, 11) if h.SMOKE else (10, 11, 12, 13, 14)
CKPT = ROOT / "ckpt" / ("r14_train_smoke" if h.SMOKE else "r14_train")
OUT = RESULTS / f"r14_test{'_smoke' if h.SMOKE else ''}.npz"


def train():
    import torch

    parts = [h.W / f"{k}.npz" for k in ("train", "val")]
    x = torch.from_numpy(stream(parts))
    y = torch.from_numpy(np.concatenate([np.load(f)["y"] for f in parts])).long().cuda()
    print(f"{len(x)} training images", flush=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for arm in a.ARMS:
            f = CKPT / f"{arm}_s{seed}.pt"
            if f.exists():
                continue
            # the same crops, flips, colours and order in every arm of a seed
            g2 = torch.Generator("cuda").manual_seed(1000 + seed)
            make = a.ds.batch if arm.startswith("ds_") else a.ta.batch
            h.fit(x, y, seed, lambda x, j, g, arm=arm, g2=g2, make=make: make(x, j, g, g2, arm), f)  # fmt: skip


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
        big, y = d["x"], d["y"]
    else:
        big, y, _ = a.read("test")
    res = a.score_all(nets, big, y, SEEDS, lambda m: print(m, flush=True))
    np.savez_compressed(OUT, y=y, arms=np.array(a.ARMS), **res)
    print(f"scored {len(y)} test images", flush=True)


def report():
    a.Analysis(dict(np.load(OUT))).report()


if __name__ == "__main__":
    {"train": train, "test": test, "report": report}[sys.argv[1]]()
