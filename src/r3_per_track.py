"""Per-track scores behind the R3 confirmation, small enough for git.

usage: python -I src/r3_per_track.py OUT.csv.gz

Reads results/r3_confirm_holdout.npz (embeddings, not in git) and the cached training
embeddings, refits the probes of src/r3_confirm.py and writes, for every track, encoder,
training arm, test tool and direction, the probability of the correct class and whether
the prediction was correct. Every uncalibrated contrast can be recomputed from it.
"""

import csv
import gzip
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r3_confirm import ARMS, DIRS, MODELS, TOOLS, log_softmax, probe  # noqa: E402

from paths import RESULTS  # noqa: E402

train = dict(np.load(RESULTS / "train_tool_matrix_fma_train.npz"))
test = np.load(RESULTS / "r3_confirm_holdout.npz")
y, n = test["labels"], len(test["labels"])
buf = io.StringIO()
w = csv.writer(buf, lineterminator="\n")
w.writerow("track genre encoder train_tool test_tool shift p_correct correct".split())
for m in MODELS:
    for arm in ARMS:
        classes, f = probe(train, m, arm, np.arange(len(train["labels"])))
        yi = np.searchsorted(classes, y)
        for tool in TOOLS:
            for d, cents in DIRS:
                z = f(test[f"{m}|{tool}|{d}"])
                p = np.exp(log_softmax(z)[np.arange(n), yi])
                for i in range(n):
                    w.writerow([test["ids"][i], y[i], m, arm, tool, cents,
                                f"{p[i]:.6g}", int(z[i].argmax() == yi[i])])  # fmt: skip
with open(sys.argv[1], "wb") as fo, gzip.GzipFile("", "wb", 9, fo, mtime=0) as g:
    g.write(buf.getvalue().encode())
