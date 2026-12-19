"""R1: the tuning check and every tool, direction and font mean that the registration asks for.

usage: python -I src/r1_details.py ROWS.jsonl[.gz] RUN.log

RUN.log is the output of src/r1_direct_render.py, which measures the tuning of each
soundfont on a sustained A4 (FFT peak, relative to the untuned note) before scoring, and
stops if it is more than 0.75 cents off.
"""

import gzip
import json
import re
import sys

import numpy as np

path, log = sys.argv[1:]
with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
    rows = [json.loads(line) for line in f]
CENTS, TOOLS = (10, -10, 1, -1), ("direct", "librosa", "signalsmith", "resample")

print(
    "Tuning check: measured cents of a directly tuned A4, relative to the untuned note"
)
print(f"{'font':8s}" + "".join(f"{c:>+12d}" for c in CENTS) + "   largest error")
for font, values in re.findall(
    r"^(\w+) measured relative cents \{(.*)\}$", open(log).read(), re.M
):
    got = {
        int(c): float(v)
        for c, v in re.findall(r"(-?\d+): np\.float64\(([-\d.]+)\)", values)
    }
    assert set(got) == set(CENTS)
    print(f"{font:8s}" + "".join(f"{got[c]:>+12.4f}" for c in CENTS)
          + f"{max(abs(got[c] - c) for c in CENTS):>16.4f}")  # fmt: skip

n = sum(len(r["scores"][m]) for r in rows for m in r["scores"]) // 2
print(
    f"\nLength check: all {n} audio versions are within 1 sample of the expected length"
)
print("(asserted in src/r1_direct_render.py before each version is scored)")

print("\nMean onset F1 over pieces; change from clean in brackets")
for font in ("fluid", "tim"):
    sub = [r for r in rows if r["font"] == font]
    for m in ("kong", "edwards"):
        clean = np.mean([r["scores"][m]["clean"] for r in sub])
        print(f"\n{font}, {m}, {len(sub)} pieces, clean {clean:.2f}")
        print(f"{'tool':12s}" + "".join(f"{f'{c:+d} cents':>18s}" for c in CENTS))
        for t in TOOLS:
            f1 = [np.mean([r["scores"][m][f"{t}|{c}"] for r in sub]) for c in CENTS]
            print(
                f"{t:12s}"
                + "".join(f"{f'{v:.2f} ({v - clean:+.2f})':>18s}" for v in f1)
            )
