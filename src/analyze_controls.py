"""Summarise the identity and direction controls (zero_control_piano.py, zero_control_fma.py).

usage: python -I src/analyze_controls.py [RESULTS_DIR]

Piano: per dataset and tool, the mean change in onset F1 from clean at 0 cents, at +|c|
and at -|c|, the paired difference up - down, each with a 95% bootstrap interval over
pieces, and the median SNR of the 0-cent output against the input.
FMA: per model and tool, the change in genre accuracy from clean at 0, +10 and -10 cents,
with 95% bootstrap intervals over tracks, and the median 0-cent SNR.
A file that does not exist yet is skipped. Needs only numpy.
"""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
TOOLS = ("librosa", "torchaudio", "signalsmith", "rubberband", "rbsmall", "resample")
B = 4000


def ci(d, scale=1.0):
    """'mean [lo, hi]' of d with a 95% percentile bootstrap interval, times scale."""
    d = np.asarray(d, float)
    idx = np.random.default_rng(0).integers(0, len(d), size=(B, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return f"{scale * d.mean():+6.2f} [{scale * lo:+6.2f},{scale * hi:+6.2f}]"


def piano(path):
    rows = [json.loads(l) for l in open(path)]
    print(f"\n== piano ({path}), onset F1 change from clean in points")
    for ds in ("maestro", "studio"):
        rs = [r for r in rows if r["dataset"] == ds]
        if not rs:
            continue
        clean = np.array([r["clean"] for r in rs])
        print(
            f"\n{ds}: n {len(rs)}  clean {clean.mean():.2f}  mean |c| {np.mean([r['mag'] for r in rs]):.1f} cents"
        )
        print(
            f"{'tool':12s} {'0 cents':>24s} {'+|c|':>24s} {'-|c|':>24s} {'up - down':>24s}  0-cent SNR dB"
        )
        for tl in TOOLS:
            z, u, d = (
                np.array([r[f"{tl}|{k}"] for r in rs]) for k in ("zero", "up", "down")
            )
            snr = np.median([r[f"{tl}|identity"]["snr_db"] for r in rs])
            print(
                f"{tl:12s} {ci(z - clean):>24s} {ci(u - clean):>24s} {ci(d - clean):>24s} {ci(u - d):>24s}  {snr:8.1f}"
            )


def fma(path):
    rows = [json.loads(l) for l in open(path)]
    print(
        f"\n== FMA genre probe ({path}), accuracy change from clean in points, n {len(rows)}"
    )
    for m in ("panns", "ast"):
        c0 = np.array([r[f"{m}|clean"]["correct"] for r in rows], float)
        print(f"\n{m}: clean {c0.mean():.3f}")
        print(f"{'tool':12s} {'0 cents':>24s} {'+10':>24s} {'-10':>24s}  0-cent SNR dB")
        for tl in TOOLS:
            parts = []
            for k in ("zero", "up", "down"):
                c = np.array([r[f"{m}|{tl}|{k}"]["correct"] for r in rows], float)
                parts.append(ci(c - c0, 100))
            snr = np.median([r[f"{tl}|identity_snr_db"] for r in rows])
            print(f"{tl:12s} " + " ".join(f"{p:>24s}" for p in parts) + f"  {snr:8.1f}")


for name, fn in (
    ("zero_control_piano.jsonl", piano),
    ("zero_control_fma.jsonl", fma),
    ("zero_control_piano_smoke.jsonl", piano),
    ("zero_control_fma_smoke.jsonl", fma),
):
    p = os.path.join(R, name)
    if os.path.exists(p):
        fn(p)
    elif "smoke" not in name:
        print(f"\n(no {p} yet)")
