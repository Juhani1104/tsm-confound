"""Kong vs Edwards under every tool: how much of the augmented model's advantage depends on
the tool that makes the test shift.

usage: python -I src/analyze_models_piano.py [RESULTS_DIR] [--smoke]

Reads every results/zero_control_piano*.jsonl (not the _notes files; _smoke files only with
--smoke), groups rows by model (the 'model' field, or kong for the first run, which has
none), and merges a model's files by (dataset, piece). For each dataset, tool and shift
present for both models it prints, in onset-F1 points with 95% bootstrap intervals over
pieces: Kong's change from its clean score, Edwards's change, and Edwards's advantage
(its change minus Kong's). 'one' and 'mag' average the two directions of +-1 cent and
+-|c|. The last block is the comparison the experiment is about: Edwards's advantage
under each tool minus its advantage under resample (no time-scale modification).
Needs only numpy.
"""

import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
R = args[0] if args else os.path.join(ROOT, "results")
SMOKE = "--smoke" in sys.argv
TOOLS = ("librosa", "torchaudio", "signalsmith", "rubberband", "rbsmall", "resample")
B = 4000

rows = {}
for f in sorted(glob.glob(os.path.join(R, "zero_control_piano*.jsonl"))):
    if f.endswith("_notes.jsonl") or (("_smoke" in f) != SMOKE):
        continue
    for r in map(json.loads, open(f)):
        m = r.get("model", "kong")
        rows.setdefault(m, {}).setdefault((r["dataset"], r["piece"]), {}).update(r)
    print("read", f)
if not {"kong", "edwards"} <= set(rows):
    sys.exit(f"need rows for both models, have {sorted(rows)}")


def ci(d):
    d = np.asarray(d, float)
    idx = np.random.default_rng(0).integers(0, len(d), size=(B, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return f"{d.mean():+6.2f} [{lo:+6.2f},{hi:+6.2f}]"


def change(r, tool, shift):
    """Change from clean for one tool and shift; 'one'/'mag' average both directions."""
    keys = {"one": ("one_up", "one_down"), "mag": ("up", "down")}.get(shift, (shift,))
    if not all(f"{tool}|{k}" in r for k in keys):
        return None
    return np.mean([r[f"{tool}|{k}"] for k in keys]) - r["clean"]


for ds in ("maestro", "studio"):
    keys = sorted(set(rows["kong"]) & set(rows["edwards"]))
    keys = [k for k in keys if k[0] == ds]
    if not keys:
        continue
    K = [rows["kong"][k] for k in keys]
    E = [rows["edwards"][k] for k in keys]
    print(
        f"\n== {ds}: {len(keys)} pieces; clean F1 Kong {np.mean([r['clean'] for r in K]):.2f}, "
        f"Edwards {np.mean([r['clean'] for r in E]):.2f}"
    )
    print(
        f"{'tool':12s} {'shift':9s} {'Kong change':>24s} {'Edwards change':>24s} {'Edwards advantage':>24s}"
    )
    adv = {}
    for shift in ("one", "mag", "one_up", "one_down", "up", "down"):
        for tl in TOOLS:
            dk = [change(r, tl, shift) for r in K]
            de = [change(r, tl, shift) for r in E]
            if any(v is None for v in dk + de):
                continue
            a = np.subtract(de, dk)
            adv[(tl, shift)] = a
            print(f"{tl:12s} {shift:9s} {ci(dk):>24s} {ci(de):>24s} {ci(a):>24s}")
    print(
        f"\n{ds}: Edwards's advantage under each tool minus its advantage under resample"
    )
    for shift in ("one", "mag"):
        if ("resample", shift) not in adv:
            continue
        for tl in TOOLS:
            if tl != "resample" and (tl, shift) in adv:
                print(
                    f"  {shift:4s} {tl:12s} {ci(adv[(tl, shift)] - adv[('resample', shift)])}"
                )
