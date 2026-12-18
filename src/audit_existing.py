"""Re-check README claims from the result files already in results/ (no GPU, numpy only).

usage: python -I src/audit_existing.py [RESULTS_DIR]

1. NSynth real vs simulated pitch (truevar.jsonl): every pair is used in both directions,
   so the 'real' and 'orig' sets are the same recordings and their pooled accuracies are
   equal by construction. Reports accuracy per direction instead, and how many
   predictions change between orig and real.
2. Piano replication (replicate.txt): losses split by shift direction, the correlation of
   shift and loss, and the vocoder's loss at shifts under 2 cents.
3. FMA genre probe (timbre2.json): accuracy change from clean with 95% bootstrap intervals.
4. AI-music detection (aidetect.jsonl): detection rate at the 0.5 threshold, its change
   from clean with 95% bootstrap intervals, next to the AUC.
5. Beat This! retraining (bt_eval*.jsonl): beat F at 70 ms per condition, and which
   condition is best in each setting.
"""

import ast
import collections
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
B = 4000


def boot(d, n_items):
    idx = np.random.default_rng(0).integers(0, n_items, size=(B, n_items))
    return np.percentile(np.asarray(d, float)[idx].mean(1), [2.5, 97.5])


print("== 1. NSynth real vs simulated pitch (truevar.jsonl)")
rows = [json.loads(l) for l in open(f"{R}/truevar.jsonl")]
pairs = {(r["src"], r["tgt"]) for r in rows}
print(
    f"rows {len(rows)}; pairs whose reverse is also present {sum((b, a) in pairs for a, b in pairs)}/{len(pairs)}"
)
print(
    "src and tgt are the same multiset:",
    collections.Counter(r["src"] for r in rows)
    == collections.Counter(r["tgt"] for r in rows),
)
for m in ("panns", "ast"):
    flips = sum(r["real"]["pred"][m] != r["orig"]["pred"][m] for r in rows)
    print(f"{m}: predictions that differ between orig and real: {flips}/{len(rows)}")
    for d in (200, -200):
        sub = [r for r in rows if r["cents"] == d]
        acc = {
            v: np.mean([r[v]["pred"][m] == r["family"] for r in sub])
            for v in (
                "orig",
                "real",
                "librosa",
                "torchaudio",
                "signalsmith",
                "rubberband",
                "rbsmall",
                "resample",
            )
        }
        print(f"  {d:+d} cents: " + "  ".join(f"{k} {v:.3f}" for k, v in acc.items()))

print("\n== 2. Piano replication (replicate.txt), onset F1 change from clean")
rep = []
for l in open(f"{R}/replicate.txt"):
    mm = re.match(r"(maestro|studio) (\d+) (\d+) shift ([+-][\d.]+) (\{.*\})", l)
    if mm:
        rep.append((mm[1], float(mm[4]), ast.literal_eval(mm[5])))
for ds in ("maestro", "studio"):
    rs = [r for r in rep if r[0] == ds]
    c = np.array([r[1] for r in rs])
    print(f"{ds}: n {len(rs)}, {int((c > 0).sum())} up / {int((c < 0).sum())} down")
    for how in ("vocoder", "signalsmith", "resample"):
        d = np.array([r[2][how] - r[2]["clean"] for r in rs])
        print(
            f"  {how:11s} all {d.mean():+6.2f} | up {d[c > 0].mean():+6.2f} | down {d[c < 0].mean():+6.2f}"
            f" | corr(shift, change) {np.corrcoef(c, d)[0, 1]:+.2f} | worst {d.min():+6.2f}"
        )
    small = [
        (r[1], round(r[2]["vocoder"] - r[2]["clean"], 2)) for r in rs if abs(r[1]) < 2
    ]
    print(f"  vocoder at |shift| < 2 cents (shift, change): {small}")

print("\n== 3. FMA genre probe (timbre2.json), accuracy change in points [95% CI]")
rows = json.load(open(f"{R}/timbre2.json"))
for m in ("panns", "ast"):
    c0 = np.array([r[f"{m}|clean"]["correct"] for r in rows], float)
    print(f"{m}: n {len(rows)}, clean {c0.mean():.3f}")
    for kind, mags in (("pitch", (10, 50, 200)), ("tempo", (5, 10, 20))):
        for tool in ("vocoder", "signalsmith", "resample"):
            parts = []
            for g in mags:
                d = (
                    np.array(
                        [r[f"{m}|{kind}{g}_{tool}"]["correct"] for r in rows], float
                    )
                    - c0
                )
                lo, hi = boot(d, len(d))
                parts.append(
                    f"{g:>3}: {100 * d.mean():+5.1f} [{100 * lo:+5.1f},{100 * hi:+5.1f}]"
                )
            print(f"  {kind} {tool:11s} " + " | ".join(parts))

print("\n== 4. AI-music detection (aidetect.jsonl), Deezer detector, threshold 0.5")
rows = [json.loads(l) for l in open(f"{R}/aidetect.jsonl")]


def detected(c):
    return np.array([(1 - r[c]["fake"]["deezer"]) > 0.5 for r in rows], float)


def auc(c):
    f = np.array([1 - r[c]["fake"]["deezer"] for r in rows])
    g = np.array([1 - r[c]["real"]["deezer"] for r in rows])
    return float(
        (f[:, None] > g[None, :]).mean() + 0.5 * (f[:, None] == g[None, :]).mean()
    )


d0 = detected("clean")
print(f"n {len(rows)}, clean detection {d0.mean():.2f}, AUC {auc('clean'):.3f}")
for size in ("pitch10", "pitch200", "tempo5"):
    for tool in (
        "librosa",
        "torchaudio",
        "signalsmith",
        "rubberband",
        "rbsmall",
        "resample",
    ):
        c = f"{size}_{tool}"
        d = detected(c) - d0
        lo, hi = boot(d, len(d))
        print(
            f"  {c:22s} detection {detected(c).mean():.2f}  change {d.mean():+.2f} [{lo:+.2f},{hi:+.2f}]  AUC {auc(c):.3f}"
        )

print("\n== 5. Beat This! retraining (bt_eval*.jsonl), beat F at 70 ms")
for f in ("bt_eval", "bt_eval_val", "bt_eval_big", "bt_eval_big_val"):
    g = collections.defaultdict(list)
    for l in open(f"{R}/{f}.jsonl"):
        r = json.loads(l)
        g[r["name"].split("_s")[0]].append(r["beat_f70"])
    means = {k: float(np.mean(v)) for k, v in g.items()}
    best = max(means, key=means.get)
    print(
        f"  {f:16s} "
        + "  ".join(f"{k} {v:.4f} (n {len(g[k])})" for k, v in means.items())
        + f"  | best: {best} | fixed - asis {means['fixed'] - means['asis']:+.4f}"
    )
