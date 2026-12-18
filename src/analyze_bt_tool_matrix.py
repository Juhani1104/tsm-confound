"""Analysis of P1, exactly as pre-registered in src/bt_tool_matrix.py.

usage: python -I src/analyze_bt_tool_matrix.py [results/bt_tool_matrix.jsonl]

With SMOKE=1 (or a *_smoke file) only the pipeline is checked: counts, missing values and
clean F per model. No contrast is printed, so the smoke run cannot inform the main run.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
PATH = (
    sys.argv[1]
    if len(sys.argv) > 1
    else f"{RESULTS}/bt_tool_matrix{'_smoke' if SMOKE else ''}.jsonl"
)
SMOKE = SMOKE or PATH.endswith("_smoke.jsonl")
CONDS = ("asis", "fixed", "notempo", "spectempo")
B, BOOT_SEED = 10_000, 0

rows = [json.loads(line) for line in open(PATH)]
models = sorted(rows[0]["f"]["clean"])
keys = list(rows[0]["f"])
F = {
    k: np.array([[r["f"][k][m] for m in models] for r in rows]) for k in keys
}  # track x model
print(f"{PATH}\ntracks {len(rows)}, models {len(models)}: {' '.join(models)}")

if SMOKE:
    bad = sum(int(~np.isfinite(v).all()) for v in F.values())
    print(f"versions {len(keys)}, versions with non-finite F {bad}")
    for j, m in enumerate(models):
        print(f"  {m:24s} clean F {F['clean'][:, j].mean():.3f}")
    sys.exit()


def cols(cond, seed=None):
    return [j for j, m in enumerate(models)
            if m.split("_s")[0] == cond and (seed is None or m.split("_s")[1].split("_")[0] == str(seed))]  # fmt: skip


def loss(cond, kind, tool, seed=None):
    """L(c, T, i): clean minus shifted F, both directions and the condition's seeds averaged."""
    j = cols(cond, seed)
    assert j, (cond, seed)
    shifted = (F[f"{kind}_{tool}_up"][:, j] + F[f"{kind}_{tool}_down"][:, j]) / 2
    return (F["clean"][:, j] - shifted).mean(1)


def gain(cond, kind, tool, seed=None):
    """G_c(T, i) = L(notempo, T, i) - L(c, T, i)."""
    return loss("notempo", kind, tool, seed) - loss(cond, kind, tool, seed)


rng = np.random.default_rng(BOOT_SEED)
IDX = rng.integers(
    0, len(rows), size=(B, len(rows))
)  # one resampling plan for every statistic


def summary(v):
    """Mean in F points (x100), 95% percentile interval, one-sided bootstrap p for > 0."""
    m = v[IDX].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return 100 * v.mean(), 100 * lo, 100 * hi, float((m <= 0).mean())


def show(label, v):
    mu, lo, hi, p = summary(v)
    print(f"  {label:58s} {mu:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]  p(<=0) {p:.4f}")
    return lo, p


print(
    "\n== PRIMARY: G_asis(rbsmall) - G_asis(resample), F points; passes if the interval is above 0 and all 3 seeds are positive"
)
lo, _ = show(
    "G_asis(rbsmall) - G_asis(resample)",
    gain("asis", "tempo", "rbsmall") - gain("asis", "tempo", "resample"),
)
per_seed = [
    100
    * (
        gain("asis", "tempo", "rbsmall", s) - gain("asis", "tempo", "resample", s)
    ).mean()
    for s in (0, 1, 2)
]
print("  per seed: " + " ".join(f"{v:+.2f}" for v in per_seed))
print(f"  -> {'PASS' if lo > 0 and min(per_seed) > 0 else 'FAIL'}")

print("\n== SECONDARY (one-sided, Holm over two, alpha 0.05)")
sec = {
    "S1 G_fixed(rbsmall) - G_fixed(resample)": gain("fixed", "tempo", "rbsmall")
    - gain("fixed", "tempo", "resample"),
    "S2 [L_spec(rb)-L_spec(res)] - [L_asis(rb)-L_asis(res)]": (
        loss("spectempo", "tempo", "rbsmall") - loss("spectempo", "tempo", "resample")
    )
    - (loss("asis", "tempo", "rbsmall") - loss("asis", "tempo", "resample")),
}
ps = {k: show(k, v)[1] for k, v in sec.items()}
order = sorted(ps, key=ps.get)
reject = True
for i, k in enumerate(order):
    thr = 0.05 / (len(order) - i)
    reject = reject and ps[k] <= thr
    print(
        f"  Holm: {k[:2]} p {ps[k]:.4f} vs {thr:.3f} -> {'reject H0' if reject else 'not rejected'}"
    )

print("\n== EXPLORATORY")
print(" primary contrast with other tempo tools in place of rbsmall:")
for t in ("rubberband", "librosa", "torchaudio", "signalsmith"):
    show(
        f"G_asis({t}) - G_asis(resample)",
        gain("asis", "tempo", t) - gain("asis", "tempo", "resample"),
    )
print(" gains per condition and tempo tool (G_c(T) = L(notempo,T) - L(c,T)):")
for c in ("asis", "fixed", "spectempo"):
    for t in (
        "rbsmall",
        "rubberband",
        "librosa",
        "torchaudio",
        "signalsmith",
        "resample",
    ):
        show(f"G_{c}({t})", gain(c, "tempo", t))
print(" asis vs fixed (L(fixed) - L(asis)) per tempo tool:")
for t in ("rbsmall", "rubberband", "librosa", "signalsmith", "resample"):
    show(
        f"L_fixed({t}) - L_asis({t})",
        loss("fixed", "tempo", t) - loss("asis", "tempo", t),
    )
print(
    " pitch negative control (same pitch augmentation in every condition; expected near 0):"
)
for c in ("asis", "fixed", "spectempo"):
    show(
        f"G_{c}(pbpitch) - G_{c}(resample) [pitch]",
        gain(c, "pitch", "pbpitch") - gain(c, "pitch", "resample"),
    )
print(" primary contrast per seed (seed s of asis against seed s of notempo):")
for s in (0, 1, 2):
    show(
        f"seed {s}",
        gain("asis", "tempo", "rbsmall", s) - gain("asis", "tempo", "resample", s),
    )
print(" losses L(c, T) per condition (clean minus shifted):")
for c in CONDS:
    for t in ("rbsmall", "librosa", "signalsmith", "resample"):
        show(f"L_{c}({t})", loss(c, "tempo", t))
print(" clean F per condition (mean over seeds):")
for c in CONDS:
    print(f"  {c:10s} {100 * F['clean'][:, cols(c)].mean():.2f}")
