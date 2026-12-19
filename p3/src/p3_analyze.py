"""Summarise the per-image rows of src/p3_run.py across images.

usage: python src/p3_analyze.py [--smoke] > results/summary_p3.txt

Writes results/summary_{blur,jpeg,noise}[_smoke].csv: for every comparison and
strength, the number of images, the share of images that are identical, and for each
metric the mean, std, min, 5th, 25th, 50th, 75th, 95th percentile and max across
images (PSNR over the images that are not identical). For a pair of variants it adds
rel_rmse: the pair's RMSE divided by the mean of the two variants' own RMSE against the
input, per image; a value near 1 means the two outputs differ from each other about as
much as either differs from the unperturbed image.

Prints the tables the report quotes: median (5th to 95th percentile) across images.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p3_common import METRICS, RESULTS  # noqa: E402

TAG = "_smoke" if "--smoke" in sys.argv else ""
QS = (0.05, 0.25, 0.5, 0.75, 0.95)


def describe(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return dict.fromkeys(
            ("mean", "std", "min", "p5", "p25", "p50", "p75", "p95", "max"), np.nan
        )
    q = np.quantile(v, QS)
    return dict(mean=v.mean(), std=v.std(), min=v.min(), p5=q[0], p25=q[1], p50=q[2],
                p75=q[3], p95=q[4], max=v.max())  # fmt: skip


def summarise(pert):
    df = pd.read_csv(RESULTS / f"{pert}{TAG}.csv.gz", dtype={"strength": str})
    own = df[df.b == "input"].set_index(["strength", "a", "idx"]).rmse
    pair = df[df.b != "input"].copy()
    key_a = pd.MultiIndex.from_frame(pair[["strength", "a", "idx"]])
    key_b = pd.MultiIndex.from_frame(
        pair[["strength", "b", "idx"]].rename(columns={"b": "a"})
    )
    ra, rb = own.reindex(key_a).to_numpy(), own.reindex(key_b).to_numpy()
    with np.errstate(all="ignore"):
        df.loc[pair.index, "rel_rmse"] = pair.rmse.to_numpy() / ((ra + rb) / 2)
    out = []
    for (setting, strength, a, b), g in df.groupby(
        ["setting", "strength", "a", "b"], sort=False
    ):
        row = dict(perturbation=pert, setting=setting, strength=strength, a=a, b=b, n=len(g),
                   identical_pct=100 * float((g.changed_pct == 0).mean()))  # fmt: skip
        for m in (*METRICS, "rel_rmse"):
            if m in g:
                row.update({f"{m}_{k}": v for k, v in describe(g[m]).items()})
        out.append(row)
    s = pd.DataFrame(out)
    s.to_csv(RESULTS / f"summary_{pert}{TAG}.csv", index=False, float_format="%.5g")
    return s


def cell(r, m):
    if r is None:
        return "-"
    if m == "psnr" and r.identical_pct == 100:
        return "inf"
    v = [0.0 if abs(r[m + k]) < 1e-9 else r[m + k] for k in ("_p50", "_p5", "_p95")]
    return f"{v[0]:.3g} ({v[1]:.3g}-{v[2]:.3g})"


def table(s, title, comps, strengths, m, width=22):
    print(f"\n{title}\n{m}: median (5th-95th percentile) across images")
    print(f"{'a vs b':30s}" + "".join(f"{str(x):>{width}s}" for x in strengths))
    for a, b in comps:
        line = f"{a + ' vs ' + b:30s}"
        for st in strengths:
            r = s[(s.a == a) & (s.b == b) & (s.strength == str(st))]
            line += f"{cell(r.iloc[0] if len(r) else None, m):>{width}s}"
        print(line)


def ident(s, title, comps, strengths):
    print(f"\n{title}\nidentical_pct: share of images with no differing value")
    print(f"{'a vs b':30s}" + "".join(f"{str(x):>9s}" for x in strengths))
    for a, b in comps:
        line = f"{a + ' vs ' + b:30s}"
        for st in strengths:
            r = s[(s.a == a) & (s.b == b) & (s.strength == str(st))]
            line += f"{r.iloc[0].identical_pct:9.1f}" if len(r) else f"{'-':>9s}"
        print(line)


cfg = json.load(open(RESULTS.parent / "config.json"))
checks = json.load(open(RESULTS / f"checks{TAG}.json"))

# ---------------------------------------------------------------- blur
s = summarise("blur")
sig = cfg["blur_sigma"]
print(
    f"P3 summary{' (smoke)' if TAG else ''}: {int(s.n.max())} CIFAR-10 training images, 0..255 scale"
)
print("\n==================== Gaussian blur ====================")
vs_in = [(v, "input") for v in ("pil", "cv2", "skimage", "skimage_ch", "skimage_ch_f", "ref",
                                "skimage_h", "cv2_h", "cv2_h_f32", "cv2_rep")]  # fmt: skip
nat = [("pil", "cv2"), ("pil", "skimage"), ("cv2", "skimage")]
nat1 = [("pil", "skimage_ch"), ("cv2", "skimage_ch"), ("skimage", "skimage_ch"),
        ("skimage_ch", "skimage_ch_f")]  # fmt: skip
har = [("ref", "skimage_h"), ("ref", "cv2_h"), ("ref", "cv2_h_f32"), ("skimage_h", "cv2_h"),
       ("cv2_h", "cv2_h_f32"), ("pil", "ref"), ("pil", "cv2_h"), ("cv2", "cv2_rep"),
       ("cv2_rep", "cv2_h"), ("cv2", "ref")]  # fmt: skip
for m in ("mae", "maxabs", "changed_pct"):
    table(s, "blur: each variant against the input", vs_in, sig, m)
ident(s, "blur: each variant against the input", vs_in, sig)
for m in ("mae", "maxabs", "changed_pct", "rel_rmse"):
    table(
        s,
        "blur A: native defaults against each other (scikit-image blurs the colour axis too)",
        nat,
        sig,
        m,
    )
    table(
        s,
        "blur A1: scikit-image with channel_axis=-1, against the native calls",
        nat1,
        sig,
        m,
    )
    table(
        s,
        "blur B: harmonized (replicated edges, 4-sigma support, rounded once)",
        har,
        sig,
        m,
    )
ident(s, "blur A: native default pairs", nat, sig)
ident(s, "blur A1: pairs with scikit-image channel_axis=-1", nat1, sig)
ident(s, "blur B: harmonized pairs", har, sig)
print("\nblur: kernel sizes and code-path checks")
for k, v in checks["blur"].items():
    if k != "kernels":
        print(f"  {k}: {v}")
for sg, v in checks["blur"]["kernels"].items():
    print(f"  sigma {sg}: " + ", ".join(f"{a}={b}" for a, b in v.items()))

# ---------------------------------------------------------------- jpeg
s = summarise("jpeg")
qs = ["default", *cfg["jpeg_quality"]]
print("\n==================== JPEG ====================")
vs_in = [(v, "input") for v in ("pil", "cv2", "skimage", "cv2_rgbin", "pil_420", "cv2_420",
                                "pil_444", "cv2_444", "pilenc_cv2dec", "cv2enc_pildec")]  # fmt: skip
prs = [("pil", "cv2"), ("pil", "skimage"), ("cv2", "skimage"), ("cv2", "cv2_rgbin"),
       ("pil", "pil_420"), ("cv2", "cv2_420"), ("pil_420", "cv2_420"), ("pil_444", "cv2_444"),
       ("pil", "pil_444"), ("pil", "pilenc_cv2dec"), ("cv2", "cv2enc_pildec"),
       ("pil", "cv2enc_pildec"), ("cv2", "pilenc_cv2dec")]  # fmt: skip
for m in ("mae", "maxabs", "psnr", "changed_pct"):
    table(s, "jpeg: each variant against the input", vs_in, qs, m)
for m in ("mae", "maxabs", "rel_rmse"):
    table(s, "jpeg: pairs (A: pil/cv2/skimage; A1: cv2_rgbin; B: the rest)", prs, qs, m)
ident(s, "jpeg: pairs", prs, qs)
base = s[s.strength.isin(["identity", "png"])]
print("\njpeg: baselines (identical_pct against the input)")
for r in base.itertuples():
    print(f"  {r.strength:9s} {r.a:9s} {r.identical_pct:.1f}")
print("\njpeg: what the encoders wrote (first image for tables; all images for bytes)")
for q, v in checks["jpeg"].items():
    print(f"  quality {q}:")
    for k, x in v.items():
        print(f"    {k}: {x}")

# ---------------------------------------------------------------- noise
s = summarise("noise")
ns, seeds = cfg["noise_sigma"], cfg["noise_seeds"]
print("\n==================== Gaussian noise ====================")
st0 = [f"{x}|seed{seeds[0]}" for x in ns]
vs_in = [(v, "input") for v in ("pil", "cv2", "cv2_u8noise", "skimage", "skimage_f",
                                "skimage_varmisuse", "ref", "np_trunc", "skimage_same",
                                "cv2_same", "pil_chops", "pil_f2l")]  # fmt: skip
for m in ("mae", "rmse", "changed_pct"):
    table(
        s, f"noise: each variant against the input (seed {seeds[0]})", vs_in, st0, m, 24
    )
ident(s, f"noise: each variant against the input (seed {seeds[0]})", vs_in, st0)
same = ["ref", "np_trunc", "skimage_same", "cv2_same", "pil_chops", "pil_f2l"]
prs = [(a, b) for i, a in enumerate(same) for b in same[i + 1 :]] + [("skimage", "ref")]
for m in ("mae", "maxabs", "changed_pct", "rel_rmse"):
    table(s, f"noise B: same realization (seed {seeds[0]})", prs, st0, m, 24)
ident(s, f"noise B: same realization (seed {seeds[0]})", prs, st0)
diff = [("pil", "cv2"), ("pil", "skimage"), ("cv2", "skimage")]
table(s, f"noise A/AR: different libraries, each with its own RNG (seed {seeds[0]}): not an implementation difference",
      diff, st0, "mae", 24)  # fmt: skip
table(s, "noise A/AR: the same library, seed 1 against seed 0: what randomness alone does",
      [(f"{v}@seed1", f"{v}@seed0") for v in ("pil", "cv2", "skimage")], [f"{x}|seeds" for x in ns], "mae", 24)  # fmt: skip

pooled = pd.DataFrame(json.load(open(RESULTS / f"noise_pooled{TAG}.json")))
print(
    "\nnoise: realized noise out - input over all values that cannot clip (4 sigma from 0 and 255), both seeds pooled"
)
print(
    "ideal = round(N(0, s255^2)) to the nearest integer: its std and the share of non-zero values"
)
print(f"{'variant':18s}{'sigma':>7s}{'s255':>8s}{'n':>9s}{'mean':>9s}{'std':>9s}{'ideal_std':>10s}{'nonzero%':>9s}{'ideal%':>8s}"
      f"{'skew':>8s}{'ex.kurt':>8s}{'r(R,G)':>8s}{'r(lag1)':>8s}")  # fmt: skip
ideal_rows = []
for (variant, sigma), g in pooled.groupby(["variant", "sigma"], sort=False):
    s255 = 255 * sigma
    k = np.arange(-2000, 2001)
    if s255 > 0:
        p = norm.cdf((k + 0.5) / s255) - norm.cdf((k - 0.5) / s255)
        istd, inz = float(np.sqrt((p * k * k).sum())), float(100 * (1 - p[2000]))
    else:
        istd, inz = 0.0, 0.0
    w = g.n.to_numpy()
    if w.sum() == 0:
        continue

    def avg(c, g=g, w=w):
        if c not in g or g[c].isna().all():
            return np.nan
        return float(np.nansum(g[c] * w) / w[g[c].notna()].sum())

    # pooled std from the per-seed means and variances
    mean = avg("mean")
    std = float(
        np.sqrt(np.nansum(w * (g["std"] ** 2 + (g["mean"] - mean) ** 2)) / w.sum())
    )
    r = dict(variant=variant, sigma=sigma, s255=s255, n=int(w.sum()), mean=mean, std=std, ideal_std=istd,
             nonzero_pct=avg("nonzero_pct"), ideal_nonzero_pct=inz, skew=avg("skew"),
             excess_kurtosis=avg("excess_kurtosis"), corr_R_G=avg("corr_R_G"), corr_lag1_x=avg("corr_lag1_x"))  # fmt: skip
    ideal_rows.append(r)
    print(f"{variant:18s}{sigma:7g}{s255:8.3f}{r['n']:9d}{mean:9.4f}{std:9.4f}{istd:10.4f}{r['nonzero_pct']:9.3f}{inz:8.3f}"
          f"{r['skew']:8.3f}{r['excess_kurtosis']:8.3f}{r['corr_R_G']:8.4f}{r['corr_lag1_x']:8.4f}")  # fmt: skip
pd.DataFrame(ideal_rows).to_csv(
    RESULTS / f"summary_noise_stats{TAG}.csv", index=False, float_format="%.6g"
)

st = pd.read_csv(RESULTS / f"noise_stats{TAG}.csv.gz")
print(
    "\nnoise: per-image mean and std of out - input (images with at least 500 unclipped values), across images"
)
print(
    f"{'variant':18s}{'sigma':>7s}{'images':>8s}   e_mean median (p5-p95)        e_std median (p5-p95)"
)
for (variant, sigma), g in st[st.n_valid >= 500].groupby(
    ["variant", "sigma"], sort=False
):
    a, b = describe(g.e_mean), describe(g.e_std)
    print(f"{variant:18s}{sigma:7g}{g.idx.nunique():8d}   {a['p50']:+.4f} ({a['p5']:+.4f} to {a['p95']:+.4f})"
          f"     {b['p50']:.4f} ({b['p5']:.4f}-{b['p95']:.4f})")  # fmt: skip
print("\nnoise: checks")
for k, v in checks["noise"].items():
    print(f"  {k}: {v}")
