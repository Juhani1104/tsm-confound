"""Pre-commit audit of P3: checks that do not depend on src/p3_analyze.py.

usage: python src/p3_audit.py > results/audit.txt

 A  Pillow's blur path, rewritten here from BoxBlur.c in integer arithmetic, against
    Pillow's own output on every image (is the sigma 0.2 change really that code path?)
 B  OpenCV and scipy at sigma 0.2: impulse responses and kernel taps
 C  Pillow effect_noise taken apart: the libc rand() stream replayed in Python, with
    the fraction dropped and with rounding; then the adding step on its own
 D  the sample: class counts, duplicates, seed, and that no test batch is on disk
 E  numbers quoted in the reports, recomputed from the per-image rows with pandas only
"""

import ctypes
import json
import math
import os
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageChops
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_perturb as P  # noqa: E402
from p3_common import BATCHES, CONFIG, INDEX, RESULTS, load_sample, load_train  # noqa: E402

f32 = np.float32
x, idx = load_sample()


# ---------------------------------------------------------------- A: Pillow blur
def pil_box_radius(sigma, passes=3):
    """_gaussian_blur_radius (BoxBlur.c L305-320) in C float arithmetic."""
    radius = f32(sigma)
    sigma2 = f32(radius * radius / f32(passes))
    big_l = f32(math.sqrt(12.0 * float(sigma2) + 1.0))
    small_l = f32(math.floor((float(big_l) - 1.0) / 2.0))
    a = f32(f32(2 * small_l + 1) * f32(small_l * (small_l + 1) - 3 * sigma2))
    a = f32(a / f32(6 * (sigma2 - (small_l + 1) * (small_l + 1))))
    return f32(small_l + a)


def pil_box_pass(rows, float_radius):
    """ImagingHorizontalBoxBlur for integer radius 0 (BoxBlur.c L5-100, L168-229).

    rows: int64 array (..., width). ww and fw as on L175-176; SAVE as on L31-35.
    """
    radius = int(float_radius)
    assert radius == 0, "this rewrite covers the radius-0 case only"
    ww = int(f32(1 << 24) / f32(float_radius * f32(2) + f32(1)))
    fw = ((1 << 24) - (radius * 2 + 1) * ww) // 2
    left = np.concatenate([rows[..., :1], rows[..., :-1]], -1)
    right = np.concatenate([rows[..., 1:], rows[..., -1:]], -1)
    return (rows * ww + (left + right) * fw + (1 << 23)) >> 24, ww, fw


def pil_blur_rewrite(stack, sigma):
    r = pil_box_radius(sigma)
    y = stack.astype(np.int64).transpose(0, 1, 3, 2)  # (n, row, channel, x)
    for _ in range(3):
        y, ww, fw = pil_box_pass(y, r)
    y = y.transpose(0, 1, 3, 2).transpose(0, 2, 3, 1)  # back, then (n, x, channel, row)
    for _ in range(3):
        y, ww, fw = pil_box_pass(y, r)
    return y.transpose(0, 3, 1, 2).astype(np.uint8), float(r), ww, fw


print("A. Pillow GaussianBlur, rewritten from BoxBlur.c, against Pillow itself")
for sigma in (0.01, 0.05, 0.1, 0.2):
    mine, r, ww, fw = pil_blur_rewrite(x, sigma)
    real = P.blur_pil(x, sigma)
    print(f"  sigma {sigma}: box radius {r:.6g}, integer part {int(r)}, ww {ww} ({ww / 2**24:.6f}), "
          f"fw {fw} ({fw / 2**24:.6f}); rewrite equals Pillow on {int((mine == real).all((1, 2, 3)).sum())}"
          f"/{len(x)} images; values changed vs input {100 * (real != x).mean():.3f}%")  # fmt: skip
imp = np.zeros((1, 32, 32, 3), np.uint8)
imp[0, 16, 16] = 255
print("  Pillow impulse response at sigma 0.2, 3x3 around the impulse (channel 0):")
print("   ", P.blur_pil(imp, 0.2)[0, 15:18, 15:18, 0].tolist())
d = np.abs(P.blur_pil(x, 0.2).astype(int) - x)
gx = np.abs(np.diff(x.astype(int), axis=2)).max()
print(f"  sigma 0.2 on the sample: largest change {d.max()}, share of values changed {100 * (d > 0).mean():.3f}%, "
      f"largest neighbour step in the input {gx}")  # fmt: skip
nb = np.zeros(x.shape, int)
xi = x.astype(int)
nb[:, 1:] = np.maximum(nb[:, 1:], np.abs(xi[:, 1:] - xi[:, :-1]))
nb[:, :-1] = np.maximum(nb[:, :-1], np.abs(xi[:, :-1] - xi[:, 1:]))
nb[:, :, 1:] = np.maximum(nb[:, :, 1:], np.abs(xi[:, :, 1:] - xi[:, :, :-1]))
nb[:, :, :-1] = np.maximum(nb[:, :, :-1], np.abs(xi[:, :, :-1] - xi[:, :, 1:]))
print(f"  smallest neighbour difference among changed values {nb[d > 0].min()}; "
      f"share changed where the largest neighbour difference is below 20: {100 * (d[nb < 20] > 0).mean():.4f}%, "
      f"at 40 or more: {100 * (d[nb >= 40] > 0).mean():.2f}%")  # fmt: skip

# ---------------------------------------------------------------- B: the others
print("\nB. OpenCV and scipy at sigma 0.2")
k = cv2.getGaussianKernel(3, 0.2)
print(
    "  OpenCV: ksize", int(np.rint(0.2 * 6 + 1)) | 1, "float kernel", k.ravel().tolist()
)
print(
    "  OpenCV kernel x 256 (8 fractional bits):",
    (k.ravel() * 256).tolist(),
    "-> rounds to [0, 256, 0]",
)
print(
    "  OpenCV uint8 impulse response 3x3:",
    cv2.GaussianBlur(imp[0], (0, 0), 0.2)[15:18, 15:18, 0].tolist(),
)
print(
    "  OpenCV float32 impulse response row:",
    cv2.GaussianBlur(imp[0].astype(f32), (0, 0), 0.2)[16, 15:18, 0].tolist(),
)
print(
    "  OpenCV uint8 output equals input on all images:",
    bool((P.blur_cv2(x, 0.2) == x).all()),
)
s = ndimage.gaussian_filter(imp[0, :, :, 0].astype(float), 0.2, mode="nearest")
print(
    "  scipy radius",
    int(4.0 * 0.2 + 0.5),
    "impulse response row:",
    s[16, 15:18].tolist(),
)
print("  scikit-image (channel_axis=-1), rounded, equals input on all images:",
      bool((P.to_u8(P.blur_skimage_f(x, 0.2, channel_axis=-1) / 255.0) == x).all()))  # fmt: skip

# ---------------------------------------------------------------- C: Pillow noise
print("\nC. Pillow Image.effect_noise taken apart")
LIBC = ctypes.CDLL(None)
LIBC.rand.restype = ctypes.c_int
RAND_MAX = 2147483647


def replay(n, sigma, seed):
    """Effects.c L88-109 in Python on the same libc rand() stream: returns 128 + sigma*z.

    The C code computes a second deviate (next) for each accepted pair but never sets
    nextok, so it is never used: every value draws a fresh pair. The replay does the same.
    """
    LIBC.srand(seed)
    out = np.empty(n)
    sig = float(f32(sigma))
    for i in range(n):
        while True:
            v1 = LIBC.rand() * (2.0 / RAND_MAX) - 1.0
            v2 = LIBC.rand() * (2.0 / RAND_MAX) - 1.0
            rad = v1 * v1 + v2 * v2
            if rad < 1.0:
                break
        out[i] = 128 + sig * (math.sqrt(-2.0 * math.log(rad) / rad) * v1)
    return out


print("  step 1, the generator alone (one 64x64 plane, no image, no adding):")
print(
    "  sigma   pillow==floor(replay)  pillow==round(replay)  mean(pillow-128)  mean(exact)  mean(floor)-mean(exact)  values clipped"
)
for sigma in (0.255, 1.275, 2.55, 12.75, 25.5):
    exact = replay(64 * 64, sigma, 77)
    LIBC.srand(77)
    plane = np.asarray(Image.effect_noise((64, 64), sigma)).ravel().astype(int)
    fl = np.clip(np.floor(exact), 0, 255).astype(int)
    rd = np.clip(np.rint(exact), 0, 255).astype(int)
    print(f"  {sigma:6.3f}  {str(bool((plane == fl).all())):>20s}  {str(bool((plane == rd).all())):>20s}"
          f"  {plane.mean() - 128:+16.4f}  {exact.mean() - 128:+11.4f}  {fl.mean() - exact.mean():+23.4f}"
          f"  {int(((exact < 0) | (exact >= 256)).sum()):14d}")  # fmt: skip
print(
    "  step 2, a large plane (2000x2000 = 4 million values): mean and std of the plane minus 128"
)
for sigma in (0.255, 2.55, 25.5):
    LIBC.srand(5)
    plane = np.asarray(Image.effect_noise((2000, 2000), sigma)).astype(int) - 128
    print(f"  sigma {sigma:6.3f}: mean {plane.mean():+.4f}, std {plane.std():.4f}, "
          f"min {plane.min()}, max {plane.max()}, share below 0: {100 * (plane < 0).mean():.2f}%")  # fmt: skip
print(
    "  step 3, the adding step alone: ImageChops.add(image, noise, 1.0, -128) against integer image + noise - 128, clipped"
)
LIBC.srand(9)
same = 0
for im in x[:200]:
    noise = Image.merge("RGB", [Image.effect_noise((32, 32), 12.75) for _ in range(3)])
    got = np.asarray(ImageChops.add(Image.fromarray(im), noise, 1.0, -128))
    want = np.clip(im.astype(int) + np.asarray(noise).astype(int) - 128, 0, 255)
    same += int((got == want).all())
print(
    f"  identical on {same}/200 images: the adding step is exact integer arithmetic and adds no shift"
)
print(
    "  step 4, the wrapper with unbiased noise instead: P.same_pil_chops against the float64 reference"
)
n01 = P.draw_noise01(x[:200].shape, 0.05, 0)
print(
    "  identical values:",
    f"{100 * (P.same_pil_chops(x[:200], n01) == P.same_ref(x[:200], n01)).mean():.4f}%",
)

# ---------------------------------------------------------------- D: the sample
print("\nD. The sample and the test set")
ind = json.load(open(INDEX))
xt, yt = load_train()
full, smoke = np.asarray(ind["full"]), np.asarray(ind["smoke"])
print("  training images loaded:", xt.shape, "labels", np.bincount(yt).tolist())
print(
    "  sample size",
    len(full),
    "unique",
    len(set(full.tolist())),
    "index range",
    int(full.min()),
    int(full.max()),
)
print("  class counts in the sample:", np.bincount(yt[full], minlength=10).tolist())
print(
    "  class counts in the smoke sample:",
    np.bincount(yt[smoke], minlength=10).tolist(),
    "subset of full:",
    set(smoke.tolist()) <= set(full.tolist()),
)
rng = np.random.default_rng(CONFIG["select_seed"])
again = []
for c in range(10):
    again += rng.choice(
        np.flatnonzero(yt == c), CONFIG["per_class_full"], replace=False
    ).tolist()
print(
    "  selection reproduced from seed",
    CONFIG["select_seed"],
    ":",
    again == full.tolist(),
)
print("  stored labels match:", ind["labels_full"] == yt[full].tolist())
print(
    "  duplicate images (pixel-identical) inside the sample:",
    len(full) - len({im.tobytes() for im in xt[full]}),
)
print(
    "  grey images (R=G=B) in the sample:",
    int(((x[..., 0] == x[..., 1]) & (x[..., 1] == x[..., 2])).all((1, 2)).sum()),
)
print("  files unpacked:", sorted(p.name for p in BATCHES.iterdir()))
print(
    "  test_batch on disk outside the archive:",
    any(
        "test" in p.name
        for p in BATCHES.parent.rglob("*")
        if p.is_file() and p.suffix != ".gz"
    ),
)
print("  result rows use only sample indices:",
      all(set(pd.read_csv(RESULTS / f"{n}.csv.gz", usecols=["idx"]).idx.unique()) == set(full.tolist()) for n in ("blur", "jpeg", "noise")))  # fmt: skip

# ---------------------------------------------------------------- E: quoted numbers
print(
    "\nE. Quoted numbers recomputed from the per-image rows (median, 5th, 95th percentile; n = images)"
)


def q(df, a, b, st, col):
    g = df[(df.a == a) & (df.b == b) & (df.strength == str(st))][col]
    return (
        f"{g.median():.3g} ({g.quantile(0.05):.3g}-{g.quantile(0.95):.3g}) n={len(g)}"
    )


blur = pd.read_csv(RESULTS / "blur.csv.gz", dtype={"strength": str})
jpeg = pd.read_csv(RESULTS / "jpeg.csv.gz", dtype={"strength": str})
noise = pd.read_csv(RESULTS / "noise.csv.gz", dtype={"strength": str})
for a, b in (("pil", "cv2"), ("pil", "skimage"), ("cv2", "skimage"), ("pil", "skimage_ch"), ("cv2", "skimage_ch"),
             ("skimage", "skimage_ch"), ("cv2", "cv2_rep"), ("cv2_rep", "cv2_h"), ("pil", "ref"), ("ref", "cv2_h")):  # fmt: skip
    print(
        f"  blur mae {a} vs {b}: "
        + " | ".join(
            f"{s}: {q(blur, a, b, s, 'mae')}" for s in (0.2, 0.5, 1.0, 2.0, 3.0)
        )
    )
for v in ("pil", "cv2", "skimage", "skimage_ch"):
    print(
        f"  blur mae {v} vs input: "
        + " | ".join(
            f"{s}: {q(blur, v, 'input', s, 'mae')}" for s in (0.5, 1.0, 2.0, 3.0)
        )
    )
g = blur[(blur.a == "pil") & (blur.b == "input") & (blur.strength == "0.2")]
print(
    f"  blur pil vs input sigma 0.2: images changed {100 * (g.changed_pct > 0).mean():.1f}%, changed_pct {q(blur, 'pil', 'input', 0.2, 'changed_pct')}, max {g.maxabs.max():.0f}"
)
for st in ("default", 100, 95, 90, 75, 50, 25):
    g = jpeg[(jpeg.a == "pil") & (jpeg.b == "cv2") & (jpeg.strength == str(st))]
    print(f"  jpeg {st}: pil vs cv2 images identical {100 * (g.maxabs == 0).mean():.1f}% of {len(g)}; mae {q(jpeg, 'pil', 'cv2', st, 'mae')}; "
          f"pil vs input mae {q(jpeg, 'pil', 'input', st, 'mae')}, psnr {q(jpeg, 'pil', 'input', st, 'psnr')}")  # fmt: skip
for st in ("0.001|seed0", "0.01|seed0", "0.1|seed0"):
    print(
        f"  noise {st}: "
        + " | ".join(
            f"{v} changed_pct {q(noise, v, 'input', st, 'changed_pct')}"
            for v in ("pil", "cv2", "skimage")
        )
    )
    print(
        f"  noise {st}: pil vs cv2 mae {q(noise, 'pil', 'cv2', st, 'mae')}; cv2 vs skimage {q(noise, 'cv2', 'skimage', st, 'mae')}"
    )
for st in ("0.01|seeds", "0.1|seeds"):
    print(
        f"  noise {st}: "
        + " | ".join(
            f"{v} seed1 vs seed0 mae {q(noise, v + '@seed1', v + '@seed0', st, 'mae')}"
            for v in ("pil", "cv2", "skimage")
        )
    )
st = pd.read_csv(RESULTS / "noise_stats.csv.gz")
for v in ("pil", "cv2", "skimage", "cv2_u8noise"):
    for sg in (0.001, 0.01, 0.1):
        g = st[(st.variant == v) & (st.sigma == sg) & (st.n_valid > 0)]
        w = g.n_valid
        m = (g.e_mean * w).sum() / w.sum()
        sd = math.sqrt(((g.e_std**2 + (g.e_mean - m) ** 2) * w).sum() / w.sum())
        print(f"  noise stats {v} std {sg}: pooled from per-image rows mean {m:+.4f} std {sd:.4f} "
              f"changed {(g.e_nonzero_pct * w).sum() / w.sum():.3f}% over {int(w.sum())} unclipped values, {g.idx.nunique()} images x {g.seed.nunique()} seeds")  # fmt: skip
