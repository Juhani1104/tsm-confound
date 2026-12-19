"""Figures in p3/docs/, drawn from the result files (no numbers typed in by hand).

usage: python src/p3_figures.py

fig_p3_blur.png    difference between implementations against sigma: native defaults (left)
                   and what is left after harmonizing border, support and rounding (right)
fig_p3_noise.png   realized noise of each native recipe: mean shift and spread relative
                   to the ideal rounded Gaussian
fig_p3_diff.png    example images and difference images for the largest effects
Palette and style follow src/make_figures.py: categorical slots 1-4, text in ink tokens,
every line labelled directly. Difference images use one hue, light to dark.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p3_common import DOCS, RESULTS  # noqa: E402

C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100"}
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
})  # fmt: skip
SEQ = LinearSegmentedColormap.from_list("seq", [SURF, "#9cc3ee", C["blue"], "#0d2f5c"])
DOCS.mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(DOCS / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def series(s, a, b, strengths, m="mae"):
    r = s[(s.a == a) & (s.b == b)].set_index("strength")
    r = r.reindex([str(x) for x in strengths])
    return r[f"{m}_p50"].to_numpy(), r[f"{m}_p5"].to_numpy(), r[f"{m}_p95"].to_numpy()


def lines(ax, s, items, strengths, dy=None):
    x = np.arange(len(strengths))
    for i, ((a, b, label), col) in enumerate(zip(items, C.values())):
        med, lo, hi = series(s, a, b, strengths)
        ax.fill_between(x, lo, hi, color=col, alpha=0.13, lw=0)
        ax.plot(x, med, color=col, marker="o", ms=5)
        ax.annotate(label, (x[-1], med[-1]), xytext=(8, (dy or [0] * 4)[i]),
                    textcoords="offset points", va="center", color=INK, fontsize=9)  # fmt: skip
    ax.set_xticks(x, [str(v) for v in strengths])
    ax.set_xlim(-0.3, len(x) - 0.7)


def fig_blur():
    s = pd.read_csv(RESULTS / "summary_blur.csv", dtype={"strength": str})
    sig = [0.1, 0.2, 0.5, 1.0, 2.0, 3.0]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    lines(axes[0], s, [("cv2", "skimage", "OpenCV vs scikit-image"),
                       ("pil", "skimage", "Pillow vs scikit-image"),
                       ("pil", "cv2", "Pillow vs OpenCV")], sig, dy=[8, -6, 0])  # fmt: skip
    axes[0].set_title("Native defaults, same sigma")
    axes[0].set_ylabel("mean absolute difference (grey levels, 0-255)")
    lines(axes[1], s, [("cv2", "cv2_rep", "OpenCV: border\nreflect-101 vs replicate"),
                       ("pil", "ref", "Pillow box blur vs\nsampled Gaussian"),
                       ("ref", "cv2_h", "OpenCV 8-bit fixed point\nvs float"),
                       ("ref", "skimage_h", "scikit-image per channel\nvs float reference (0)")], sig, dy=[0, 0, 8, -10])  # fmt: skip
    axes[1].set_title("One cause at a time")
    for ax in axes:
        ax.set_xlabel("sigma (pixels)")
    fig.suptitle("Gaussian blur: how far apart the libraries are (median and 5th-95th percentile, 1000 CIFAR-10 images)",
                 fontsize=10.5, color=INK2, y=1.0)  # fmt: skip
    fig.subplots_adjust(wspace=0.75, right=0.84)
    save(fig, "fig_p3_blur.png")


def fig_noise():
    p = pd.read_csv(RESULTS / "summary_noise_stats.csv")
    sig = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]
    names = [("skimage", "scikit-image random_noise"), ("cv2", "OpenCV randn (float32) + add"),
             ("pil", "Pillow effect_noise + add"), ("cv2_u8noise", "OpenCV randn into uint8")]  # fmt: skip
    left = {"skimage": ("scikit-image random_noise and\nOpenCV randn (float32) + add", 16),
            "pil": ("Pillow effect_noise + add", -12), "cv2_u8noise": ("OpenCV randn into uint8", 0)}  # fmt: skip
    right = {"skimage": ("scikit-image, OpenCV float32,\nPillow from 0.005 on", 0),
             "cv2_u8noise": ("OpenCV randn into uint8", 0)}  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    x = np.arange(len(sig))
    for (v, _), col in zip(names, C.values()):
        r = p[p.variant == v].set_index("sigma").reindex(sig)
        for ax, y, lab in (
            (axes[0], r["mean"] / r["s255"], left),
            (axes[1], r["std"] / r["ideal_std"], right),
        ):
            ax.plot(x, y, color=col, marker="o", ms=5)
            if v in lab:
                ax.annotate(lab[v][0], (x[-1], y.iloc[-1]), xytext=(8, lab[v][1]),
                            textcoords="offset points", va="center", fontsize=9)  # fmt: skip
        if v == "pil":
            axes[1].annotate("Pillow at 0.001", (x[0], (r["std"] / r["ideal_std"]).iloc[0]), xytext=(8, 0),
                             textcoords="offset points", va="center", fontsize=9)  # fmt: skip
    axes[0].set_title("Mean shift of the added noise")
    axes[0].set_ylabel("mean of (output - input) / nominal std")
    axes[1].set_title("Spread of the added noise")
    axes[1].set_ylabel("std of (output - input) / ideal std")
    for ax in axes:
        ax.set_xticks(x, [str(v) for v in sig])
        ax.set_xlim(-0.3, len(x) - 0.7)
        ax.set_xlabel("nominal std (0-1 scale)")
    fig.suptitle("Gaussian noise, each library's own generator: values at least 4 std away from 0 and 255, both seeds",
                 fontsize=10.5, color=INK2, y=1.0)  # fmt: skip
    fig.subplots_adjust(wspace=1.05, right=0.80)
    save(fig, "fig_p3_noise.png")


def fig_diff():
    b = np.load(RESULTS / "examples_blur.npz")
    j = np.load(RESULTS / "examples_jpeg.npz")
    n = np.load(RESULTS / "examples_noise.npz")
    rows = [0, 2, 4]

    def d(a, c):
        return np.abs(a.astype(float) - c.astype(float)).max(-1)

    cols = [
        ("input", lambda i: b["input"][i], None),
        ("blur 1.0\nPillow", lambda i: b["1.0|pil"][i], None),
        ("blur 1.0\nOpenCV", lambda i: b["1.0|cv2"][i], None),
        ("blur 1.0\nscikit-image\ndefault", lambda i: b["1.0|skimage"][i], None),
        ("|Pillow - OpenCV|\nblur 1.0", lambda i: d(b["1.0|pil"][i], b["1.0|cv2"][i]), 32),
        ("|default - per-channel|\nscikit-image, blur 1.0", lambda i: d(b["1.0|skimage"][i], b["1.0|skimage_ch"][i]), 32),
        ("|Pillow - input|\nblur 0.2", lambda i: d(b["0.2|pil"][i], b["input"][i]), 6),
        ("|Pillow q75 - OpenCV q95|\nJPEG, no quality given", lambda i: d(j["default|pil"][i], j["default|cv2"][i]), 32),
        ("|Pillow - input|\nnoise 0.001", lambda i: d(n["0.001|pil"][i], n["input"][i]), 1),
        ("|OpenCV - input|\nnoise 0.001", lambda i: d(n["0.001|cv2"][i], n["input"][i]), 1),
    ]  # fmt: skip
    fig, axes = plt.subplots(
        len(rows), len(cols), figsize=(1.55 * len(cols), 1.62 * len(rows) + 0.7)
    )
    for r, i in enumerate(rows):
        for c, (title, f, vmax) in enumerate(cols):
            ax = axes[r, c]
            if vmax is None:
                ax.imshow(f(i), interpolation="nearest")
            else:
                ax.imshow(f(i), cmap=SEQ, vmin=0, vmax=vmax, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=7.5, fontweight="normal", color=INK2)
            if r == len(rows) - 1 and vmax is not None:
                ax.set_xlabel(f"white 0, darkest {vmax}+", fontsize=7, color=MUTED)
    fig.suptitle("Difference images: largest absolute difference over the three channels, in grey levels (0-255)",
                 fontsize=10, color=INK2, y=1.0)  # fmt: skip
    save(fig, "fig_p3_diff.png")


fig_blur()
fig_noise()
fig_diff()
