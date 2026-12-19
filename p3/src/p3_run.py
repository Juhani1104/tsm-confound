"""P3 pixel-level experiment: three libraries, three perturbations, no model.

usage: python src/p3_run.py [--smoke] [blur] [jpeg] [noise]

For each perturbation and strength, every variant is applied to the same fixed CIFAR-10
training images. Two kinds of rows go to results/<pert>[_smoke].csv.gz, one row per
image:
  b = input   the variant against the unperturbed image
  b = other   one variant against another (the pairs listed below)
Every row carries a setting label:
  A    the native call with only the strength passed, every other argument at its default
  A1   the native call with one argument or one usage changed (named in the variant)
  AR   a recipe written here from a library's own primitives, where the library has no
       function for the perturbation (Gaussian noise in Pillow and OpenCV)
  B    harmonized as far as each API allows
A pair of variants gets the later of its two labels in that order. Variants ending in _f
are float outputs compared without rounding (changed_pct then counts differences above
1e-6); a float output shown as uint8 was rounded with scikit-image's img_as_ubyte.

Variants (the calls are in src/p3_perturb.py):
 blur   A  pil, cv2, skimage (default channel_axis=None: the colour axis is blurred too)
        A1 skimage_ch (channel_axis=-1), skimage_ch_f (the same before rounding)
        B  ref (float64 sampled Gaussian, 4 sigma, replicated edges, rounded once),
           skimage_h, cv2_h (kernel size as scipy's, replicated edges), cv2_h_f32 (the
           same on float32 input, rounded once), cv2_rep (native size, replicated edges),
           pil (it has no border, kernel or precision setting to harmonize)
 jpeg   A  pil, cv2, skimage; strength "default" passes no quality at all
        A1 cv2_rgbin (RGB array passed as BGR and read back as BGR)
        B  pil_420, cv2_420, pil_444, cv2_444 (subsampling set explicitly),
           pilenc_cv2dec, cv2enc_pildec (one library's bytes decoded by the other)
        strength "identity" is the untouched image; "png" is a lossless round trip
 noise  A  skimage, skimage_f (random_noise with var = std squared), seeds 0 and 1
        A1 skimage_varmisuse (var=std: the std passed as the variance)
        AR pil (effect_noise + ImageChops.add), cv2 (randn into float32 + add),
           cv2_u8noise (randn into uint8 + add); each with its own RNG, seeds 0 and 1
        B  one shared realization: ref, np_trunc, skimage_same, cv2_same,
           pil_chops, pil_f2l
        results/noise_stats*.csv.gz holds, per image, the mean and std of out - input
        over the values far enough from 0 and 255 not to be clipped (4 sigma).
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import p3_perturb as P  # noqa: E402
from p3_common import CONFIG, RESULTS, Rows, load_sample, metrics  # noqa: E402

SMOKE = "--smoke" in sys.argv
TAG = "_smoke" if SMOKE else ""
WHICH = [a for a in sys.argv[1:] if not a.startswith("-")] or ["blur", "jpeg", "noise"]
TRUNC = CONFIG["harmonized_truncate"]
EX = list(range(0, 12, 2)) if SMOKE else CONFIG["example_indices_in_sample"]
checks = {}


ORDER = ["A", "A1", "AR", "B"]


def compare(rows, pert, setting, strength, outs, pairs, x, idx):
    """Rows for every variant against the input and for the listed pairs."""
    for name, y in outs.items():
        if y is None:
            continue
        tol = 1e-6 if name.endswith("_f") else 0.0
        rows.add(pert, setting[name], strength, name, "input", idx, metrics(y, x, tol))
    for a, b in pairs:
        if outs.get(a) is None or outs.get(b) is None:
            continue
        tol = 1e-6 if a.endswith("_f") or b.endswith("_f") else 0.0
        s = max(setting[a], setting[b], key=ORDER.index)
        rows.add(pert, s, strength, a, b, idx, metrics(outs[a], outs[b], tol))


def all_pairs(names):
    return [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]


# ------------------------------------------------------------------------ blur
def run_blur(x, idx):
    rows, examples = Rows(), {}
    setting = dict(pil="A", cv2="A", skimage="A", skimage_ch="A1", skimage_ch_f="A1",
                   ref="B", skimage_h="B", cv2_h="B", cv2_h_f32="B", cv2_rep="B")  # fmt: skip
    pairs = (
        all_pairs(["pil", "cv2", "skimage", "skimage_ch"])
        + [("skimage_ch", "skimage_ch_f")]
        + all_pairs(["ref", "skimage_h", "cv2_h", "cv2_h_f32"])
        + [("pil", v) for v in ("ref", "skimage_h", "cv2_h", "cv2_h_f32")]
        + [("cv2", "cv2_rep"), ("cv2_rep", "cv2_h"), ("cv2", "ref")]
    )
    kern = {}
    for sigma in CONFIG["blur_sigma"]:
        k = P.harmonized_ksize(sigma, TRUNC)
        f32 = x.astype(np.float32) / 255.0
        ch_f = P.blur_skimage_f(x, sigma, channel_axis=-1)
        h32 = P.blur_cv2(f32, sigma, (k, k), cv2.BORDER_REPLICATE)
        outs = {
            "pil": P.blur_pil(x, sigma),
            "cv2": P.blur_cv2(x, sigma),
            "skimage": P.to_u8(P.blur_skimage_f(x, sigma) / 255.0),
            "skimage_ch": P.to_u8(ch_f / 255.0),
            "skimage_ch_f": ch_f,
            "ref": P.rint_u8(P.blur_ref_f(x, sigma, TRUNC)),
            "skimage_h": P.to_u8(
                P.blur_skimage_f(x, sigma, channel_axis=-1, mode="nearest", truncate=TRUNC)
                / 255.0
            ),
            "cv2_h": P.blur_cv2(x, sigma, (k, k), cv2.BORDER_REPLICATE),
            "cv2_h_f32": P.rint_u8(h32.astype(np.float64) * 255.0),
            "cv2_rep": P.blur_cv2(x, sigma, (0, 0), cv2.BORDER_REPLICATE),
        }  # fmt: skip
        compare(rows, "blur", setting, sigma, outs, pairs, x, idx)
        examples[str(sigma)] = {n: y[EX] for n, y in outs.items() if y is not None}
        # kernel sizes each rule gives for this sigma (formulas from the sources)
        kern[str(sigma)] = {
            "cv2_native_u8_ksize": (int(np.rint(sigma * 6 + 1)) | 1) if sigma > 0 else None,
            "cv2_native_f32_ksize": (int(np.rint(sigma * 8 + 1)) | 1) if sigma > 0 else None,
            "scipy_radius": int(TRUNC * sigma + 0.5),
            "harmonized_ksize": k,
            "cv2_native_supported": outs["cv2"] is not None,
            "cv2_u8_kernel_q8": None if sigma <= 0 else
                (cv2.getGaussianKernel(int(np.rint(sigma * 6 + 1)) | 1, sigma) * 256).ravel().round(3).tolist(),
        }  # fmt: skip
        print("blur", sigma, flush=True)
    # does switching IPP off change OpenCV's result? (which code path runs)
    f32 = x[:50].astype(np.float32) / 255.0
    on = [P.blur_cv2(x[:50], 1.0), P.blur_cv2(f32, 1.0)]
    cv2.ipp.setUseIPP(False)
    off = [P.blur_cv2(x[:50], 1.0), P.blur_cv2(f32, 1.0)]
    cv2.ipp.setUseIPP(True)
    acc = np.stack(
        [
            cv2.GaussianBlur(im, (0, 0), 1.0, hint=cv2.ALGO_HINT_ACCURATE)
            for im in x[:50]
        ]
    )
    apx = np.stack([cv2.GaussianBlur(im, (0, 0), 1.0, hint=cv2.ALGO_HINT_APPROX) for im in x[:50]])  # fmt: skip
    try:
        cv2.GaussianBlur(x[0], (0, 0), 0)
        err = None
    except cv2.error as e:
        err = str(e).strip()
    checks["blur"] = {
        "kernels": kern,
        "cv2_ipp_on_equals_off_uint8": bool(np.array_equal(on[0], off[0])),
        "cv2_ipp_on_equals_off_float32": bool(np.array_equal(on[1], off[1])),
        "cv2_default_hint_equals_accurate": bool(np.array_equal(on[0], acc)),
        "cv2_default_hint_equals_approx": bool(np.array_equal(on[0], apx)),
        "cv2_sigma0_ksize0_error": err,
        "skimage_output_dtype": str(P.gaussian(x[0], 1.0).dtype),
    }
    rows.write(RESULTS / f"blur{TAG}.csv.gz")
    np.savez_compressed(RESULTS / f"examples_blur{TAG}.npz", input=x[EX],
                        **{f"{s}|{n}": y for s, d in examples.items() for n, y in d.items()})  # fmt: skip


# ------------------------------------------------------------------------ jpeg
def run_jpeg(x, idx):
    rows, examples, info = Rows(), {}, {}
    setting = dict(pil="A", cv2="A", skimage="A", cv2_rgbin="A1",
                   pil_420="B", cv2_420="B", pil_444="B", cv2_444="B",
                   pilenc_cv2dec="B", cv2enc_pildec="B")  # fmt: skip
    pairs = (
        all_pairs(["pil", "cv2", "skimage"])
        + [("cv2", "cv2_rgbin"), ("pil", "pil_420"), ("cv2", "cv2_420")]
        + [("pil_420", "cv2_420"), ("pil_444", "cv2_444"), ("pil", "pil_444")]
        + [("pil", "pilenc_cv2dec"), ("cv2", "cv2enc_pildec")]
        + [("pil", "cv2enc_pildec"), ("cv2", "pilenc_cv2dec")]
    )
    Q, SF = cv2.IMWRITE_JPEG_QUALITY, cv2.IMWRITE_JPEG_SAMPLING_FACTOR
    s420, s444 = (
        cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420,
        cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
    )

    # identity and lossless baselines
    zero = {"identity": x.copy()}
    rows.add("jpeg", "A", "identity", "identity", "input", idx, metrics(x, x))
    png = {
        "pil": np.stack([np.asarray(P.Image.open(P.io.BytesIO(_png_pil(im)))) for im in x]),
        "cv2": np.stack([P.cv2_decode(cv2.imencode(".png", im[..., ::-1])[1].tobytes()) for im in x]),
    }  # fmt: skip
    for n, y in png.items():
        rows.add("jpeg", "A", "png", n, "input", idx, metrics(y, x))
    del zero

    for q in ["default", *CONFIG["jpeg_quality"]]:
        kw = {} if q == "default" else {"quality": q}
        par = [] if q == "default" else [Q, q]
        pil, pil_b = P.jpeg_stack(
            x, lambda im, kw=kw: P.pil_encode(im, **kw), P.pil_decode
        )
        cv, cv_b = P.jpeg_stack(
            x, lambda im, par=par: P.cv2_encode(im, par), P.cv2_decode
        )
        ski, ski_b = P.jpeg_skimage_stack(x, **kw)
        outs = {"pil": pil, "cv2": cv, "skimage": ski}
        outs["cv2_rgbin"] = np.stack(
            [P.cv2_decode(P.cv2_encode(im, par, rgb_to_bgr=False), bgr_to_rgb=False) for im in x]
        )  # fmt: skip
        outs["pilenc_cv2dec"] = np.stack([P.cv2_decode(b) for b in pil_b])
        outs["cv2enc_pildec"] = np.stack([P.pil_decode(b) for b in cv_b])
        bsz = {"pil": pil_b, "cv2": cv_b, "skimage": ski_b}
        if q != "default":
            for name, sub, sf in (("420", "4:2:0", s420), ("444", "4:4:4", s444)):
                outs[f"pil_{name}"], bsz[f"pil_{name}"] = P.jpeg_stack(
                    x, lambda im, sub=sub, q=q: P.pil_encode(im, quality=q, subsampling=sub), P.pil_decode
                )  # fmt: skip
                outs[f"cv2_{name}"], bsz[f"cv2_{name}"] = P.jpeg_stack(
                    x, lambda im, sf=sf, q=q: P.cv2_encode(im, [Q, q, SF, sf]), P.cv2_decode
                )  # fmt: skip
        compare(rows, "jpeg", setting, q, outs, pairs, x, idx)
        examples[str(q)] = {n: y[EX] for n, y in outs.items()}
        qt = {n: P.qtables(b[0]) for n, b in bsz.items()}
        byte_pairs = [("skimage", "pil"), ("cv2", "pil"), ("cv2_420", "pil_420"),
                      ("cv2_444", "pil_444"), ("pil_420", "pil"), ("cv2_420", "cv2")]  # fmt: skip
        byte_pairs = [p for p in byte_pairs if p[0] in bsz and p[1] in bsz]
        allq = {n: [P.qtables(v) for v in b] for n, b in bsz.items()}
        info[str(q)] = {
            "mean_bytes": {n: float(np.mean([len(v) for v in b])) for n, b in bsz.items()},
            "qtable_luma_first8": {n: t[0][0][:8] for n, t in qt.items()},
            "qtable_sum": {n: [int(sum(v)) for v in t[0].values()] for n, t in qt.items()},
            "sampling_code": {n: t[1] for n, t in qt.items()},
            "qtables_pil_equal_cv2": qt["pil"][0] == qt["cv2"][0],
            "images_checked": len(x),
            "bytes_identical_pct": {f"{a}_vs_{b}": 100 * float(np.mean([u == v for u, v in zip(bsz[a], bsz[b])]))
                                    for a, b in byte_pairs},
            "qtables_identical_pct": {f"{a}_vs_{b}": 100 * float(np.mean([u[0] == v[0] for u, v in zip(allq[a], allq[b])]))
                                      for a, b in byte_pairs},
            "sampling_codes_seen": {n: sorted({t[1] for t in v}) for n, v in allq.items()},
            "bytes_identical_pct_skimage_vs_pil": 100 * float(np.mean([a == b for a, b in zip(ski_b, pil_b)])),
            "bytes_identical_pct_cv2_vs_pil": 100 * float(np.mean([a == b for a, b in zip(cv_b, pil_b)])),
            "scan_identical_pct_cv2_vs_pil": 100 * float(np.mean([_scan(a) == _scan(b) for a, b in zip(cv_b, pil_b)])),
        }  # fmt: skip
        print("jpeg", q, flush=True)
    checks["jpeg"] = info
    rows.write(RESULTS / f"jpeg{TAG}.csv.gz")
    np.savez_compressed(RESULTS / f"examples_jpeg{TAG}.npz", input=x[EX],
                        **{f"{s}|{n}": y for s, d in examples.items() for n, y in d.items()})  # fmt: skip


def _png_pil(im):
    buf = P.io.BytesIO()
    P.Image.fromarray(im).save(buf, format="PNG")
    return buf.getvalue()


def _scan(b):
    """The entropy-coded part of a baseline JPEG: everything after the SOS header."""
    i = b.find(b"\xff\xda")
    return b[i:]


# ----------------------------------------------------------------------- noise
def noise_stats(out, x, s255):
    """Per image and pooled statistics of out - x where clipping cannot occur."""
    lo = int(np.ceil(4 * s255)) + 1
    ok = (x >= lo) & (x <= 255 - lo)
    e = np.asarray(out, np.float64) - x
    em = np.where(ok, e, np.nan)
    flat = em.reshape(len(x), -1)
    n = ok.reshape(len(x), -1).sum(1)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        per = {
            "n_valid": n,
            "e_mean": np.nanmean(flat, 1),
            "e_std": np.nanstd(flat, 1),
            "e_nonzero_pct": 100 * np.nanmean(np.where(ok, np.abs(e) > 1e-6, np.nan).reshape(len(x), -1), 1),
        }  # fmt: skip
    v = e[ok]
    pooled = {"n": int(v.size)}
    if v.size:
        m, s = v.mean(), v.std()
        pooled.update(
            mean=float(m),
            std=float(s),
            nonzero_pct=float(100 * (np.abs(v) > 1e-6).mean()),
        )
        if s > 0:
            z = (v - m) / s
            pooled.update(
                skew=float((z**3).mean()), excess_kurtosis=float((z**4).mean() - 3)
            )
            both = ok[..., 0] & ok[..., 1]
            if both.sum() > 10:
                pooled["corr_R_G"] = float(
                    np.corrcoef(e[..., 0][both], e[..., 1][both])[0, 1]
                )
            pair = ok[:, :, :-1, :] & ok[:, :, 1:, :]
            if pair.sum() > 10:
                pooled["corr_lag1_x"] = float(
                    np.corrcoef(e[:, :, :-1, :][pair], e[:, :, 1:, :][pair])[0, 1]
                )
    return per, pooled  # fmt: skip


def run_noise(x, idx):
    rows, examples, pooled_all, stat_lines = Rows(), {}, [], []
    setting = dict(pil="AR", cv2="AR", cv2_u8noise="AR", skimage="A", skimage_f="A",
                   skimage_varmisuse="A1", ref="B", np_trunc="B", skimage_same="B",
                   cv2_same="B", pil_chops="B", pil_f2l="B")  # fmt: skip
    native = ["pil", "cv2", "cv2_u8noise", "skimage", "skimage_varmisuse"]
    same = ["ref", "np_trunc", "skimage_same", "cv2_same", "pil_chops", "pil_f2l"]
    pairs = (all_pairs(["pil", "cv2", "skimage"]) + [("skimage", "skimage_f")]
             + all_pairs(same) + [("skimage", "ref"), ("skimage", "skimage_same")])  # fmt: skip
    prev = {}
    for sigma in CONFIG["noise_sigma"]:
        s255 = 255.0 * sigma
        for seed in CONFIG["noise_seeds"]:
            strength = f"{sigma}|seed{seed}"
            ski_f = P.noise_skimage_f(x, sigma, seed)
            n01 = P.draw_noise01(x.shape, sigma, seed)
            outs = {
                "pil": P.noise_pil(x, sigma, seed),
                "cv2": P.noise_cv2(x, sigma, seed),
                "cv2_u8noise": P.noise_cv2(x, sigma, seed, u8_noise=True),
                "skimage": P.to_u8(ski_f / 255.0),
                "skimage_f": ski_f,
                "skimage_varmisuse": P.to_u8(P.noise_skimage_f(x, sigma, seed, var=sigma) / 255.0),
                "ref": P.same_ref(x, n01),
                "np_trunc": P.same_np_trunc(x, n01),
                "skimage_same": P.same_skimage(x, n01),
                "cv2_same": P.same_cv2(x, n01),
                "pil_chops": P.same_pil_chops(x, n01),
                "pil_f2l": P.same_pil_f2l(x, n01),
            }  # fmt: skip
            compare(rows, "noise", setting, strength, outs, pairs, x, idx)
            for name, y in outs.items():
                per, pooled = noise_stats(y, x, s255)
                pooled_all.append(dict(variant=name, sigma=sigma, seed=seed, **pooled))
                for i, k in enumerate(idx):
                    stat_lines.append(
                        f"{name},{sigma},{seed},{k},{per['n_valid'][i]},{per['e_mean'][i]:.5g},"
                        f"{per['e_std'][i]:.5g},{per['e_nonzero_pct'][i]:.5g}"
                    )  # fmt: skip
            if seed == CONFIG["noise_seeds"][0]:
                examples[str(sigma)] = {n: y[EX] for n, y in outs.items()}
                prev = {n: outs[n] for n in native}
            else:
                # the same library with another seed: what randomness alone does
                for n in native:
                    rows.add("noise", setting[n], f"{sigma}|seeds", f"{n}@seed{seed}", f"{n}@seed0",
                             idx, metrics(outs[n], prev[n]))  # fmt: skip
        print("noise", sigma, flush=True)
    xs = x[:20]
    checks["noise"] = {
        "pil_repeatable_with_libc_srand": bool(np.array_equal(P.noise_pil(xs, 0.05, 3), P.noise_pil(xs, 0.05, 3))),
        "pil_differs_between_srand_seeds": not np.array_equal(P.noise_pil(xs, 0.05, 3), P.noise_pil(xs, 0.05, 4)),
        "cv2_repeatable_with_setRNGSeed": bool(np.array_equal(P.noise_cv2(xs, 0.05, 3), P.noise_cv2(xs, 0.05, 3))),
        "skimage_repeatable_with_rng": bool(np.array_equal(P.noise_skimage_f(xs, 0.05, 3), P.noise_skimage_f(xs, 0.05, 3))),
        "skimage_native_equals_shared_realization": bool(np.array_equal(
            P.to_u8(P.noise_skimage_f(xs, 0.05, 3) / 255.0), P.same_skimage(xs, P.draw_noise01(xs.shape, 0.05, 3)))),
        "skimage_output_dtype": str(P.random_noise(xs[0], var=0.01).dtype),
        "skimage_default_var": 0.01,
    }  # fmt: skip
    rows.write(RESULTS / f"noise{TAG}.csv.gz")
    import gzip

    with gzip.open(RESULTS / f"noise_stats{TAG}.csv.gz", "wt", compresslevel=9) as f:
        f.write("variant,sigma,seed,idx,n_valid,e_mean,e_std,e_nonzero_pct\n")
        f.write("\n".join(stat_lines) + "\n")
    json.dump(pooled_all, open(RESULTS / f"noise_pooled{TAG}.json", "w"), indent=0)
    np.savez_compressed(RESULTS / f"examples_noise{TAG}.npz", input=x[EX],
                        **{f"{s}|{n}": y for s, d in examples.items() for n, y in d.items()})  # fmt: skip


if __name__ == "__main__":
    x, idx = load_sample(SMOKE)
    assert x.dtype == np.uint8 and x.shape[1:] == (32, 32, 3)
    print(
        "images",
        x.shape,
        x.dtype,
        int(x.min()),
        int(x.max()),
        "smoke" if SMOKE else "full",
    )
    path = RESULTS / f"checks{TAG}.json"
    if path.exists():
        checks.update(json.load(open(path)))
    for w in WHICH:
        {"blur": run_blur, "jpeg": run_jpeg, "noise": run_noise}[w](x, idx)
    json.dump(checks, open(path, "w"), indent=1)
    print("wrote", path)
