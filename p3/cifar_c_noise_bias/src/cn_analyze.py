"""P3 Phase 2, work A: does CIFAR-10-C Gaussian noise carry a -0.5 level bias from uint8 truncation?

usage: python -I src/cn_analyze.py     (correspondence gate, then the primary analysis; resumes)

Refuses to run unless PREREGISTRATION.md, this file and config.json are committed unchanged
and the commit is on a remote branch: the pre-registration is pushed before any number below
is computed on the official data.

Pre-registration (written 2026-12-19, before any official CIFAR-10-C pixel was analysed; the
full text, with reasons, is PREREGISTRATION.md):

Question. make_cifar_c.py (hendrycks/robustness 8190fe3, ImageNet-C/create_c/make_cifar_c.py,
lines 130-134 and 456-461) computes clip(x/255 + N(0, c), 0, 1) * 255 in float64 and stores it
with np.uint8(...), which drops the fraction. If the released gaussian_noise.npy was made that
way, every unclipped value is on average 0.5 level darker than its noisy value.

Data. gaussian_noise.npy (50000, 32, 32, 3) uint8 from CIFAR-10-C.tar (Zenodo 2535967, md5
56bf5dce...); rows (s-1)*10000 + i are severity s (1..5) of CIFAR-10 test image i
(test_batch of cifar-10-python.tar.gz, md5 c58f3010...). Nominal std c = 0.04, 0.06, 0.08,
0.09, 0.10 on the 0..1 scale (10.2, 15.3, 20.4, 22.95, 25.5 levels).

Data verification. The script exits unless both archive md5 values in data/fetch_record.json
match config.json and results/structure.json shows the expected shapes, dtypes and labels.

Gate (before the primary metric). PASSES only if labels.npy equals the test labels in every
severity block and every corrupted image's nearest original (4x4 average-pooled pixels,
squared Euclidean distance) is the original with the same index or pixel-identical to it.
Anything else FAILS and stops the run; nothing is excluded, reordered or re-thresholded.
Mismatches are classified for the report, never to pass the gate: nn_ambiguity (distance to
the own original within T_s = 1.5 * 192 * ((sigma^2 + 1/12)/16 + 1): compatible with correct
pairing, which it does not confirm) or arrangement_suspect (beyond T_s). T_s is an
approximate diagnostic threshold, not a strict probability guarantee.

PRIMARY (one metric, the same for all five severities): mean signed difference
    D_s = sum(c - o) / count, over channel values whose ORIGINAL value o is in [102, 153],
c the corrupted value, both cast to int16 before subtracting, unit = one 8-bit level.
The mask depends on the original only, never on the noise, and is the same for all
severities: 102 = 4 nominal std at severity 5 (4 * 25.5), so clipping needs a draw beyond
4 std at severity 5 and beyond 10 std at severity 1.
D_s is the count-weighted ratio estimator (every channel value weighs the same), not a mean of
per-image means. Uncertainty: image-clustered (linearized ratio estimator) standard error,
    SE^2 = G/(G-1) * sum_i (S_i - D n_i)^2 / (sum_i n_i)^2,
S_i and n_i the sum and count of image i, G = 10000 images.
Prediction: D_s within [-0.6, -0.4] for every s. Test per severity: two one-sided z-tests
(TOST) against -0.6 and -0.4, p_s = max of the two one-sided p; Holm over the five TOST p_s,
alpha 0.05. If SE = 0 (Revision 4, found by SMOKE T6) the TOST p is its limit as SE -> 0+:
0 if D is strictly inside, 0.5 at a bound, 1 outside; a negative or non-finite input is an error.
SUPPORTED if all five are rejected after Holm. Otherwise NOT SUPPORTED, and each severity is
described (descriptively, about the observed mean only, not its mechanism) by its 95%
interval: inside [-0.1, 0.1] (observed mean difference equivalent to zero), entirely outside
[-0.6, -0.4], or neither (inconclusive). No other test is confirmatory. +-0.1 is a tolerance
for validating the quantization mechanism, not a threshold of practical importance for models.

DESCRIPTIVE: per severity, images, channel values, values in the mask, share excluded, SD
and mean absolute difference in the mask; the same three statistics over all values
(clipped included), which never replace the primary.

Why the mask is unbiased (PREREGISTRATION.md, section 5): o is an integer and the noise e is
symmetric, continuous and independent of o, so floor(o + e) - o = floor(e) and
floor(e) + floor(-e) = -1 give E = -0.5 exactly without clipping, and 0 under rounding. The
mask is a function of o alone, so it does not condition on e; clipping inside it moves the
expectation by at most 2.2e-4 level (severity 5, Gaussian tails).

EXPLORATORY (no test): D by original value 0..255; D per channel in the mask; SD in the mask
against sqrt((255 c)^2 + 1/12); the outcome mask 1 <= c <= 254 (selects on the noise, so
biased near 0 and 255); method A, the symmetric mask -K-1 <= d <= K, K = min(o-2, 254-o)
(-0.5 exactly under truncation, not 0 under rounding); method B, model means of every mask
under truncation and rounding from the censored Gaussian model P(y | o) at the nominal sigma;
method C, the censored log-likelihood of all (o, y) under truncation and rounding, at the
nominal sigma and with sigma profiled over 0.90-1.10 x nominal.

Writes results/correspondence.json, primary.json, primary.csv, all_pixels.csv,
exploratory.json, joint_counts.csv.gz, summary.txt. Per-severity partial results are cached in results/.cache.
"""

import csv
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cn_common import (  # noqa: E402
    C10C,
    CONFIG,
    FETCH_RECORD,
    HERE,
    RESULTS,
    SEVERITIES,
    SIGMA,
    N,
    load_c10c,
    load_test,
    severity_block,
)

LO, HI = CONFIG["mask_original_lo"], CONFIG["mask_original_hi"]
EQ_LO, EQ_HI = CONFIG["equivalence_bounds"]
NULL_LO, NULL_HI = CONFIG["null_bounds"]
ALPHA = CONFIG["alpha"]
Z95 = 1.959963984540054
CHUNK = 1000
CACHE = RESULTS / ".cache"
PREREG_FILES = ["PREREGISTRATION.md", "src/cn_analyze.py", "config.json"]


# ---------------------------------------------------------------- statistics


def norm_cdf(z):
    return 0.5 * math.erfc(-z / math.sqrt(2))


def delta(orig, corr):
    """corrupted - original as int16: uint8 subtraction would wrap around."""
    return corr.astype(np.int16) - orig.astype(np.int16)


def image_sums(orig, corr, mask_fn):
    """Per image: count, sum, sum of squares, sum of |d| of d = c - o where mask_fn(o, c).

    orig, corr: (n, 32, 32, 3) uint8. Returns four (n,) arrays (int64; float64 for squares).
    """
    out = [[], [], [], []]
    for a in range(0, len(orig), CHUNK):
        o, c = np.asarray(orig[a : a + CHUNK]), np.asarray(corr[a : a + CHUNK])
        d = delta(o, c).reshape(len(o), -1).astype(np.int64)
        m = mask_fn(o, c).reshape(len(o), -1)
        dm = np.where(m, d, 0)
        out[0].append(m.sum(1))
        out[1].append(dm.sum(1))
        out[2].append((dm.astype(np.float64) ** 2).sum(1))
        out[3].append(np.abs(dm).sum(1))
    return [np.concatenate(v) for v in out]


def mask_primary(o, c):
    return (o >= LO) & (o <= HI)


def mask_all(o, c):
    return np.ones(o.shape, dtype=bool)


def mask_outcome(o, c):
    return (c >= 1) & (c <= 254)


def estimate(n, s, q, a):
    """Ratio estimate and image-clustered SE from per-image counts and sums."""
    n_tot = int(n.sum())
    d = float(s.sum()) / n_tot
    g = len(n)
    r = s - d * n
    se = math.sqrt(g / (g - 1) * float((r**2).sum())) / n_tot
    sd = math.sqrt(max(float(q.sum()) / n_tot - d * d, 0.0))
    return {
        "n_values": n_tot,
        "mean": d,
        "se": se,
        "ci95": [d - Z95 * se, d + Z95 * se],
        "sd": sd,
        "mean_abs": float(a.sum()) / n_tot,
    }


def _limit_p(z_sign):
    """Limit of a one-sided normal p-value 1 - Phi(t / se) as se -> 0+, by the sign of t."""
    return 0.0 if z_sign > 0 else 0.5 if z_sign == 0 else 1.0


def tost(d, se, lo=EQ_LO, hi=EQ_HI):
    """p of H0 'outside [lo, hi]': max of the two one-sided normal p-values.

    se > 0: the normal TOST of section 6, unchanged. se == 0 (Revision 4): the limit as
    se -> 0+, so p = 0 if lo < d < hi, 0.5 if d equals a bound, 1 if d is outside.
    A negative se or a non-finite d or se is an error, never silently handled.
    """
    d, se = float(d), float(se)
    if not (math.isfinite(d) and math.isfinite(se)):
        raise ValueError(f"tost: non-finite input d={d!r}, se={se!r}")
    if se < 0:
        raise ValueError(f"tost: negative standard error se={se!r}")
    if se == 0:
        p_lo = _limit_p(d - lo)  # H0: mean <= lo
        p_hi = _limit_p(hi - d)  # H0: mean >= hi
    else:
        p_lo = 1 - norm_cdf((d - lo) / se)  # H0: mean <= lo
        p_hi = norm_cdf((d - hi) / se)  # H0: mean >= hi
    return max(p_lo, p_hi), p_lo, p_hi


def holm(ps, alpha=ALPHA):
    """Holm step-down: adjusted p-values and rejections, in input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj, [p <= alpha for p in adj]


def describe(ci):
    """Descriptive label of a severity that is not within bounds (no test, no mechanism)."""
    if NULL_LO <= ci[0] and ci[1] <= NULL_HI:
        return "inside [-0.1, 0.1]: observed mean difference equivalent to zero"
    if ci[1] < EQ_LO or ci[0] > EQ_HI:
        return "95% CI entirely outside [-0.6, -0.4]"
    return "inconclusive"


def verdict(rows):
    """rows: per-severity dicts with 'mean' and 'se'. Adds the test columns; returns verdict."""
    ps = [tost(r["mean"], r["se"]) for r in rows]
    adj, rej = holm([p[0] for p in ps])
    for r, p, pa, rj in zip(rows, ps, adj, rej):
        r.update(p_tost=p[0], p_vs_lo=p[1], p_vs_hi=p[2], p_holm=pa, within_bounds=rj)
        r["description"] = "within [-0.6, -0.4]" if rj else describe(r["ci95"])
    return "SUPPORTED" if all(rej) else "NOT SUPPORTED"


# ---------------------------------------------------------------- correspondence


def pool(x, k):
    """(n, 32, 32, 3) uint8 -> (n, 32/k * 32/k * 3) float32 block means."""
    n, h, w, ch = x.shape
    y = np.asarray(x, dtype=np.float32).reshape(n, h // k, k, w // k, k, ch)
    return y.mean((2, 4)).reshape(n, -1)


def nearest(q, ref):
    """Index of the nearest row of ref for every row of q, and best/second distances."""
    rn = (ref.astype(np.float64) ** 2).sum(1)
    best, d1, d2 = [], [], []
    for a in range(0, len(q), CHUNK):
        qa = q[a : a + CHUNK].astype(np.float64)
        dist = (qa**2).sum(1)[:, None] + rn[None, :] - 2 * qa @ ref.T.astype(np.float64)
        two = np.argpartition(dist, 1, axis=1)[:, :2]
        dd = np.take_along_axis(dist, two, 1)
        swap = dd[:, 0] > dd[:, 1]
        two[swap] = two[swap][:, ::-1]
        dd[swap] = dd[swap][:, ::-1]
        best.append(two[:, 0])
        d1.append(dd[:, 0])
        d2.append(dd[:, 1])
    return np.concatenate(best), np.concatenate(d1), np.concatenate(d2)


def own_pair_threshold(s, k):
    """Squared pooled distance above which a corrupted image is inconsistent with its own
    original: 1.5 x the expectation under correct pairing and unclipped noise.

    With pooling k x k, each of the F = 3 (32/k)^2 features is a mean of k^2 differences,
    each of variance <= sigma^2 + 1/12 and mean in [-1, 0]; so E[distance] <=
    F ((sigma^2 + 1/12) / k^2 + 1). The sum has F degrees of freedom, so its SD is about
    E sqrt(2/F) (0.10 E for k = 4, normal approximation) and 1.5 E is roughly 5 SD above the
    mean. Clipping only lowers the variance. An approximate diagnostic threshold, not a strict
    probability guarantee; used only to describe mismatches, it never decides the gate.
    """
    f = 3 * (32 // k) ** 2
    return 1.5 * f * (((255 * SIGMA[s]) ** 2 + 1 / 12) / k**2 + 1)


def correspondence(x, y, c, labels):
    """Gate: labels and nearest original per severity. Returns (record, passed).

    PASSES only if every label block equals the test labels and every corrupted image's
    nearest original is its own index or pixel-identical to it. Anything else FAILS and stops
    the analysis; nothing is excluded, reordered or re-thresholded here. Mismatches are
    classified to help the team read the failure:
      nn_ambiguity         own-pair distance <= own_pair_threshold, so the observed distance
                           is compatible with correct pairing (this does not confirm the
                           pairing), but another original is closer
      arrangement_suspect  the own original is farther than noise allows: the stored image
                           does not look like a noisy copy of test image i
    Independently of the nearest-neighbour race, every image's own-pair distance is checked
    against the threshold, so a mis-ordering is visible even where it is not a mismatch.
    """
    k = CONFIG["correspondence_pool"]
    rec = {"labels_shape": list(labels.shape), "labels_dtype": str(labels.dtype)}
    labels_ok = labels.shape == (len(SEVERITIES) * N,)
    ok = labels_ok
    fx = pool(x, k)
    for s in SEVERITIES:
        lab = np.asarray(severity_block(labels, s)).astype(np.int64)
        lab_ok = bool(labels_ok and np.array_equal(lab, y))
        fc = pool(severity_block(c, s), k)
        best, d1, d2 = nearest(fc, fx)
        own = ((fc.astype(np.float64) - fx.astype(np.float64)) ** 2).sum(1)
        thr = own_pair_threshold(s, k)
        wrong = np.flatnonzero(best != np.arange(N))
        identical = [int(i) for i in wrong if np.array_equal(x[i], x[best[i]])]
        other = [int(i) for i in wrong if int(i) not in set(identical)]
        amb = [i for i in other if own[i] <= thr]
        sus = [i for i in other if own[i] > thr]
        ratio = d1 / np.maximum(d2, 1e-12)
        rec[f"severity_{s}"] = {
            "labels_equal_test_labels": lab_ok,
            "nearest_is_same_index": int(N - len(wrong)),
            "mismatch_pixel_identical_original": identical,
            "mismatch_nn_ambiguity": amb,
            "mismatch_arrangement_suspect": sus,
            "mismatch_nearest_index": {str(i): int(best[i]) for i in other},
            "own_pair_threshold": thr,
            "own_pair_distance_median": float(np.median(own)),
            "own_pair_distance_max": float(own.max()),
            "own_pair_above_threshold": int((own > thr).sum()),
            "best_over_second_distance_max": float(ratio.max()),
            "best_over_second_distance_median": float(np.median(ratio)),
        }
        ok = ok and lab_ok and not other
    any_sus = any(
        rec[f"severity_{s}"]["mismatch_arrangement_suspect"] for s in SEVERITIES
    )
    any_lab = not all(
        rec[f"severity_{s}"]["labels_equal_test_labels"] for s in SEVERITIES
    )
    rec["passed"] = bool(ok)
    rec["status"] = (
        "PASSED" if ok
        else "FAILED: labels or arrangement suspected" if (any_sus or any_lab)
        else "FAILED: nearest-neighbour ambiguity only"
    )  # fmt: skip
    return rec, ok


# ---------------------------------------------------------------- exploratory


def mask_symmetric(o, c):
    """Method A: keep d = c - o only where -K-1 <= d <= K, K = min(o - 2, 254 - o) >= 0.

    Every kept d has its partner -1 - d kept too, and both stored values lie in 1..254, so
    neither can come from clipping. Selects on the noise, symmetrically about -0.5.
    """
    oi, ci = o.astype(np.int16), c.astype(np.int16)
    k = np.minimum(oi - 2, 254 - oi)
    d = ci - oi
    return (k >= 0) & (d >= -k - 1) & (d <= k)


def joint_counts(x, cs):
    """(256, 256) int64: J[o, y] = number of channel values with original o and stored y."""
    j = np.zeros(256 * 256, dtype=np.int64)
    for a in range(0, len(x), CHUNK):
        o = np.asarray(x[a : a + CHUNK]).astype(np.int64).ravel()
        c = np.asarray(cs[a : a + CHUNK]).astype(np.int64).ravel()
        j += np.bincount(o * 256 + c, minlength=256 * 256)
    return j.reshape(256, 256)


def model_pmf(sig, quant):
    """P[o, y] = P(stored y | original o) for y = Q(clip(o + e, 0, 255)), e ~ N(0, sig^2).

    quant 'trunc': Q = floor, so y = k <=> k <= o + e < k + 1, y = 0 <=> o + e < 1,
    y = 255 <=> o + e >= 255. quant 'round': the same with every threshold moved by -0.5.
    Each row sums to 1: clipping is part of the model, not excluded from it.
    """
    a = 0.0 if quant == "trunc" else -0.5
    t = np.arange(-256, 258)  # thresholds k - o (+ a); index t + 256
    cdf = np.array([norm_cdf((v + a) / sig) for v in t])
    sf = np.array([norm_cdf(-(v + a) / sig) for v in t])
    o = np.arange(256)[:, None]
    k = np.arange(256)[None, :]
    lo, hi = k - o + 256, k + 1 - o + 256
    upper = (k - o + a) >= 0  # use the survival function where the cdf is close to 1
    p = np.where(upper, sf[lo] - sf[hi], cdf[hi] - cdf[lo])
    p[:, 0] = cdf[1 - np.arange(256) + 256]
    p[:, 255] = sf[255 - np.arange(256) + 256]
    return p


DIFF = np.arange(256)[None, :] - np.arange(256)[:, None]  # DIFF[o, y] = y - o
_O = np.arange(256)[:, None]
_K = np.minimum(_O - 2, 254 - _O)
CELLS = {
    "primary": np.broadcast_to((_O >= LO) & (_O <= HI), (256, 256)),
    "outcome_1_254": np.broadcast_to(
        (np.arange(256) >= 1) & (np.arange(256) <= 254), (256, 256)
    ),
    "symmetric_A": (_K >= 0) & (DIFF >= -_K - 1) & (DIFF <= _K),
    "all": np.ones((256, 256), dtype=bool),
}


def cell_mean(w, sel):
    """Mean of y - o over cells sel, weighted by w (counts or expected counts)."""
    ww = np.where(sel, w, 0)
    return float((ww * DIFF).sum() / ww.sum())


def model_mean(n_o, p, sel):
    """Expected mean of y - o over the cells sel, given n_o originals of each value."""
    return cell_mean(n_o[:, None] * p, sel)


def loglik(j, p):
    return float((j * np.log(np.maximum(p, 1e-300))).sum())


def exploratory(x, cs, s, j=None):
    """Per-severity exploratory statistics (no test). See PREREGISTRATION.md, section 8."""
    sig = 255 * SIGMA[s]
    if j is None:
        j = joint_counts(x, cs)
    n_o = j.sum(1).astype(np.float64)
    ch_sum, ch_n = np.zeros(3), np.zeros(3)
    for a in range(0, len(x), CHUNK):
        o, c = np.asarray(x[a : a + CHUNK]), np.asarray(cs[a : a + CHUNK])
        d = delta(o, c).astype(np.float64)
        m = mask_primary(o, c)
        for ch in range(3):
            ch_sum[ch] += d[..., ch][m[..., ch]].sum()
            ch_n[ch] += m[..., ch].sum()
    pt, pr = model_pmf(sig, "trunc"), model_pmf(sig, "round")
    masks = {}
    for name, sel in CELLS.items():
        masks[name] = {
            "n_values": int(np.where(sel, j, 0).sum()),
            "observed_mean": cell_mean(j, sel),
            "model_mean_truncation": model_mean(n_o, pt, sel),
            "model_mean_rounding": model_mean(n_o, pr, sel),
        }
    # method C: censored likelihood over all values, sigma nominal and profiled
    g0, g1, gs = CONFIG["exploratory_sigma_factor_grid"]
    grid = np.round(np.arange(g0, g1 + gs / 2, gs), 6)
    prof = {}
    for q in ("trunc", "round"):
        lls = [loglik(j, model_pmf(sig * f, q)) for f in grid]
        b = int(np.argmax(lls))
        prof[q] = {"sigma_factor": float(grid[b]), "loglik": lls[b]}
    ll_t, ll_r = loglik(j, pt), loglik(j, pr)
    n_all = float(j.sum())
    with np.errstate(invalid="ignore"):
        curve = (j * DIFF).sum(1) / n_o
    return {
        "mean_by_original_value": [None if math.isnan(v) else float(v) for v in curve],
        "count_by_original_value": n_o.astype(int).tolist(),
        "mean_per_channel_in_mask": (ch_sum / ch_n).tolist(),
        "sd_expected_truncated_gaussian": math.sqrt(sig**2 + 1 / 12),
        "masks_observed_and_model": masks,
        "likelihood_C": {
            "loglik_truncation_nominal": ll_t,
            "loglik_rounding_nominal": ll_r,
            "loglik_difference_per_value_nominal": (ll_t - ll_r) / n_all,
            "profiled": prof,
            "loglik_difference_per_value_profiled": (
                prof["trunc"]["loglik"] - prof["round"]["loglik"]
            )
            / n_all,
            "observed_cells_with_model_prob_below_1e-300": {
                q: int(((j > 0) & (p < 1e-300)).sum())
                for q, p in (("trunc", pt), ("round", pr))
            },
        },
    }


# ---------------------------------------------------------------- driver


def git(*args):
    r = subprocess.run(["git", "-C", str(HERE), *args], capture_output=True, text=True)
    return r.stdout.strip()


def prereg_commit():
    """The pushed commit that holds the pre-registration, or exit."""
    dirty = git("status", "--porcelain", "--", *PREREG_FILES)
    if dirty:
        sys.exit(f"pre-registration files changed since commit:\n{dirty}")
    commit = git("log", "-1", "--format=%H", "--", *PREREG_FILES)
    if not commit:
        sys.exit("pre-registration is not committed")
    if not git("branch", "-r", "--contains", commit):
        sys.exit(
            f"pre-registration commit {commit[:12]} is not on any remote branch: push it"
        )
    return commit


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def per_severity(x, c, s, tag):
    """Primary, descriptive and exploratory numbers for one severity (cached per commit)."""
    path = CACHE / tag / f"severity_{s}.json"
    if path.exists():
        return json.load(open(path))
    cs = severity_block(c, s)
    prim = estimate(*image_sums(x, cs, mask_primary))
    full = estimate(*image_sums(x, cs, mask_all))
    outc = estimate(*image_sums(x, cs, mask_outcome))
    symm = estimate(*image_sums(x, cs, mask_symmetric))
    j = joint_counts(x, cs)
    total = N * 32 * 32 * 3
    row = {
        "severity": s,
        "sigma_0_1": SIGMA[s],
        "sigma_levels": 255 * SIGMA[s],
        "images": N,
        "channel_values": total,
        "included": prim["n_values"],
        "excluded_share": 1 - prim["n_values"] / total,
        **{k: prim[k] for k in ("mean", "se", "ci95", "sd", "mean_abs")},
    }
    out = {
        "primary": row,
        "all_pixels": full,
        "outcome_mask": outc,
        "symmetric_A": symm,
    }
    out["exploratory"] = exploratory(x, cs, s, j)
    out["joint_counts"] = j.tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(path, "w"))
    return out


def fmt(v, nd=4):
    return f"{v:.{nd}f}"


def data_verified():
    """MD5 of both archives matched and the structure check passed, or exit."""
    if not FETCH_RECORD.exists():
        sys.exit("no data/fetch_record.json: run src/cn_fetch.py first")
    rec = json.load(open(FETCH_RECORD))
    for key in ("cifar10", "cifar10c"):
        r = rec.get(key, {})
        if r.get("md5_actual") != CONFIG[key]["md5"]:
            sys.exit(f"{key}: md5 not verified ({r.get('md5_actual')}): stop")
    st_path = RESULTS / "structure.json"
    if not st_path.exists():
        sys.exit("no results/structure.json: run src/cn_inspect.py first")
    st = json.load(open(st_path))
    ok = (
        st["gaussian_noise"]["shape"] == [5 * N, 32, 32, 3]
        and st["gaussian_noise"]["dtype"] == "uint8"
        and st["labels"]["shape"] == [5 * N]
        and all(st["labels_per_severity_equal_test_labels"].values())
    )
    if not ok:
        sys.exit("structure check failed: see results/structure.json; stop")
    return rec


def main():
    commit = prereg_commit()
    rec = data_verified()
    x, y = load_test()
    c = load_c10c("gaussian_noise")
    labels = load_c10c("labels")
    assert (
        x.shape == (N, 32, 32, 3)
        and c.shape == (5 * N, 32, 32, 3)
        and c.dtype == np.uint8
    )
    stamp = {
        "preregistration_commit": commit,
        "analysis_commit": git("rev-parse", "HEAD"),
        "gaussian_noise_sha256": sha256(C10C / "gaussian_noise.npy"),
        "fetch_record": rec,
    }
    RESULTS.mkdir(exist_ok=True)

    corr, ok = correspondence(x, y, c, labels)
    json.dump({**stamp, **corr}, open(RESULTS / "correspondence.json", "w"), indent=1)
    if not ok:
        sys.exit(
            f"correspondence gate {corr['status']}: see results/correspondence.json; "
            "no primary run. Report to the team; do not exclude, reorder or re-threshold."
        )

    per = {s: per_severity(x, c, s, stamp["analysis_commit"][:12]) for s in SEVERITIES}
    rows = [per[s]["primary"] for s in SEVERITIES]
    v = verdict(rows)
    json.dump(
        {**stamp, "verdict": v, "rows": rows},
        open(RESULTS / "primary.json", "w"),
        indent=1,
    )
    cols = ["severity", "sigma_0_1", "images", "channel_values", "included",
            "excluded_share", "mean", "se", "ci95", "sd", "mean_abs", "p_tost",
            "p_holm", "within_bounds", "description"]  # fmt: skip
    with open(RESULTS / "primary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow(
                [r[k] if k != "ci95" else f"{r[k][0]:.6f};{r[k][1]:.6f}" for k in cols]
            )
    with open(RESULTS / "all_pixels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["severity", "n_values", "mean", "sd", "mean_abs",
                    "outcome_mask_n", "outcome_mask_mean"])  # fmt: skip
        for s in SEVERITIES:
            a, o = per[s]["all_pixels"], per[s]["outcome_mask"]
            w.writerow([s, a["n_values"], a["mean"], a["sd"], a["mean_abs"],
                        o["n_values"], o["mean"]])  # fmt: skip
    expl = {str(s): {**per[s]["exploratory"], "outcome_mask": per[s]["outcome_mask"],
                     "symmetric_A": per[s]["symmetric_A"]} for s in SEVERITIES}  # fmt: skip
    with gzip.open(RESULTS / "joint_counts.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["severity", "original", "corrupted", "count"])
        for s in SEVERITIES:
            jj = np.array(per[s]["joint_counts"])
            for o, y in zip(*np.nonzero(jj)):
                w.writerow([s, int(o), int(y), int(jj[o, y])])
    json.dump({**stamp, "label": "EXPLORATORY", "per_severity": expl},
              open(RESULTS / "exploratory.json", "w"))  # fmt: skip

    lines = [
        f"pre-registration commit {commit}",
        f"primary: mean signed difference, original value in [{LO}, {HI}], int16, levels",
        "",
        "sev  sigma   included   excl.   mean      SE       95% CI               SD"
        "      MAD     p(TOST)  p(Holm)  result",
    ]
    for r in rows:
        lines.append(
            f"{r['severity']:>3}  {r['sigma_0_1']:.2f}  {r['included']:>9}  "
            f"{r['excluded_share']:.3f}  {fmt(r['mean'])}  {fmt(r['se'])}  "
            f"[{fmt(r['ci95'][0])}, {fmt(r['ci95'][1])}]  {fmt(r['sd'], 3)}  "
            f"{fmt(r['mean_abs'], 3)}  {r['p_tost']:.2e} {r['p_holm']:.2e}  {r['description']}"
        )
    lines += ["", f"VERDICT (pre-registered rule): {v}", "", "descriptive, all values:"]
    for s in SEVERITIES:
        a = per[s]["all_pixels"]
        lines.append(f"{s:>3}  n {a['n_values']}  mean {fmt(a['mean'])}  "
                     f"SD {fmt(a['sd'], 3)}  MAD {fmt(a['mean_abs'], 3)}")  # fmt: skip
    lines += [
        "",
        "EXPLORATORY (no test): observed mean and model means (Gaussian, nominal sigma)",
    ]
    for s in SEVERITIES:
        e = per[s]["exploratory"]
        for name, m in e["masks_observed_and_model"].items():
            lines.append(
                f"{s:>3}  {name:<14} n {m['n_values']:>9}  observed {fmt(m['observed_mean'])}"
                f"  truncation {fmt(m['model_mean_truncation'])}"
                f"  rounding {fmt(m['model_mean_rounding'])}"
            )
        c = e["likelihood_C"]
        lines.append(
            f"{s:>3}  SD in mask {fmt(per[s]['primary']['sd'], 3)} (expected "
            f"{fmt(e['sd_expected_truncated_gaussian'], 3)})  per channel "
            f"{', '.join(fmt(m) for m in e['mean_per_channel_in_mask'])}  dLL/value nominal "
            f"{c['loglik_difference_per_value_nominal']:.5f}, profiled "
            f"{c['loglik_difference_per_value_profiled']:.5f} (sigma factors "
            f"{c['profiled']['trunc']['sigma_factor']}, {c['profiled']['round']['sigma_factor']})"
        )
    text = "\n".join(lines)
    (RESULTS / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
