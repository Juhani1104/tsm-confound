# Pre-registration: CIFAR-10-C Gaussian noise and uint8 truncation (P3 Phase 2, work A)

Revision 4, 2026-12-20, after the first SMOKE run and still before any pixel analysis of CIFAR-10-C. The first SMOKE run stopped in T6 with a division by zero in the TOST when SE = 0 (`records/smoke_run1_failed/`). The research team approved the fix (option A) at Checkpoint 2. This revision:

- defines the TOST p-value at SE = 0 as its limit as SE → 0⁺, and makes invalid input an error (section 6);
- adds fixed-input boundary tests TB1–TB9 (section 7);
- adds a post-SMOKE SE-calibration diagnostic (`SE_CALIBRATION.md`), which is not confirmatory;
- records the procedure (section 12).

The primary metric, the mask, the bounds, the SE estimator, Holm, α and the SUPPORTED rule are unchanged. For SE > 0 the TOST is computed exactly as before.

Revision 3, 2026-12-19, at final approval. It changes only the wording of the `nn_ambiguity` class and of `T_s` (section 4), and it adds the record of procedural deviations before the push (section 11). No method, threshold or rule changed.

Revision 2, 2026-12-19, after the conditional approval of Revision 1 and still before any pixel analysis. It changed no primary definition, threshold or decision rule. It:

- separated nearest-neighbour ambiguity from arrangement errors in the correspondence gate (section 4), keeping the strict stop;
- reworded the descriptive labels so that they describe the observed mean, not a mechanism, and stated what ±0.1 means (section 6);
- spelled out the TOST, Holm and SE computations (section 6);
- recorded that the CIFAR-10-C data are not yet verified (section 3).

The history of versions is summarized in `REVISION_HISTORY.md`. The earlier snapshots and diffs are in Git history (commit `7cbb04b`, `revisions/`).

Revision 1, 2026-12-19, after the Checkpoint 1 mathematical review and still before any pixel analysis. The review changed no primary definition, threshold or decision rule. It made the derivation of −0.5 exact (section 2), corrected the residual-clipping bound (1.8e-4 → 2.2e-4, a missing `Q(z)` term), added the comparison of the outcome mask and of methods A, B and C (section 5), and replaced the exploratory likelihood with a censored one that models clipping (section 8). The original version (v0) is in Git history; see `REVISION_HISTORY.md`.

Written 2026-12-19 on the lab machine, before any pixel of the official CIFAR-10-C data was analysed. Until this file is committed and pushed, only the following had been done with the data: download, md5 check, and reading of `.npy` headers, array shapes, dtypes and labels (`src/cn_inspect.py`). The analysis script refuses to run until this file, `src/cn_analyze.py` and `config.json` are committed unchanged and the commit is on a remote branch.

The same rules are repeated at the top of `src/cn_analyze.py`, following the convention of `src/bt_tool_matrix.py`.

## 1. Question

Does the official CIFAR-10-C Gaussian noise corruption carry a systematic negative pixel-intensity bias because its float values were truncated, not rounded, when converted to uint8?

## 2. Why this is expected (from the source; see `SOURCE_ANALYSIS.md`)

`make_cifar_c.py` (hendrycks/robustness, commit `8190fe3`, lines 130–134 and 456–461) computes, in float64,

    v = clip(o/255 + N(0, c), 0, 1) * 255

for each CIFAR-10 test image `o`. It then stores `y = np.uint8(v)`, and NumPy's float-to-uint8 cast drops the fraction, so `y = floor(v)`. Write `e = 255·n` for the noise in levels, with `e ~ N(0, σ²)` and `σ = 255c`. The std at severity 1..5 is c = 0.04, 0.06, 0.08, 0.09, 0.10, that is σ = 10.2, 15.3, 20.4, 22.95, 25.5 levels.

**Exact expectation without clipping.** The original value `o` is an integer, so `floor(o + e) − o = floor(e)`. For every non-integer `e`, `floor(e) + floor(−e) = −1`, so this holds almost surely for continuous noise. The noise is symmetric, so `floor(e)` and `floor(−e)` have the same distribution. Taking expectations gives `2·E[floor(e)] = −1`, that is

    E[y − o] = −0.5   exactly,

for any `o` and any symmetric continuous noise, with no approximation. With rounding to nearest instead, `round(e) = −round(−e)` almost surely, so `E[y − o] = 0` exactly.

The float64 arithmetic `(o/255 + n)·255` differs from `o + e` by about 1e-13. That matters only when `o + e` falls within 1e-13 of an integer, an event of probability about 1e-14 per value.

**Clipping** breaks the identity: draws with `o + e < 0` are stored as 0 and draws with `o + e ≥ 255` as 255. Section 5 handles this.

This is a hypothesis about the **released file**, not a known fact. The script in the repository might not be exactly the one that produced the file, and nothing in the data proves which quantizer was used. The analysis measures what is in the file.

## 3. Data

| Item | Value |
|---|---|
| Corrupted | `CIFAR-10-C/gaussian_noise.npy` and `labels.npy` from `CIFAR-10-C.tar`, Zenodo record 2535967 (DOI 10.5281/zenodo.2535967), size 2,918,471,680 bytes, md5 `56bf5dcef84df0e2308c6dcbcbbd8499` as listed by Zenodo |
| Original | `test_batch` of `cifar-10-python.tar.gz`, md5 `c58f30108f718f92721af3b95e74349a` as published on the CIFAR-10 page |
| Layout | row `(s−1)·10000 + i` of `gaussian_noise.npy` is severity `s` (1..5) of test image `i` (0..9999). Per the generating loop, severity is the outer loop and images the inner one, in `test_batch` order |
| Pixels | test image `i` = `test_batch` row `i`, reshaped `(3, 32, 32)` and transposed to `(32, 32, 3)`, the same as torchvision's `CIFAR10.data[i]` |

If an md5 does not match, nothing is analysed and the mismatch is reported.

**Verification status when this file was committed.**

- CIFAR-10 archive: md5 verified, `c58f3010…` expected and found.
- Official code: pinned commit checked out, sha256 verified.
- CIFAR-10-C: the download from Zenodo was still in progress (Zenodo was serving about 12 KB/s), so its **md5 and the structure check of section 4 had not been done**.

`src/cn_analyze.py` refuses to run until both md5 values in `data/fetch_record.json` match `config.json` and `results/structure.json` (written by `src/cn_inspect.py`) shows the expected shapes, dtypes and labels. The verification result is recorded in the experiment report, with its date.

## 4. Correspondence gate (runs before the primary metric; failing it stops the analysis)

The gate **passes** only if both of the following hold:

1. `labels.npy` has 50,000 entries, and each block of 10,000 equals the test labels in order.
2. For each severity, every corrupted image `(s, i)` has as its nearest original, among all 10,000 test images, either image `i` itself or an image that is pixel-identical to image `i`. Images are compared on 4×4 average-pooled pixels (8×8×3 = 192 features) with squared Euclidean distance.

Anything else **fails** the gate. The run then stops before the primary metric is computed and the failure is reported to the team. No image is excluded, no data are reordered and no threshold is relaxed to make the gate pass. Only the team decides what happens next.

A failure can have two very different causes, and the report keeps them apart:

- **Nearest-neighbour ambiguity.** Another original, typically a near-duplicate, is closer than the image's own original, while the distance to the own original is still what correct pairing would produce. The observed distance is compatible with correct pairing, but that does not confirm the pairing is correct.
- **Arrangement error.** The stored image is not a noisy copy of test image `i`.

To tell them apart, every corrupted image's distance to its own original, `δ_own`, is compared with what correct pairing allows. Each pooled feature is a mean of 16 differences, each with variance at most `σ² + 1/12` and mean in [−1, 0]. Therefore

    E[δ_own] ≤ 192 · ((σ² + 1/12)/16 + 1)

The SD of this sum is about `E·√(2/192)` ≈ 0.1·E (normal approximation). The threshold `T_s = 1.5 × 192 · ((σ² + 1/12)/16 + 1)` is therefore roughly 5 SD above what a correct pair produces, and clipping only lowers it. **`T_s` is an approximate diagnostic threshold, not a strict probability guarantee.** It rests on a variance bound and a normal approximation. It is only used to describe mismatches.

Each mismatch that is not pixel-identical is classified:

- `nn_ambiguity`: `δ_own ≤ T_s`. The observed distance is compatible with the hypothesis of correct pairing, but this does **not** confirm that the pairing is correct, and another original is closer.
- `arrangement_suspect`: `δ_own > T_s`. The stored image does not look like a noisy copy of its own original.

The gate status is reported as one of:

- *PASSED*;
- *FAILED: nearest-neighbour ambiguity only*;
- *FAILED: labels or arrangement suspected*.

The second and the third both stop the analysis. The classification helps the team decide, and it never decides on its own.

For every severity the report also gives:

- the number of images whose own-pair distance exceeds `T_s`, whether or not they are mismatches;
- the median and maximum own-pair distance;
- the nearest index of every mismatch;
- the best/second-best distance ratio.

A shift or permutation would show up as many own-pair distances above `T_s`.

Label agreement alone cannot show that images correspond, because 10% of all images share any given label. The distance checks can: Gaussian noise with std ≤ 25.5 levels averages down to ≤ 6.4 levels per pooled feature, far below typical differences between distinct images. Their limit is that they cannot distinguish pixel-identical originals. Near-duplicates are exactly the case the ambiguity class describes.

## 5. Primary metric (one, the same for all five severities)

**Mean signed pixel-intensity difference**, per severity `s`:

    D_s = Σ (c − o) / n   over every channel value whose original value o satisfies 102 ≤ o ≤ 153

- `c` is the corrupted value and `o` the original value. Both are cast to int16 before subtracting, because uint8 subtraction would wrap around. The unit is one 8-bit level (0–255).
- The sum and the count `n` run over all 10,000 images × 32 × 32 × 3 channel values that pass the mask. Each channel value counts once, and images are not weighted.

### Clipping exclusion: the primary mask

The file holds only the final uint8 values. The pre-clipping values and the noise realization are not available: the generating script sets no random seed, so the noise cannot be regenerated. No method can therefore identify every clipping event exactly. The primary mask is an approximation fixed in advance.

**Definition.** A channel value is included if and only if

    M(o) = 1  ⇔  102 ≤ o ≤ 153.

`M` is a function of the original value `o` only. It never looks at the corrupted value `y`, and it is the same for all severities.

**Why the mask does not select on the noise.** The original `o` is fixed before the noise is drawn, and `e` is drawn independently of `o` (`np.random.normal`, one draw per channel value). Hence `e` is independent of `M(o)`, and

    E[y − o | o, M(o) = 1] = E[y − o | o] =: h(o).

The mask chooses which values of `o` enter. It never removes some noise draws and keeps others. This is the difference from the outcome mask below.

**h(o) with clipping, exact.** Under truncation, `y − o = g(e)` with

- `g(e) = floor(e)` for `−o ≤ e < 255 − o`;
- `g(e) = −o` for `e < −o` (stored 0);
- `g(e) = 255 − o` for `e ≥ 255 − o` (stored 255).

So `h(o) = −0.5 + B₋(o) + B₊(o)`, where:

- `B₋(o) = E[(−o − floor(e))·1{e < −o}] ≥ 0`. Since `floor(e) > e − 1`, it satisfies `0 ≤ B₋ ≤ σ·(φ(z) − z·Q(z)) + Q(z)` with `z = o/σ`.
- `B₊(o) = E[(255 − o − floor(e))·1{e ≥ 255 − o}] ≤ 0`, and `|B₊| ≤ σ·(φ(z') − z'·Q(z'))` with `z' = (255 − o)/σ`.

`φ` and `Q` are the standard normal density and upper tail. Both bounds are largest at the edges of the mask (`o` = 102 and `o` = 153, so `z = z'` = 102/σ):

| severity | σ (levels) | 102/σ | upper bound on B₋ | upper bound on \|B₊\| | P(clipped), worst value in mask |
|---|---|---|---|---|---|
| 1 | 10.20 | 10.0 | 1.5e-23 | 7.6e-24 | 7.6e-24 |
| 2 | 15.30 | 6.67 | 4.2e-11 | 2.9e-11 | 1.3e-11 |
| 3 | 20.40 | 5.00 | 1.4e-6 | 1.1e-6 | 2.9e-7 |
| 4 | 22.95 | 4.44 | 2.5e-5 | 2.1e-5 | 4.4e-6 |
| 5 | 25.50 | 4.00 | 2.1e-4 | 1.8e-4 | 3.2e-5 |

The expectation of `D_s`, a weighted mean of `h(o)` over the included values, is therefore −0.5 within 2.2e-4 at every severity. The rounding counterpart is 0 within the same order of magnitude. Evaluated numerically from these formulas, with every `o` in the mask weighted equally, it is −0.500000 (truncation) and 0.000000 (rounding) at severities 1–4, and −0.499996 and 0.000000 at severity 5. The Gaussian form of the noise is used only for these bounds. For any symmetric noise the exact −0.5 of section 2 holds, and the bound becomes `E[(|e| − 102)₊] + P(|e| > 102)`.

**Same pixels for every severity.** Every severity is measured on exactly the same channel values, so differences between severities cannot come from different pixel sets. 102 = 4 × 25.5 is four nominal std at the strongest severity. Severity-specific margins (4 std each) were rejected for that reason.

**What the mask costs.** It selects image content: only mid-grey channel values are measured (52 of the 256 possible values). Since `h(o)` is the same for every `o` in the mask (above), this selection cannot move the expectation. But the result describes mid-range values. It is not, by itself, a statement about values near 0 or 255, where clipping dominates. The number of included values is not known until the analysis runs. It is reported, not chosen.

### Why not the outcome mask (the selection bias raised in the Checkpoint 1 review)

The outcome mask keeps a value if `1 ≤ y ≤ 254`. Every such value is certainly unclipped: `y` in 1..254 means `v` was in [1, 255). But the mask conditions on the noise. For a given `o`, it keeps `e` only in `[1 − o, 255 − o)`. That interval is symmetric about −0.5 only when `o` = 127.5. For a dark `o` it keeps every positive draw but cuts the negative ones, so

    E[y − o | o, 1 ≤ y ≤ 254] ≠ −0.5   under truncation, and ≠ 0 under rounding.

Evaluated from the formulas at severity 5:

| original value | 2 | 30 | 60 | 100 | 128 | 155 | 200 | 240 | 253 |
|---|---|---|---|---|---|---|---|---|---|
| truncation | +19.22 | +5.61 | +0.21 | −0.49 | −0.50 | −0.50 | −1.51 | −12.36 | −19.59 |
| rounding | +19.40 | +5.95 | +0.68 | +0.01 | 0.00 | −0.01 | −1.05 | −12.10 | −19.40 |

Averaged over a uniform distribution of `o` the two sides cancel only partly: −0.457 to −0.484 under truncation, depending on severity. For CIFAR-10's actual distribution of values, which is not symmetric about 127.5, the average could be pushed either way. The outcome mask is therefore reported only as exploratory, together with its model correction (method B below).

### Methods compared in the Checkpoint 1 review

Each method was derived from the formulas above. The model values were evaluated numerically with no data and no random samples. Only one method is primary.

**Primary: original-value mask `M(o)`.**

- Prediction stays unbiased: yes. Truncation −0.5 and rounding 0, both within 2.2e-4.
- Depends on Gaussian noise: only through the bound on residual clipping. Exactness needs only symmetric, continuous noise.
- Separates truncation from rounding fairly: yes, −0.5 against 0 for every `o`.
- Excludes too much: about 80% of values (all outside 102..153). Millions of values remain per severity.
- Easy to verify independently: yes. It is one inequality on `o` and a mean.
- Suitable as the single primary: yes.

**A: symmetric truncation-centred mask.** Keep `d = y − o` only when `−K−1 ≤ d ≤ K` with `K = min(o − 2, 254 − o) ≥ 0`. Under truncation this keeps `e` in the symmetric interval `[−K−1, K+1)`, which by the pairing argument gives exactly −0.5 for every `o`. Every kept `y` is in 1..254, so nothing kept was clipped.

- Prediction stays unbiased: truncation −0.5 exactly, for any symmetric noise. Under rounding the same `d` range keeps `e` in `[−K−1.5, K+0.5)`, which is not symmetric about 0. The rounding prediction is then negative: −0.03 (severity 1) to −0.10 (severity 5) for a uniform `o`, and close to −0.5 for `o` near 0 or 255 (e.g. −0.48 at `o` = 10, −0.45 at `o` = 240, severity 5).
- Depends on Gaussian noise: not for the truncation value. Yes for the rounding value.
- Separates truncation from rounding fairly: no. Near the edges both quantizers predict about −0.5, and the separation depends on the image content.
- Excludes too much: no, it keeps most values.
- Easy to verify independently: moderately. `K` and the pairing need care.
- Suitable as the single primary: no.

**B: conditional expectation correction.** For each `o` and each quantizer, compute `E[d | o, selection]` from the model, `P(y | o)` with clipping. Average it over the observed counts of each `o` and compare with the observed mean under the same selection. This applies to the outcome mask and to A.

- Prediction stays unbiased: only if the model is exact. It needs the noise distribution, its exact σ and the quantizer's thresholds.
- Depends on Gaussian noise: yes, entirely, and also on σ. A wrong σ shifts the edge corrections, which reach ±19 levels.
- Separates truncation from rounding fairly: yes, if the model holds.
- Excludes too much: no.
- Easy to verify independently: harder. It needs the full model and numerical tails.
- Suitable as the single primary: no.

**C: distribution-level likelihood comparison.** The censored model, with every row normalized over y = 0..255:

- truncation: `P(y=0|o) = Φ((1−o)/σ)`, `P(y=k|o) = Φ((k+1−o)/σ) − Φ((k−o)/σ)` for k = 1..254, `P(y=255|o) = 1 − Φ((255−o)/σ)`;
- rounding: the same with every threshold moved by −0.5.

It needs no mask, because clipping is in the model. The log-likelihood difference per value is compared at the nominal σ, and with σ profiled separately for each quantizer over 0.90–1.10 × nominal in steps of 0.001.

- Prediction stays unbiased: it gives no mean at all. It compares the fit of two models.
- Depends on Gaussian noise: yes. Profiling σ protects against a wrong σ but not against a wrong distribution shape.
- Separates truncation from rounding fairly: yes under the model. It is the most powerful of the four, since it uses every value.
- Excludes too much: no.
- Easy to verify independently: moderately. It needs a careful tail computation.
- Suitable as the single primary: no. It does not measure the bias in levels, and it rests on the model.

**Decision.** The primary mask already solves the problem raised in the review, because it never conditions on the noise. It is kept unchanged. A, B and C are added as exploratory analyses (section 8). They can support or question the primary, but they never replace it or change the verdict.

## 6. Prediction and decision rule ("approximately −0.5")

**Prediction:** `D_s` lies within **[−0.6, −0.4]** for every severity `s` = 1..5.

**Uncertainty.** `D_s` is a ratio of sums over images. Its standard error is the image-clustered (ratio estimator) SE:

    r_i = S_i − D_s · n_i
    SE² = G/(G−1) · Σ_i r_i² / (Σ_i n_i)²

Here `S_i` and `n_i` are the sum and the count of image `i`, and `G` = 10,000. Images with `n_i` = 0 contribute `r_i` = 0 and still count in `G`. Clustering by image allows for any within-image dependence. The generating code draws independent noise per channel value, so this SE is expected to be close to, and not smaller than, the naive one.

**Test, per severity.** The test is an equivalence test (TOST) with two one-sided z-tests:

- `p_lo = 1 − Φ((D_s + 0.6)/SE)` tests H0: mean ≤ −0.6.
- `p_hi = Φ((D_s + 0.4)/SE)` tests H0: mean ≥ −0.4.
- `p_s = max(p_lo, p_hi)`.

**SE = 0** (Revision 4). Each one-sided p-value is replaced by its limit as SE → 0⁺:

- `p_s` = 0 if `D_s` lies strictly inside (−0.6, −0.4);
- `p_s` = 0.5 if `D_s` equals −0.6 or −0.4;
- `p_s` = 1 if `D_s` lies outside [−0.6, −0.4].

A negative SE, or a non-finite `D_s` or SE, is an error that stops the analysis. It is never handled silently. This case was found by SMOKE T6, where a deterministic shift of exactly −1 has SE = 0. It is not expected on the real data.

**Multiplicity.** Holm step-down over the five `p_s`, at family-wise α = 0.05.

**Verdict.**

- **SUPPORTED** if all five severities are rejected after Holm: every `D_s` is shown to lie within [−0.6, −0.4].
- **NOT SUPPORTED** otherwise. Each severity that is not within bounds is then described by its 95% interval `D_s ± 1.96·SE`. These labels are descriptive, not additional tests, and they describe the observed mean only, not how it was produced:
  - *inside [−0.1, 0.1]*: **the observed mean difference is equivalent to zero** within ±0.1. Rounding to nearest would predict this, but other mechanisms could produce it too.
  - *95% CI entirely outside [−0.6, −0.4]*: the observed mean difference is not within the predicted range.
  - *neither*: inconclusive.

**Why ±0.1.** Under the mechanism the expected deviation from −0.5 is below 2.2e-4 level (section 5). The expected SE is of the order 0.01 or smaller. The order is σ/√n with millions of values per severity, and the exact `n` is not looked at before the push. A tolerance of ±0.1 absorbs sampling error and the residual clipping many times over. It still cleanly separates truncation (−0.5) from rounding (0) and from a double truncation or a full-level offset (−1).

**What ±0.1 is and is not.** ±0.1 level is a tolerance fixed in advance for **validating a quantization mechanism**: it asks whether the file behaves like the truncating code. It is not a threshold of practical importance. It says nothing about whether a shift of this size, or of 0.5 level, matters for a model's accuracy or robustness, which this study does not measure.

**The computation, stated exactly.**

- *Ratio estimator.* `D_s = Σ_i S_i / Σ_i n_i` pools all included channel values of all images. Every channel value has the same weight, so an image counts in proportion to its number of included values `n_i`. It is **not** the mean of the per-image means `S_i / n_i`, which would weight every image equally. The two differ whenever `n_i` varies and the per-image means are not all equal. Images with `n_i` = 0 do not enter `D_s`.
- *Its SE.* `D_s` is a ratio of two sums over images. The image-clustered SE is the linearized (delta-method) variance of a ratio estimator with images as clusters, `r_i = S_i − D_s·n_i`, `SE² = G/(G−1)·Σ_i r_i² / (Σ_i n_i)²`. Here `r_i` is image `i`'s contribution to the estimating equation `Σ_i (S_i − D·n_i) = 0`, so this is the variance of the count-weighted estimator actually used, not of a mean of image means. It allows any dependence among the values of one image and assumes independence between images. `G` = 10,000 counts every image. Images with `n_i` = 0 have `r_i` = 0 and add nothing to the sum, only to `G/(G−1)`, which changes SE by a factor of at most 1.00005.
- *TOST.* For each severity, `p_s = max(p_lo, p_hi)`, the larger of the two one-sided p-values. `D_s` is shown to be within [−0.6, −0.4] at level α only if both one-sided tests reject.
- *Holm.* It is applied to the five `p_s`, the TOST p-values, and to nothing else: `adj_(k) = max_{j≤k} min(1, (5 − j + 1)·p_(j))` over the ascending order, rejecting where `adj ≤ 0.05`.

The tolerance, mask, metric, test, α and severities are fixed. None of them will be changed after the data are analysed. A result outside the prediction is reported as it is.

## 7. Order of work and SMOKE

1. This file, the analysis script and the configuration are committed and pushed. Local and remote commit hashes are checked.
2. `src/cn_smoke.py` runs on **synthetic data only**: random uint8 images (uniform, and a second set skewed towards dark values), seed 20261219, corrupted with the formula of `make_cifar_c.py`. It checks twelve things (T1–T12 in the script):
   - truncation against rounding;
   - signed subtraction;
   - the exact mask;
   - detection of a known −0.5 bias and of a known zero bias;
   - a known −1 shift;
   - severity indexing;
   - that the correspondence gate catches swapped images and shifted labels;
   - method C prefers the quantizer that made the data and recovers σ within 1%;
   - method A is centred on −0.5 under truncation;
   - method B's model means match the observed outcome-mask means for both quantizers on dark-skewed images;
   - the model mean of the primary mask is −0.5 and 0 within 3e-4.

   Revision 4 order: if any of T1–T12 fails, the script stops after writing `results/smoke.json`. Otherwise it runs the fixed-input TOST boundary tests TB1–TB9 (`src/cn_tost_test.py`), and stops if any of them fails. Only then does it write the mechanism table. T1–T12, their seed and the order of random draws are those of Revision 3.

   After that, the post-SMOKE SE-calibration diagnostic (`SE_CALIBRATION.md`, `src/cn_se_calibration.py`) runs on synthetic data. It is labelled as a diagnostic, it is not confirmatory and it has no pass/fail threshold.

   It also writes a mechanism table: pre-quantization, truncated and rounded means, with and without clipping, under the primary mask, the outcome mask, method A and no mask, for both synthetic sets. Outcome-based masks select each quantizer on its own stored values. That table is labelled *mechanism validation / exploratory* and is never mixed with results on CIFAR-10-C.
3. If SMOKE finds a bug, the bug and the fix are recorded. If the fix touches the primary metric, the mask, the test or the decision rule, the work stops for a new approval.
4. Then `src/cn_analyze.py`: the gate, then the primary metric.

## 8. Descriptive and exploratory outputs (no test, never replace the primary)

**Descriptive, per severity:**

- Severity, images, total channel values (3,072,000), values included, share excluded.
- `D_s`, its SE and its 95% interval.
- SD and mean absolute difference within the mask.
- Mean, SD and mean absolute difference over **all** channel values, clipping included.

**Exploratory, per severity (no test):**

- Mean difference by original value 0..255.
- Mean difference per RGB channel within the primary mask.
- SD within the mask against `sqrt((255·c)² + 1/12)`, a consistency check of the nominal noise level against the released file.
- **Outcome mask** `1 ≤ y ≤ 254`: the observed mean with its image-clustered SE, and the model means under truncation and rounding (method B).
- **Method A** (symmetric truncation-centred mask): the observed mean with its image-clustered SE, and the model means under truncation and rounding.
- **Method B** model means under truncation and rounding for the primary mask, the outcome mask, A and all values. Each is computed from the observed count of each original value and the censored Gaussian model at the nominal σ.
- **Method C**: the log-likelihood per value of all values under the censored truncation and rounding models, at the nominal σ and with σ profiled (0.90–1.10 × nominal, step 0.001), with the profiled σ factors. Also reported: the number of observed (o, y) cells to which a model gives probability below 1e-300.
- The joint table of counts of (original, stored) values per severity, `results/joint_counts.csv.gz`, from which every exploratory number can be recomputed.

Exploratory findings may suggest new questions. They do not change the verdict, and they are labelled as exploratory wherever they appear.

## 9. Scope and boundaries

- Only `gaussian_noise.npy` is analysed. Nothing is claimed for the other 18 corruptions, even those generated in the same way.
- No model is trained or evaluated. The result does not say whether the bias changes any accuracy, or whether CIFAR-10-C conclusions are affected.
- The CIFAR-10 test images and every result here are kept out of work B (cross-library blur training). They are not used for its model selection, hyperparameters, training conditions or metric design.
- Separate claims are kept apart in the report:
  1. what the released file shows;
  2. what the published source implies;
  3. what the synthetic experiment shows about the mechanism.

## 10. Planned outputs

- `results/correspondence.json`
- `results/primary.json`, `results/primary.csv`
- `results/all_pixels.csv`
- `results/exploratory.json`
- `results/summary.txt`
- `results/smoke.json`, `results/synthetic_mechanism.json`
- `results/env.json`, `results/key_numbers.json`
- `docs/fig_noise_bias.png`: `D_s` with 95% intervals for the five severities, reference lines at −0.5 and 0, and the pre-registered band
- `EXPERIMENT_REPORT.md` and `INDEPENDENT_SPEC.md`. The latter specifies the analysis for an independent re-implementation that does not look at this code.

## 11. Procedural deviations before the push

The research protocol allowed only source review, downloads, checksums, structure checks and writing code before this pre-registration was pushed. The following computations were nevertheless run on the lab machine before the push. They are recorded here so that nobody can read this file as saying that no analysis code ran before the push. **None of them read any CIFAR-10 or CIFAR-10-C pixel, none used random (synthetic) data, and none was a SMOKE check (T1–T12).** None of them was used to choose the mask, the tolerance or any other part of the design: those were fixed in v0 before any of items 3–4 below ran, and they are unchanged since.

1. **Arithmetic of the generating code** (Checkpoint 1, v0). In NumPy, `float32(k)/255·255` was cast back to uint8 for k = 0..255, once with correctly rounded division and once with multiplication by the rounded reciprocal, to emulate torchvision's `ToTensor` → `ToPILImage`. `np.uint8` was applied to three constants to confirm truncation. No analysis function was called (`SOURCE_ANALYSIS.md`, step 2).
2. **Residual-clipping bounds** (Revision 1). A standalone script evaluated `σ·(φ(z) − z·Q(z)) + Q(z)` and `P(clip)` at the mask edges for the five severities (the table in section 5). No analysis function was called.
3. **Model predictions from analysis functions** (Revision 1). `model_pmf`, `model_mean` and `CELLS` from `src/cn_analyze.py` were called with equal weight for every original value (no data). This checked that the rows of the censored model sum to 1 and produced the model values quoted in section 5:
   - −0.500000 and 0.000000 for the primary mask;
   - −0.457 to −0.484 for the outcome mask;
   - −0.03 to −0.10 for method A under rounding;
   - the per-value outcome-mask table.

   This is a limited unit-level evaluation of the exploratory model functions, not a SMOKE check and not an analysis of data.
4. **Fixed hand-computed examples for the statistics** (Revision 2). `estimate`, `tost` and `holm` from `src/cn_analyze.py` were called on fixed numbers worked out by hand:
   - three images with `(n_i, S_i)` = (2, −2), (1, 0), (0, 0), giving D = −2/3 and SE = √(4/27);
   - one TOST at D = −0.5, SE = 0.05;
   - Holm on p = (0.01, 0.04, 0.03, 0.005, 0.02).

   All matched the hand results. This is limited unit-level validation of three functions, not the full SMOKE, and it used no official or synthetic data.

The functions involved were not changed as a result of these checks. Item 2 led to a correction in the text: the residual-clipping bound was 2.2e-4, not 1.8e-4, and is recorded in `REVISION_HISTORY.md`.

## 12. Revision 4: the first SMOKE failure and its fix

**The failure.** The first SMOKE run was at commit `e6b9487a1574ad8e8c9b25c132a6c9cd7a9b1d3a` on 2026-12-19, about 22:07 +0800. T1–T5 passed. T6 stopped with `ZeroDivisionError` in `tost`: a deterministic shift of exactly −1 makes every image residual 0, so the SE is exactly 0. T7–T12 and the mechanism table did not run. The log, the traceback, the T1–T5 results and the environment are kept unchanged in `records/smoke_run1_failed/`.

**The fix, approved as option A.**

- `tost` keeps its formula for SE > 0.
- At SE = 0 it uses the limit as SE → 0⁺ (section 6).
- A negative SE, or a non-finite `D` or SE, raises `ValueError`.
- T6 is not changed. In particular, no noise was added to avoid the case.

Fixed-input tests TB1–TB9 cover:

- the interior, both bounds and both sides outside;
- invalid input;
- that the SE > 0 formula is unchanged;
- that the SE = 0 values are the limits;
- `verdict` with SE = 0 rows.

**Also in this revision.**

- `cn_smoke.py` stops after T1–T12 if any of them failed, then runs TB1–TB9.
- The post-SMOKE SE-calibration diagnostic was added (`SE_CALIBRATION.md`).
- `run/cn.sh` gained `calibrate`.
- `.gitignore` gained `!records/**/*.log`. The root `.gitignore` ignores `*.log`, and the failure record must be tracked.
- Revision 3 was kept as a snapshot with a diff (removed at finalization; still in Git history at `7cbb04b`, see `REVISION_HISTORY.md`).

**Not changed.** The primary metric, the mask, the bounds [−0.6, −0.4] and [−0.1, 0.1], the SE estimator, Holm, α, the SUPPORTED rule, the correspondence gate and T1–T12.

**Not fixed in this revision.** `src/cn_inspect.py` calls the private `numpy.lib.format._read_array_header`, which numpy 2.5.5 does not have. The structure check therefore stopped before writing `results/structure.json`, and no pixel value was read. That fix has not been approved and is not part of Revision 4. `cn_analyze.py` still refuses to run without `structure.json`.

**Procedure.** Everything above was written and committed before any test was rerun. Between the first SMOKE run and that commit, the only things executed were these:

- the background CIFAR-10-C download finished, and `cn_fetch.py` checked the md5 and extracted `gaussian_noise.npy` and `labels.npy`;
- one attempt of `cn_inspect.py`, which failed while reading the first `.npy` header (above);
- the copying and checksumming of the failure record, and the environment capture for it;
- linting (`ruff`) and byte-compilation of the changed scripts.

No SMOKE check, no boundary test, no calibration and no analysis function was run.

**Finalization (after the design freeze; no change to the design).**

- `cn_inspect.py` now reads `.npy` headers with numpy's public `read_array_header_1_0` or `read_array_header_2_0`, chosen by the file's format version. The private API it used before is gone in numpy 2.5.5. The structure checks themselves are unchanged.
- The `revisions/` snapshots and diffs were replaced by `REVISION_HISTORY.md`.
- The verbatim quotation in `SOURCE_ANALYSIS.md` is now marked `text`, so that `ruff format` cannot change it.
- Identifying information (hostname, user name, absolute paths) was removed from the documents and the failure record.

The analysis then ran under the rules of Revision 4.

