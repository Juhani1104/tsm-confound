# Pre-registration: CIFAR-10-C Gaussian noise and uint8 truncation (P3 Phase 2, work A)

Written 2026-12-19 on `xiaotu`, before any pixel of the official CIFAR-10-C data was analysed. Until this file is committed and pushed, only the following had been done with the data: download, md5 check, and reading of `.npy` headers, array shapes, dtypes and labels (`src/cn_inspect.py`). The analysis script refuses to run until this file, `src/cn_analyze.py` and `config.json` are committed unchanged and the commit is on a remote branch.

The same rules are repeated at the top of `src/cn_analyze.py`, following the convention of `src/bt_tool_matrix.py`.

## 1. Question

Does the official CIFAR-10-C Gaussian noise corruption carry a systematic negative pixel-intensity bias because its float values were truncated, not rounded, when converted to uint8?

## 2. Why this is expected (from the source; see `SOURCE_ANALYSIS.md`)

`make_cifar_c.py` (hendrycks/robustness, commit `8190fe3`, lines 130–134 and 456–461) computes, in float64,

    v = clip(o/255 + N(0, c), 0, 1) * 255

for each CIFAR-10 test image `o`. It then stores `np.uint8(v)`, and NumPy's float-to-uint8 cast drops the fraction. For every value that is not clipped, the stored value is `floor(v)`, which is on average 0.5 lower than `v`. The noise itself has mean 0, so the expected stored-minus-original difference is −0.5 level. The noise std at severity 1..5 is c = 0.04, 0.06, 0.08, 0.09, 0.10 (10.2, 15.3, 20.4, 22.95, 25.5 levels), which is wide enough that the fractional part of `v` is uniform. Its deviation from uniform is far below 1e-10.

This is a hypothesis about the **released file**, not a known fact. The script in the repository might not be exactly the one that produced the file, and nothing in the data proves which quantizer was used. The analysis measures what is in the file.

## 3. Data

| Item | Value |
|---|---|
| Corrupted | `CIFAR-10-C/gaussian_noise.npy` and `labels.npy` from `CIFAR-10-C.tar`, Zenodo record 2535967 (DOI 10.5281/zenodo.2535967), size 2,918,471,680 bytes, md5 `56bf5dcef84df0e2308c6dcbcbbd8499` as listed by Zenodo |
| Original | `test_batch` of `cifar-10-python.tar.gz`, md5 `c58f30108f718f92721af3b95e74349a` as published on the CIFAR-10 page |
| Layout | row `(s−1)·10000 + i` of `gaussian_noise.npy` is severity `s` (1..5) of test image `i` (0..9999). Per the generating loop, severity is the outer loop and images the inner one, in `test_batch` order |
| Pixels | test image `i` = `test_batch` row `i`, reshaped `(3, 32, 32)` and transposed to `(32, 32, 3)`, the same as torchvision's `CIFAR10.data[i]` |

If an md5 does not match, nothing is analysed and the mismatch is reported.

## 4. Correspondence gate (runs before the primary metric; failing it stops the analysis)

1. `labels.npy` has 50,000 entries, and each block of 10,000 equals the test labels in order.
2. For each severity, every corrupted image `(s, i)` is matched to its nearest original among all 10,000 test images. Images are compared on 4×4 average-pooled pixels (8×8×3 features) with squared Euclidean distance. The nearest original must be image `i`, or an image that is pixel-identical to image `i`.

Any other mismatch stops the run before the primary metric is computed. It is reported to the team, which decides how to proceed. Label agreement alone cannot show that images correspond, because 10% of all images share any given label. The nearest-neighbour check can: Gaussian noise with std ≤ 25.5 levels averages down to ≤ 6.4 levels per pooled feature, far below typical differences between distinct images. Its limit is that it cannot distinguish pixel-identical originals, and it is a strong but not perfect check for near-duplicates. The best/second-best distance ratio is reported for every severity so that such cases are visible.

## 5. Primary metric (one, the same for all five severities)

**Mean signed pixel-intensity difference**, per severity `s`:

    D_s = Σ (c − o) / n   over every channel value whose original value o satisfies 102 ≤ o ≤ 153

- `c` is the corrupted value and `o` the original value. Both are cast to int16 before subtracting, because uint8 subtraction would wrap around. The unit is one 8-bit level (0–255).
- The sum and the count `n` run over all 10,000 images × 32 × 32 × 3 channel values that pass the mask. Each channel value counts once, and images are not weighted.

### Clipping exclusion: the primary mask

The file holds only the final uint8 values. The pre-clipping values and the noise realization are not available: the generating script sets no random seed, so the noise cannot be regenerated. No method can therefore identify every clipping event exactly. The primary mask is an approximation fixed in advance:

- **Definition.** A channel value is included if and only if its **original** value is in [102, 153]. The mask uses the original image only, never the corrupted one.
- **Why 102.** 102 = 4 × 25.5, four nominal std at the strongest severity. For an included value to be clipped, the noise must exceed 4 std at severity 5, 4.4 std at severity 4, 5 std at severity 3, 6.7 std at severity 2 and 10 std at severity 1. The same mask is used for all severities, so every severity is measured on exactly the same channel values. Differences between severities therefore cannot come from different pixel sets.
- **Residual clipping.** Clipping still happens beyond these thresholds. Its effect on `D_s` is bounded by `σ·(φ(z) − z·Q(z))` per side, with `z` the threshold in std. At severity 5 (`z` = 4, σ = 25.5) the bound is 1.8e-4 level. At lower severities it is smaller. This is three orders of magnitude below the tolerance in section 6.
- **Selection bias.** The mask depends on the original image only, which is fixed before any noise is drawn. It is independent of the noise, so it does not select on the noise. It does select image content: only mid-grey channel values (about the middle fifth of the range) are measured. Under the truncation mechanism `D_s` does not depend on `o`, so the selection should not move `D_s`. But the result describes mid-range values and is not, by itself, a statement about values near 0 or 255, where clipping dominates.
- **Applicability to −0.5.** Within the mask the prediction of section 2 holds exactly up to the residual-clipping bound. Outside it, clipping pushes the mean towards positive values near 0 and negative values near 255, so no simple prediction exists there.

Alternatives considered and not chosen as primary:

- Severity-specific margins (4 std of each severity) would measure different pixels at different severities.
- The **outcome mask** `1 ≤ c ≤ 254` identifies exactly the values that cannot have been clipped. A stored value in 1..254 implies an unclipped `v` in [1, 255). But it conditions on the noise: near the ends of the range it removes noise draws in one direction, which biases `D_s`. It is reported as exploratory only.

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

**Multiplicity.** Holm step-down over the five `p_s`, at family-wise α = 0.05.

**Verdict.**

- **SUPPORTED** if all five severities are rejected after Holm: every `D_s` is shown to lie within [−0.6, −0.4].
- **NOT SUPPORTED** otherwise. Each severity is then described by its 95% interval `D_s ± 1.96·SE`:
  - *inside [−0.1, 0.1]*: no truncation bias, which is what rounding to nearest would give;
  - *entirely below −0.6 or entirely above −0.4*: a bias of another size;
  - *neither*: inconclusive.

**Why ±0.1.** Under the mechanism the expected deviation from −0.5 is below 0.001 level (section 5). The expected SE is of the order 0.01 or smaller. The order is σ/√n with millions of values per severity, and the exact `n` is not looked at before the push. A tolerance of ±0.1 absorbs sampling error and the residual clipping many times over. It still cleanly separates truncation (−0.5) from rounding (0) and from a double truncation or a full-level offset (−1).

The tolerance, mask, metric, test, α and severities are fixed. None of them will be changed after the data are analysed. A result outside the prediction is reported as it is.

## 7. Order of work and SMOKE

1. This file, the analysis script and the configuration are committed and pushed. Local and remote commit hashes are checked.
2. `src/cn_smoke.py` runs on **synthetic data only**: uniform random uint8 images, seed 20261219, corrupted with the formula of `make_cifar_c.py`. It checks nine things:
   - truncation against rounding;
   - signed subtraction;
   - the exact mask;
   - detection of a known −0.5 bias and of a known zero bias;
   - a known −1 shift;
   - severity indexing;
   - that the correspondence gate catches swapped images and shifted labels;
   - the likelihood comparison.

   It also writes a mechanism table: pre-quantization, truncated and rounded means, with and without clipping, under three masks. That table is labelled *mechanism validation / exploratory* and is never mixed with results on CIFAR-10-C.
3. If SMOKE finds a bug, the bug and the fix are recorded. If the fix touches the primary metric, the mask, the test or the decision rule, the work stops for a new approval.
4. Then `src/cn_analyze.py`: the gate, then the primary metric.

## 8. Descriptive and exploratory outputs (no test, never replace the primary)

**Descriptive, per severity:**

- Severity, images, total channel values (3,072,000), values included, share excluded.
- `D_s`, its SE and its 95% interval.
- SD and mean absolute difference within the mask.
- Mean, SD and mean absolute difference over **all** channel values, clipping included.

**Exploratory, per severity:**

- Mean difference by original value 0..255.
- Mean difference under the outcome mask `1 ≤ c ≤ 254`.
- Mean difference per RGB channel within the mask.
- SD within the mask against `sqrt((255·c)² + 1/12)`, a consistency check of the nominal noise level against the released file.
- The log-likelihood per value of the differences within the mask under truncated `N(0, (255c)²)` against rounded `N(0, (255c)²)`.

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
