# Independent recomputation spec: CIFAR-10-C Gaussian noise bias (P3 Phase 2, work A)

For an implementer who has **not** seen this repository's code. Write your own program from this page alone. Do not read `src/`. When you are done, compare your numbers with `results/primary.json`. The numbers count as verified only when the two agree to the tolerance in section 8.

## 1. Data and checksums

| File | Source | Check |
|---|---|---|
| `CIFAR-10-C.tar` | https://zenodo.org/records/2535967 (DOI 10.5281/zenodo.2535967) | size 2,918,471,680 bytes; md5 `56bf5dcef84df0e2308c6dcbcbbd8499` (the checksum Zenodo lists) |
| `cifar-10-python.tar.gz` | https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz | md5 `c58f30108f718f92721af3b95e74349a` (published on https://www.cs.toronto.edu/~kriz/cifar.html) |

Stop if either md5 differs. From the tar, use `CIFAR-10-C/gaussian_noise.npy` and `CIFAR-10-C/labels.npy`. From the tar.gz, use `cifar-10-batches-py/test_batch`. After the run, the sha256 of the extracted files are in `data/fetch_record.json` of the original run (self-computed, not official), so you can confirm you used the same bytes.

## 2. Arrays and indexing

- **G**: `gaussian_noise.npy`, expected shape (50000, 32, 32, 3), dtype uint8, values 0..255.
- **L**: `labels.npy`, expected shape (50000,), integer labels 0..9.
- **X**: the original test images. `test_batch` is a Python pickle (open with `encoding="bytes"`). Its key `b"data"` is a (10000, 3072) uint8 array. Reshape each row to (3, 32, 32) (channel, row, column) and transpose to (32, 32, 3). Its key `b"labels"` gives 10000 labels **Y**.
- **Severity indexing**: `C_s = G[(s−1)·10000 : s·10000]` for `s` = 1..5. `C_s[i]` is severity `s` of test image `X[i]`.

## 3. Data verification and correspondence gate (do both first; report them)

**Data verification.** Do not start until both md5 values of section 1 match, `G` has shape (50000, 32, 32, 3) and dtype uint8, and `L` has 50,000 entries.

**Gate.** Let `σ_s = 255·c_s`, with `c` = 0.04, 0.06, 0.08, 0.09, 0.10.

1. For every `s`, `L[(s−1)·10000 : s·10000]` must equal `Y` element for element.
2. Compute features by averaging 4×4 pixel blocks per channel, giving a (8, 8, 3) array flattened to 192 values, in floating point. Do this for every `X[i]` and every `C_s[i]`.
   - For each `C_s[i]`, find the `X[j]` with the smallest squared Euclidean distance.
   - Also compute `δ_own(s, i)`, the squared distance from `C_s[i]` to its own `X[i]`.
   - Let `T_s = 1.5 · 192 · ((σ_s² + 1/12)/16 + 1)`.

The gate **passes** only if step 1 holds for every `s`, and for every `(s, i)` either `j = i` or `X[j]` is pixel-identical to `X[i]`.

Classify every other mismatch. `T_s` is an approximate diagnostic threshold (a variance bound and a normal approximation), not a strict probability guarantee, and it never decides the gate.

- **nn_ambiguity** if `δ_own ≤ T_s`: the observed distance is compatible with correct pairing, which it does not confirm;
- **arrangement_suspect** if `δ_own > T_s`.

Gate status:

- **PASSED**;
- **FAILED: nearest-neighbour ambiguity only**, if every non-identical mismatch is nn_ambiguity and step 1 holds;
- **FAILED: labels or arrangement suspected**, otherwise.

Report, per severity:

- the number of images with `j = i`;
- the mismatches by class, with their `j`;
- the number of images with `δ_own > T_s`, whether matched or not;
- the median and maximum of `δ_own`;
- the maximum and median ratio of the smallest to the second-smallest distance.

If the gate fails, stop and report. Do not compute section 4, and do not exclude images, reorder data or change `T_s`.

## 4. Primary metric

For each severity `s`, and for each image `i` and channel value `k` (32·32·3 = 3072 per image):

- `o = X[i][k]` and `c = C_s[i][k]`, both converted to a signed or floating type **before** subtracting;
- `d = c − o`, in 8-bit levels;
- **mask**: include the value if and only if `102 ≤ o ≤ 153`. The mask uses the original value only, and it is the same for all severities.

Per image: `n_i` = number of included values, `S_i` = sum of `d` over the included values (`n_i` may be 0).

- `n = Σ_i n_i`
- `D_s = Σ_i S_i / n` (the primary metric)
- `r_i = S_i − D_s · n_i`
- `SE_s = sqrt( G/(G−1) · Σ_i r_i² ) / n`, with `G` = 10000 (all images, including those with `n_i` = 0)
- 95% interval: `D_s ± 1.959963984540054 · SE_s`

`D_s` is the **count-weighted** ratio estimator: every included channel value has the same weight. It is not the mean of per-image means `S_i / n_i`. `SE_s` is the linearized variance of that ratio estimator with images as clusters, so it belongs to the count-weighted `D_s`.

**Worked example** (to check an implementation's formulas, not data). Take three images with `(n_i, S_i)` = (2, −2), (1, 0), (0, 0).

- `D = −2/3`.
- `r` = (−2/3, 2/3, 0), so `Σ r² = 8/9`.
- `SE² = (3/2)·(8/9)/3² = 4/27`, so `SE = 0.3849…`.

The mean of the two defined per-image means would be −0.5. That is a different quantity, and it is not used.

**Descriptive, same mask:**

- `SD_s = sqrt( Σ d² / n − D_s² )` (population form)
- `MAD_s = Σ |d| / n`
- `excluded_share = 1 − n / 3,072,000`

**Descriptive, all values:** the same `mean`, `SD` and `MAD` with the mask replaced by "every value".

## 5. Decision rule

For each `s`, with `Φ` the standard normal CDF:

- `p_lo = 1 − Φ((D_s + 0.6) / SE_s)`
- `p_hi = Φ((D_s + 0.4) / SE_s)`
- `p_s = max(p_lo, p_hi)` (the TOST p-value: the larger of the two one-sided p-values)
- If `SE_s` = 0 (added in Revision 4), use the limit as SE → 0⁺:
  - `p_s` = 0 if −0.6 < `D_s` < −0.4;
  - `p_s` = 0.5 if `D_s` is exactly −0.6 or −0.4;
  - `p_s` = 1 otherwise.

  A negative SE, or a non-finite `D_s` or SE, is an error.

**Holm adjustment**, applied to the five TOST p-values `p_s` and to nothing else. Sort the five `p_s` ascending as `p_(1) ≤ … ≤ p_(5)`. Set `adj_(k) = max over j ≤ k of min(1, (5 − j + 1) · p_(j))`. Severity `s` is "within bounds" if its adjusted p is ≤ 0.05.

**Verdict.** SUPPORTED if all five are within bounds, otherwise NOT SUPPORTED.

For a severity that is not within bounds, report one descriptive label. The labels describe the observed mean only, not a mechanism:

- "inside [−0.1, 0.1]: observed mean difference equivalent to zero", if its 95% interval lies inside [−0.1, 0.1];
- otherwise "95% CI entirely outside [−0.6, −0.4]", if the interval lies entirely below −0.6 or entirely above −0.4;
- otherwise "inconclusive".

±0.1 is a tolerance fixed in advance for validating the quantization mechanism. It is not a threshold of practical importance for model performance.

## 6. Exploratory numbers worth cross-checking (optional; never part of the verdict)

Let `J_s[o, y]` be the number of channel values with original `o` and stored `y` in severity `s` (a 256×256 table), `N_o = Σ_y J_s[o, y]`, `d = y − o` and `σ = 255·c_s`.

- **Outcome mask.** Mean `d` over cells with `1 ≤ y ≤ 254`, plus the image-clustered SE as in section 4 with this mask.
- **Method A.** Mean `d` over cells with `K_o = min(o − 2, 254 − o) ≥ 0` and `−K_o − 1 ≤ d ≤ K_o`, plus its image-clustered SE.
- **Per channel and by value.** Mean `d` per RGB channel within the primary mask, and mean `d` for each `o` = 0..255.
- **Censored model.** For `a` = 0 (truncation) and `a` = −0.5 (rounding):

      P(0|o) = Φ((1 − o + a)/σ)
      P(k|o) = Φ((k + 1 − o + a)/σ) − Φ((k − o + a)/σ)   for k = 1..254
      P(255|o) = 1 − Φ((255 − o + a)/σ)

  Each row sums to 1. Compute differences of `Φ` in the upper tail as differences of `1 − Φ`, or the probabilities underflow.
- **Method B.** For each mask (primary, outcome, A, all), the model mean is `Σ_o N_o Σ_{y in mask} d·P(y|o) / Σ_o N_o Σ_{y in mask} P(y|o)`, for each quantizer.
- **Method C.** `LL = Σ_{o,y} J_s[o,y] · log max(P(y|o), 1e-300)` for each quantizer. Report `(LL_trunc − LL_round) / Σ J_s` at the nominal σ, and again with σ replaced by `f·σ` and `f` chosen separately for each quantizer to maximise `LL` over `f` = 0.900, 0.901, …, 1.100. Also report the chosen `f` values.

The original run writes `J_s` to `results/joint_counts.csv.gz` (columns: severity, original, corrupted, count). Build your own table from the arrays and compare it cell by cell; it must match exactly.

## 7. Output format

A JSON file with one object per severity:

```json
{"severity": 1, "images": 10000, "channel_values": 3072000, "included": n,
 "excluded_share": ..., "mean": D_s, "se": SE_s, "ci95": [lo, hi], "sd": SD_s,
 "mean_abs": MAD_s, "p_tost": p_s, "p_holm": adj_s, "within_bounds": true,
 "all_pixels": {"mean": ..., "sd": ..., "mean_abs": ...}}
```

Add a top-level `"verdict"` and the correspondence results of section 3.

## 8. Agreement criteria

The following must match **exactly**:

- the counts (`included`, `channel_values`, number of correspondence matches);
- every integer sum `Σ S_i`, if you report it;
- the verdict.

The following must agree to 1e-9 absolute (they are deterministic double-precision results; differences only reflect summation order):

- `mean`, `se`, `sd`, `mean_abs`, `ci95`;
- the p-values, relatively, where they are above 1e-300.

Report any disagreement to the research team. Neither side's numbers are used until the cause is found.
