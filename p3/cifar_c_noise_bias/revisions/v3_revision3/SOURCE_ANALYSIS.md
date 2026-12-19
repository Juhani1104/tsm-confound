# Source analysis: how CIFAR-10-C Gaussian noise is made and stored

Everything here is read from source code. Nothing is inferred from the data. Whether the released file was produced exactly this way is the question the analysis tests (`PREREGISTRATION.md`).

## Sources

| What | Where | Version |
|---|---|---|
| Generating script | https://github.com/hendrycks/robustness, `ImageNet-C/create_c/make_cifar_c.py` | repository HEAD `8190fe329f5f072a06e3a2aea02bb5dda69aed9f` (2022-08-24). The last commit touching the file is `ca360085d57889288c4143fddd8a707bbcae01bd` (2019-01-08). File sha256 `f865ae91…3a5` |
| Data release | Zenodo record 2535967, "CIFAR-10-C and CIFAR-10-P", Daniel Hendrycks, published 2019-01-09; the repository README links it as the CIFAR-10-C download | `CIFAR-10-C.tar`, md5 `56bf5dce…8499` (Zenodo) |
| CIFAR-10 loader and conversions | https://github.com/pytorch/vision, `torchvision/datasets/cifar.py`, `torchvision/transforms/functional.py` | tags `v0.2.1` (2018-04-24) and `v0.2.2` (2019-03-01); see "Version caveats" |

`src/cn_fetch.py` checks out the script at the pinned commit and verifies its sha256.

## The Gaussian noise path, step by step

Line numbers refer to `make_cifar_c.py` at `8190fe3`.

1. **Load** (line 445). `test_data = dset.CIFAR10(..., train=False)`. torchvision reads `test_batch`, reshapes it to `(10000, 3, 32, 32)` and transposes it to HWC uint8 (`cifar.py`, v0.2.2 lines 91–92).
2. **Round trip through a tensor** (lines 446, 458). `convert_img = trn.Compose([trn.ToTensor(), trn.ToPILImage()])` is applied to each image.
   - `ToTensor` returns `img.float().div(255)`: float32 (`functional.py` v0.2.2 line 60).
   - `ToPILImage` returns `pic.mul(255).byte()` (line 132). `.byte()` truncates.

   So this step is itself a float-to-uint8 truncation, applied to `float32(float32(k)/255)·255`. Under IEEE float32 arithmetic it was checked to give back `k` exactly for all `k` = 0..255. Both correctly rounded division and multiplication by the rounded reciprocal were checked. The round trip therefore changes no pixel and adds no bias, provided torch's CPU kernels follow IEEE float32. This was checked by emulation in NumPy, not by running the 2019 torch build.
3. **Noise** (lines 130–134, the whole function):

   ```python
   def gaussian_noise(x, severity=1):
       c = [0.04, 0.06, .08, .09, .10][severity - 1]

       x = np.array(x) / 255.
       return np.clip(x + np.random.normal(size=x.shape, scale=c), 0, 1) * 255
   ```

   - `np.array(PIL image)` is uint8 `(32, 32, 3)`. Dividing by `255.` gives float64.
   - Noise is drawn independently for every channel value, with std `c` on the 0..1 scale. That is 10.2, 15.3, 20.4, 22.95 and 25.5 levels for severities 1 to 5.
   - The sum is clipped to [0, 1] and multiplied by 255. The result is float64 in [0, 255], and clipped values are exactly 0.0 or 255.0.
   - `np.random.normal` is the legacy global generator. **The script never seeds it** (no `seed` anywhere in the file), so the realization cannot be reproduced.
4. **Quantization** (line 458). `cifar_c.append(np.uint8(corruption(convert_img(img))))`. `np.uint8` on a float64 array is a C cast: it truncates toward zero. For values in [0, 255] that is `floor`. A value `v` in [k, k+1) is stored as `k`. Nothing rounds before this step.
5. **Order** (lines 453–457). Severity is the outer loop (`for severity in range(1, 6)`) and images the inner one (`for img, label in zip(test_data.data, test_data.targets)`), so row `(s−1)·10000 + i` is severity `s` of test image `i`.
6. **Saving** (lines 460–461). `np.array(cifar_c).astype(np.uint8)` is already uint8, so the cast changes nothing. The array is saved as `gaussian_noise.npy` (the function's `__name__`).
7. **Labels** (lines 457, 463–464). The labels are appended in the same loop and `labels.npy` is saved after every corruption, so the file is overwritten 19 times. Each corruption runs the same loops, so every version is the same array: the test labels repeated five times. Label agreement therefore confirms the block structure and the image order only up to label classes. It does not prove image-to-image correspondence (see the correspondence gate in `PREREGISTRATION.md`).

## What the source implies for the stored values

Let `o` be an original value and `e ~ N(0, σ²)` with `σ = 255c`. The unrounded value is `v = clip(o + e, 0, 255)`, and the stored value is `floor(v)`.

- **No clipping** (0 ≤ o + e < 255). Because `o` is an integer, `stored − o = floor(o + e) − o = floor(e)`. For continuous noise, `floor(e) + floor(−e) = −1` almost surely. Since `e` is symmetric, `floor(e)` and `floor(−e)` have the same distribution, so `E[floor(e)] = −0.5` **exactly**, for every `o` and every σ. No assumption that the fractional part is uniform is needed. (An earlier draft argued from uniformity of the fractional part. That holds only approximately and is not needed.)
- **Clipped below** (o + e < 0): the value is stored as 0, which is larger than `o + e`. This pushes the mean up for small `o`.
- **Clipped above** (o + e ≥ 255): the value is stored as 255. This pushes the mean down for large `o`.
- **Prediction.** Rounding to nearest (`np.rint` or `+0.5` before the cast) would make the unclipped expectation 0 exactly, because `round(e) = −round(−e)`. Truncating twice would make it about −1.
- **Selection.** Any mask that looks at the stored value `y` (for example `1 ≤ y ≤ 254`) keeps some noise draws and drops others. For `o` away from the middle of the range it breaks the symmetry above. A mask on `o` alone does not, because `e` is independent of `o`. The consequences for the analysis are worked out in `PREREGISTRATION.md`, section 5.

For comparison, `glass_blur` (line 169) and `spatter` (line 291) also use `np.uint8(...)` or `.astype(np.uint8)` internally. Line 458 then truncates every corruption's final output, not only Gaussian noise. This study tests Gaussian noise only and makes no claim about the others. In several of them the final values may be integers already, or the bias may be masked by other operations.

## Version caveats (alternative explanations the source cannot rule out)

- **`test_data.data` / `test_data.targets`.** In torchvision v0.2.1 (the last release before the data were published) `CIFAR10` exposes `test_data` and `test_labels`, not `data` and `targets`. The `data`/`targets` attributes come from torchvision commit `fc7911c8fc` (2018-09-11, "CIFAR: permanent 'data' and 'targets' fields") and first appear in a release in v0.2.2 (2019-03). The committed script (2019-01-08) therefore ran on a torchvision build from the master branch, or was edited after the data were made. Either way, the published script may differ from the one that generated the file in ways the source cannot show. This is one reason the analysis measures the file rather than trusting the script.
- **NumPy cast semantics.** Float-to-uint8 casting of in-range values has truncated toward zero in all NumPy versions. Out-of-range values cannot occur here because of the clip.
- **The data release** is dated one day after the last change to the script (2019-01-08 → 2019-01-09). Zenodo lists a single version of the record, created 2019-01-09. Its `updated` field is 2020-01-20, and the API does not say what changed. The md5 checked is the one Zenodo lists today.
- **Seedless generation** means the exact noise realization is lost. The analysis can test the *average* behaviour of the quantizer but cannot reconstruct the pre-quantization values.

## Pillow's different −0.5

P3 Phase 1 (`p3/EXPERIMENT_REPORT.md`, section 3) found a −0.5 shift in Pillow's `Image.effect_noise`, caused by truncation inside Pillow's C code. CIFAR-10-C does not use `effect_noise`: its noise is NumPy's, and the only candidate truncation is the `np.uint8` cast. The two findings share a mechanism (dropping the fraction) but not an implementation.
