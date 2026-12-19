# P3 experiment report: the same nominal perturbation in three image libraries

**Question:** Given the same nominal strength, do Pillow, OpenCV and scikit-image change a CIFAR-10 image in the same way? Where they do not, is the cause a default setting, the algorithm, the arithmetic, or just a different random draw?

This phase works on pixels only. No model is trained and the CIFAR-10 test batch is never unpacked or read. What each library runs is traced in [`SOURCE_ANALYSIS.md`](SOURCE_ANALYSIS.md); this page reports what the installed libraries did.

## What it does

1. `src/p3_fetch.py` downloads CIFAR-10, checks the archive's md5 (`c58f3010…`), and unpacks only `data_batch_1` to `data_batch_5`. It then fixes the sample: 100 images per class, drawn with `numpy.random.default_rng(0)`, 1000 in all. The indices are in `index/cifar10_p3.json`. The smoke sample is the first two picks of each class (20 images).
2. `src/p3_run.py` applies every variant of every perturbation to the same 1000 images and writes one row per image and comparison: each output against the unperturbed image, and pairs of outputs against each other.
3. `src/p3_analyze.py` summarises the rows across images (mean, std, min, 5th, 25th, 50th, 75th, 95th percentile, max) and prints the tables quoted here.
4. `src/p3_figures.py` draws the figures.

Controlled in every comparison: the same images in the same order; uint8 input, RGB channel order, values 0..255, shape 32×32×3; no resize and no other preprocessing; fixed seeds. OpenCV's JPEG functions get the array reversed to BGR and their output reversed back, except in the variant that tests the mistake.

Every row in the result files carries one of four setting labels, and the tables below keep them apart:

| Label | Meaning | Variants |
|---|---|---|
| **A**, native default | only the strength is passed; everything else is the library's default | blur `pil`, `cv2`, `skimage`; JPEG `pil`, `cv2`, `skimage`; noise `skimage` |
| **A1**, native with one change | the same call with one argument or one usage changed | blur `skimage_ch` (`channel_axis=-1`); JPEG `cv2_rgbin` (channel order not reversed); noise `skimage_varmisuse` (std passed as `var`) |
| **AR**, recipe | written for this study from a library's own primitives, because the library has no function for it | noise `pil`, `cv2`, `cv2_u8noise` |
| **B**, harmonized | border, kernel support, rounding, chroma subsampling or the noise realization made the same wherever the API allows | everything else |

Nothing is hidden by harmonizing: every B result is reported next to its A result. A pair of variants carries the later of its two labels.

### Metrics

All on the 0..255 scale, per image, over the 3072 channel values: mean absolute error (MAE), RMSE, largest absolute error, PSNR (peak 255, infinite for identical images), and the share of values that changed. For a pair of outputs, `rel_rmse` is the pair's RMSE divided by the mean of the two outputs' own RMSE against the input: near 0 the two libraries agree, near 1 they differ from each other as much as either differs from the original. It is undefined where neither output changed the image (those images are left out of its statistics) and equals 2 where only one did. Tables give the **median across the 1000 images, with the 5th to 95th percentile in brackets**, unless a table says otherwise. "Identical" for a pair means no value differs in the image; percentages of identical images are out of 1000.

Outputs that a library returns as floats (scikit-image) are compared twice: as returned, and after scikit-image's own `img_as_ubyte` (round half to even).

### Strengths and adjustments

| Perturbation | Strengths | Adjustments, with reasons |
|---|---|---|
| Gaussian blur | sigma 0, 0.01, 0.05, 0.1, 0.2, 0.5, 1, 2, 3 pixels | `cv2.GaussianBlur` with automatic kernel size rejects sigma 0 (it raises). That cell is left empty in setting A, not replaced. In setting B the kernel size is given, and size 1 is a copy |
| JPEG | quality 100, 95, 90, 75, 50, 25; plus no quality argument at all; plus an untouched image and a PNG round trip as baselines | scikit-image has no JPEG codec. Its row goes through `skimage.io.imsave`, which is imageio and then Pillow |
| Gaussian noise | std 0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1 on the 0..1 scale; seeds 0 and 1 | scikit-image takes a variance: `var = std²` is passed. Pillow and OpenCV take the std in grey levels: `255·std`. Neither has an add-noise function, so a recipe is used for each (below). Pillow's generator has no seed argument; libc `srand(1000 + seed)` is called from outside |

The noise calls: scikit-image (setting A) `random_noise(x, var=std**2, rng=seed)`; the two recipes (setting AR): OpenCV `cv2.randn` into a float32 array, then `cv2.add(x, noise, dtype=CV_8U)`; Pillow three `Image.effect_noise` planes merged to RGB, then `ImageChops.add(x, noise, 1.0, -128)`. Two more are included because they are common and wrong in an instructive way: OpenCV `randn` into a uint8 array, and scikit-image with the std passed as `var`.

Noise is compared in two separate ways, and they are never mixed:

- **statistics** of each library's own noise (mean, spread, shape), over values far enough from 0 and 255 (4 std) that clipping cannot occur;
- **the same realization**: one float64 draw from NumPy is given to each library's arithmetic, so any pixel difference is arithmetic and not chance.

Pixel differences between two libraries that each drew their own noise are reported only next to the same library run with two seeds, to show that they are the size of chance.

## Results

### 1. Gaussian blur

<p align="center">
  <img src="docs/fig_p3_blur.png" width="820"
       alt="Mean absolute difference between blur implementations against sigma. Left, native defaults: OpenCV against scikit-image and Pillow against scikit-image rise to 9 and 8 grey levels at sigma 3 because scikit-image's default blurs the colour axis, Pillow against OpenCV stays below 2. Right, single causes: OpenCV's border mode rises to 1.9, Pillow's box blur against a sampled Gaussian stays between 0.5 and 1, OpenCV's fixed point stays below 0.1, scikit-image against the float reference is 0">
</p>

**Setting A: native defaults against each other** (MAE). scikit-image is called as `gaussian(image, sigma)`, so its cross-channel blur is part of this comparison:

| sigma | Pillow vs OpenCV | Pillow vs scikit-image | OpenCV vs scikit-image |
|---|---|---|---|
| 0 | not available (OpenCV raises) | 0 | not available |
| 0.01 to 0.1 | 0 | 0 | 0 |
| 0.2 | 0.16 (0.02–0.50) | 0.16 (0.02–0.50) | 0 |
| 0.5 | 0.74 (0.45–0.95) | 1.83 (0.79–4.79) | 1.77 (0.59–4.78) |
| 1 | 0.81 (0.54–1.37) | 5.02 (1.51–13.2) | 5.25 (1.60–13.3) |
| 2 | 1.11 (0.54–2.44) | 7.37 (2.15–19.3) | 7.99 (2.64–19.3) |
| 3 | 1.56 (0.67–3.76) | 8.25 (2.47–21.8) | 9.20 (3.33–22.2) |

**Setting A1: scikit-image with `channel_axis=-1`** (one argument changed, everything else native), against the two native calls and against its own default:

| sigma | Pillow vs scikit-image per channel | OpenCV vs scikit-image per channel | scikit-image default vs per channel |
|---|---|---|---|
| 0.01 to 0.1 | 0 | 0 | 0 |
| 0.2 | 0.16 (0.02–0.50) | 0 | 0 |
| 0.5 | 0.64 (0.40–0.71) | 0.17 (0.06–0.38) | 1.69 (0.49–4.77) |
| 1 | 0.55 (0.44–0.68) | 0.47 (0.15–1.20) | 5.02 (1.33–13.2) |
| 2 | 0.66 (0.37–1.28) | 1.16 (0.42–2.95) | 7.34 (1.85–19.3) |
| 3 | 0.95 (0.47–1.93) | 1.89 (0.68–5.08) | 8.18 (1.93–21.6) |

Under strict defaults the scikit-image differences are almost entirely its colour-axis default: once that one argument is set, they fall from 5.0–5.3 to about 0.5 at sigma 1. The two tables must not be read as one.

For scale, the blur itself moves an image by an MAE of about 3 (sigma 0.5), 9 (sigma 1), 16 (sigma 2) and 21 (sigma 3).

What each difference comes from, one cause at a time (each row compares two variants that differ in that one respect; rows 1 to 3 against the native call, the rest within setting B):

| Cause | Comparison | sigma 0.5 | sigma 1 | sigma 2 | sigma 3 |
|---|---|---|---|---|---|
| Default: colour axis | scikit-image `channel_axis=None` vs `-1`, `rel_rmse` | 0.47 | 0.46 | 0.40 | 0.36 |
| Default: border | OpenCV reflect-101 vs replicate, MAE | 0.13 (0.04–0.33) | 0.45 (0.14–1.17) | 1.11 (0.38–2.92) | 1.85 (0.65–5.04) |
| Default: support | OpenCV 3-sigma vs 4-sigma kernel, MAE | 0 | 0 | 0 | 0.16 (0.09–0.25) |
| Algorithm | Pillow box blur vs sampled Gaussian, MAE | 0.64 (0.40–0.71) | 0.55 (0.44–0.68) | 0.66 (0.37–1.28) | 0.95 (0.47–1.93) |
| Arithmetic | OpenCV uint8 fixed point vs float64, MAE | 0.04 (0.02–0.07) | 0.02 (0.01–0.03) | 0.09 (0.05–0.14) | 0.09 (0.05–0.15) |
| None left | scikit-image vs float64 reference | identical | identical | identical | identical |

- **scikit-image's default blurs the colours together.** Called as `gaussian(image, sigma)`, an RGB array is filtered along the channel axis too. The result differs from per-channel filtering by a third to a half of the blur's own effect, up to 95 grey levels in one value, and no warning is raised. The 16 grey images in the sample (1.6%) are the only ones not affected. With `channel_axis=-1` scikit-image is exactly the float64 reference written in `src/p3_perturb.py`: identical in all 1000 images at every sigma.
- **OpenCV's difference from the others is its border.** With replicated edges and the same support, OpenCV on float32 input matches the reference except for single values at rounding ties (96–98% of images identical, never more than 1 level). On uint8 input its 8-bit kernel moves 2–9% of the values by 1 level (2 at most). The border default alone accounts for nearly all of the native OpenCV difference, because on a 32×32 image a large share of the pixels are within reach of the edge. Largest single difference caused by the border: 85 levels.
- **Pillow cannot be harmonized.** Its border already replicates, but the kernel is three box blurs, rounded after each of six passes, and no parameter changes that. Against the sampled Gaussian it stays 0.5–1 level away on average (median of the largest difference per image: 3 to 12 levels; largest seen: 36). Relative to the blur, that is 18% at sigma 0.5 and about 6% from sigma 1 up.
- **Negative results.** Switching OpenCV's IPP use off, or asking for `ALGO_HINT_APPROX`, changes no value in this build. OpenCV's 3-sigma support on uint8 makes no difference up to sigma 2: the taps beyond it round to zero at 8 bits anyway.

Near zero:

| | sigma 0 | 0.01, 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|
| Pillow | identical (returns a copy) | identical | identical | **changed in 99.7% of images**: 5.6% (0.6–16.4%) of values, by up to 10 levels |
| OpenCV | **raises** with `ksize=(0,0)` | identical (1 tap) | identical (3 taps: 0, 256, 0) | identical |
| scikit-image, rounded | identical | identical | identical | identical |
| scikit-image, float as returned | identical | identical | identical | 98% of values moved, by about 0.0001 level (largest 0.002) |

The 5.6% for Pillow is the median image; pooled over all 3,072,000 values of the sample it is 6.6%.

At sigma 0.2 Pillow already blurs edges while the other two return the input. The code path was checked by rewriting it (`src/p3_audit.py`, section A):

- **Pillow.** `_gaussian_blur_radius` turns sigma 0.2 into a box radius of 0.00676, integer part 0. Each of the three passes per axis then computes `(centre·ww + (left + right)·fw + 2²³) >> 24` with `ww` = 16553519 (0.98667) and `fw` = 111848 (0.00667). A rewrite of exactly this integer arithmetic gives Pillow's output bit for bit on all 1000 images, at sigma 0.01, 0.05, 0.1 and 0.2. Pillow's response to a single white pixel is 237 in the centre and 6 in each of the four neighbours: 2.4% per neighbour. A value changes only where the neighbours differ enough for 0.67% of the difference to cross a rounding step: no changed value in the sample has a neighbour difference below 36, and 24% of the values with a neighbour difference of 40 or more change.
- **OpenCV.** The kernel has 3 taps, `[3.7e-6, 0.99999, 3.7e-6]`. In 8 fractional bits that is `[0.001, 255.998, 0.001]`, which rounds to `[0, 256, 0]`: the uint8 path is an exact copy. On float32 input the same call does move values (a white pixel becomes 254.996 with 0.00095 in each neighbour).
- **scikit-image / SciPy.** Radius 1 and the same three weights in float64: the float output moves by 0.0001 level, and rounding returns the input.

So the difference at sigma 0.2 is the algorithm, not a setting: Pillow's box blur keeps the kernel's variance at sigma², which puts 2.4% on each neighbour, while a Gaussian sampled at pixel centres puts 0.0004% there. At sigma 0.1 Pillow's `fw` is 0.00167 and no value in this sample changes; the arithmetic allows a change only where the two neighbours together differ from the centre by 300 levels or more, which no pixel in the sample reaches. That is a property of these images, not a guarantee.

### 2. JPEG

With the quality passed, Pillow and OpenCV write **the same file**:

| quality | Pillow vs OpenCV | scikit-image vs Pillow | bytes per image (4:2:0) | MAE against the input | PSNR (dB) |
|---|---|---|---|---|---|
| 100 | identical, byte for byte | identical, byte for byte | 1836 | 1.73 (0.63–3.95) | 39.2 (31.9–47.1) |
| 95 | identical | identical | 1301 | 2.81 (1.65–4.75) | 36.3 (31.2–40.7) |
| 90 | identical | identical | 1109 | 3.83 (2.38–5.97) | 33.7 (29.7–37.8) |
| 75 | identical | identical | 921 | 5.68 (3.61–8.43) | 30.5 (26.9–34.2) |
| 50 | identical | identical | 827 | 7.33 (4.75–10.6) | 28.3 (25.0–31.8) |
| 25 | identical | identical | 759 | 9.37 (6.17–13.3) | 26.2 (23.3–29.5) |

- **Negative result: no implementation difference.** The encoded bytes, the quantisation tables and the decoded pixels are equal for every one of the 1000 images, at each of the six qualities, in each of three subsampling settings (left at the default, 4:2:0 passed explicitly, 4:4:4 passed explicitly): 18,000 pairs of files, none different. This holds although Pillow carries libjpeg-turbo 3.2.0 and OpenCV 3.1.2. Decoding one library's file with the other gives the same pixels as well (default subsampling, all images and qualities). The check covers these 18 parameter combinations and nothing beyond them: progressive or optimised coding, other subsampling modes, grey or larger images were not tested.
- **scikit-image is Pillow.** Files written through `skimage.io.imsave` equal Pillow's byte for byte. It is not a third implementation.
- **The default quality differs.** With no quality argument, Pillow and scikit-image write quality 75 and OpenCV writes quality 95 (the quantisation tables in the files confirm it). The two outputs then differ by an MAE of 5.19 (3.51–6.83), up to 62 levels, `rel_rmse` 1.16: more than either differs from the original.
- **Both default to 4:2:0.** Passing 4:2:0 explicitly changes nothing in either library. Choosing 4:4:4 instead changes the image by an MAE of 1.7 to 4.8 against 4:2:0, so subsampling must be reported even though the two defaults agree.
- **Quality 100 is not lossless.** At 4:2:0 it changes 70% of the values, by up to 21 levels in the median image (PSNR 39 dB). Even at 4:4:4 it changes 40% of the values by up to 3 levels (PSNR 50.6 dB). No image survives unchanged. The PNG round trip, by contrast, returns every image unchanged in both libraries.
- **Channel order.** Passing an RGB array to OpenCV without reversing it, and reading the result back the same way, gives an image as far from the original as the correct call (MAE 2.82 against 2.81 at quality 95) but a different one: MAE 1.05 to 5.01 between the two, `rel_rmse` 0.5–0.65. The total error hides the mistake; the pixels do not.

### 3. Gaussian noise

<p align="center">
  <img src="docs/fig_p3_noise.png" width="820"
       alt="Realized noise of four recipes against nominal std. Left, mean shift relative to the nominal std: scikit-image and OpenCV float32 stay at 0, Pillow is negative and reaches minus 2 at std 0.001, OpenCV randn into uint8 sits at plus 0.4. Right, spread relative to an ideal rounded Gaussian: scikit-image, OpenCV float32 and Pillow at 1 except Pillow at 2.2 for std 0.001, OpenCV uint8 at 0.58">
</p>

**Each library's own noise** (settings A and AR). The denominator in this table is the set of values that cannot clip (input at least 4 std away from 0 and 255), pooled over the 1000 images and both seeds: 6.0 million values at std 0.001, 5.8 million at 0.01, 4.4 million at 0.05 and 1.6 million at 0.1. "Ideal" is a Gaussian of the nominal std rounded to the nearest integer. The "near zero" table further down uses a different denominator, all 3072 values of each image, and gives the median image.

| nominal std (grey levels) | | scikit-image | OpenCV float32 | Pillow | OpenCV uint8 noise | ideal |
|---|---|---|---|---|---|---|
| 0.001 (0.255) | mean | 0.000 | 0.000 | **−0.500** | +0.025 | 0 |
| | std | 0.223 | 0.223 | **0.500** | 0.156 | 0.223 |
| | values changed | 5.0% | 5.0% | **50.0%** | 2.5% | 5.0% |
| 0.01 (2.55) | mean | 0.001 | 0.002 | **−0.498** | **+1.011** | 0 |
| | std | 2.566 | 2.566 | 2.566 | **1.508** | 2.566 |
| 0.05 (12.75) | mean | 0.004 | 0.010 | **−0.489** | **+5.089** | 0 |
| | std | 12.747 | 12.751 | 12.752 | **7.450** | 12.753 |
| 0.1 (25.5) | mean | 0.009 | −0.002 | **−0.492** | **+10.161** | 0 |
| | std | 25.486 | 25.478 | 25.509 | **14.871** | 25.502 |

- **scikit-image and OpenCV (float32 noise) match the ideal** in mean, spread, skewness and kurtosis at every strength, with no correlation between channels or between neighbouring pixels (all below 0.003). Their generators differ; their noise distributions do not, as far as two seeds and millions of values can tell.
- **Pillow's `effect_noise` is 0.5 grey level too dark at every strength**, because it drops the fraction instead of rounding. Per image the mean shift is −0.50 (−0.52 to −0.48) at std 0.001 and stays near −0.5 up to std 0.1. From std 0.005 up, the spread is right.
- **The shift belongs to Pillow's generator, not to the recipe around it.** Checked step by step (`src/p3_audit.py`, section C):
  1. *Generation.* The libc `rand()` stream was replayed in Python with the formula from `Effects.c`. The exact values `128 + sigma·z` have a mean within sampling error of 128: the Gaussian draw is unbiased.
  2. *Truncation.* The plane Pillow returns equals `floor` of those exact values in every one of 4096 values at five strengths, and never equals their rounding. The mean of `floor(v) − v` is −0.50 each time. This is the only step where the shift appears.
  3. *Clipping.* No value was clipped in those planes. In a plane of 4 million values the mean is −0.4997 at std 0.255 and −0.4995 at std 2.55; at std 25.5 the plane reaches its limits −128 and +127 and the mean is −0.4927.
  4. *Adding.* `ImageChops.add(image, noise, 1.0, -128)` equals integer `image + noise − 128`, clipped, in 200 of 200 images: no shift is added.
  5. *The wrapper.* The same wrapper fed with correctly rounded noise equals the float64 reference in 100% of the values (`pil_chops` in the table below).

  So the −0.5 is a property of `Image.effect_noise` itself and would appear in any use of its output. What is specific to this study's recipe is only the choice of three planes per image and of `ImageChops.add` for the sum.
- **OpenCV with a uint8 noise array is not Gaussian noise**: the negative half is clipped away, so the mean is +0.40 of the nominal std, the spread 0.58 of it, and half of the values do not change.
- **Parameter meaning.** Passing the std to scikit-image's `var` gives a std of `sqrt(std)`: 0.1 where 0.01 was meant (measured spread 24.9 levels against 2.55). scikit-image's default with no argument is a std of 0.1.

**The same realization** (setting B):

| Arithmetic | Against the float64 reference | Cause |
|---|---|---|
| scikit-image (`random_noise`, then `img_as_ubyte`) | identical, all images and strengths | one float sum, rounded once |
| Pillow `ImageChops.add` with the noise rounded into a uint8 image | identical, except 0.2% of images at std 0.1 (up to 2 levels) | the noise image holds only −128..127, so draws beyond 5 std are cut |
| OpenCV `cv2.add` with float32 noise | 98–99.5% of images identical; the rest differ in one or two values by 1 | float32 against float64 at rounding ties |
| Pillow mode `F` converted to `L`; NumPy `.astype(uint8)` | **every image differs**: half of all values are 1 lower, mean −0.5 | the fraction is dropped, not rounded |

With the same noise, the three libraries' arithmetic agrees to within isolated single-level ties. The differences that matter are the two ways of losing 0.5 level (Pillow's generator and any truncating conversion), not the libraries' addition.

**Chance is not implementation.** With each library's own generator, two libraries differ by an MAE of 2.86–2.89 at std 0.01 and 27.8–27.9 at std 0.1. The same library run with seed 1 instead of seed 0 differs from itself by 2.87 and 27.8. These pixel differences are what two independent draws look like and say nothing about the implementations.

Near zero:

| | std 0 | std 0.001 |
|---|---|---|
| scikit-image, rounded | identical | 5.0% (4.3–5.6%) of values changed, by 1 |
| scikit-image, float as returned | identical | nearly every value changed (all but those clipped at 0 or 255), MAE 0.20 |
| OpenCV float32 + add | identical | 5.0% (4.3–5.6%) changed |
| Pillow `effect_noise` + add | identical | **49.9% (48.4–51.4%) changed**, MAE 0.50 against 0.05 for the others |

At a nominal std of a quarter of a grey level, Pillow's recipe turns every negative draw into −1: ten times the change the other two make, and all of it in one direction.

<p align="center">
  <img src="docs/fig_p3_diff.png" width="860"
       alt="Example images and difference images for three CIFAR-10 training images: the three blurred versions at sigma 1 look alike except scikit-image's default, which is greyer; difference maps show Pillow against OpenCV concentrated at the image border, scikit-image default against per-channel across the whole object, Pillow at sigma 0.2 along edges, default-quality JPEG everywhere, and Pillow noise at std 0.001 changing most pixels where OpenCV changes few">
</p>

<sub>Three of the six saved example images. Difference maps show the largest absolute difference over the three channels.</sub>

## Answers

**1. Which libraries share an implementation?**

- *Verified.* JPEG in scikit-image is Pillow (same bytes). Pillow and OpenCV both call libjpeg-turbo with the same parameters; their separate builds (3.2.0, 3.1.2) wrote the same bytes for every image and quality tested.
- *Verified.* Gaussian blur in scikit-image is `scipy.ndimage.gaussian_filter`. Pillow and OpenCV each have their own blur code.
- *Verified.* For noise nothing is shared: NumPy's generator (scikit-image), OpenCV's, and libc `rand()` (Pillow). Only scikit-image has a function that adds noise.

**2. Which perturbations differ at the same nominal strength?**

- *Verified.* Gaussian blur, from sigma 0.5 up between all three, and from sigma 0.2 for Pillow. Gaussian noise for Pillow's generator (mean −0.5) and for two common recipes (uint8 noise in OpenCV, std passed as variance in scikit-image).
- *Verified, negative.* JPEG at an explicit quality: no difference at all. Gaussian noise between scikit-image and OpenCV with float noise: no difference in distribution, and none in arithmetic beyond single-level ties.

**3. Which differences remain near zero?**

- *Verified.* Pillow blur at sigma 0.2 (5.6% of values, up to 10 levels) while the others return the input. Pillow noise at std 0.001 (half of all values, −1). OpenCV raising at sigma 0 with automatic kernel size. scikit-image's float output differing from the input by 0.0001 level at sigma 0.2, which disappears when rounded.
- *Verified.* JPEG has no "near zero": quality 100 changes 40–70% of the values, in every library alike.
- *Verified, negative.* At sigma 0.01 to 0.1 all three blurs return the input unchanged, and at strength 0 everything that runs is the identity.

**4. Where does each difference come from?**

| Source | Differences |
|---|---|
| Default setting | scikit-image `channel_axis=None`; OpenCV border reflect-101 against edge replication in the other two; JPEG quality 75 (Pillow, scikit-image) against 95 (OpenCV); scikit-image returning float 0..1; scikit-image's noise default of variance 0.01; OpenCV's 3-sigma support (visible only at sigma 3) |
| Parameter meaning | scikit-image noise takes a variance on the 0..1 scale, the others a std in grey levels; OpenCV sigma 0 means "derive from kernel size", not "none" |
| Algorithm | Pillow's box-blur approximation, including its behaviour at sigma 0.2 |
| Arithmetic | Pillow rounding after each of six passes; OpenCV's 8-bit kernel (at most 2 levels); truncation in Pillow's `effect_noise` and mode `F` to `L`; float32 ties in `cv2.add`; Pillow's noise image limited to −128..127 |
| Randomness | all pixel differences between libraries that each draw their own noise; the three generators cannot produce the same realization |
| Channel order | OpenCV JPEG on an unreversed RGB array |

**5. Which perturbations are worth a cross-library training experiment?**

- *Reasoned, not yet tested.* **Gaussian blur** is the first candidate: the libraries differ systematically at every useful strength, through three separable causes (colour axis, border, algorithm) whose sizes are known, and the largest one is a silent default. On 32×32 images the border effect reaches a large share of the pixels, so it is likely to be larger here than on big images.
- *Reasoned, not tested.* **Gaussian noise** is worth including as a contrast with two arms: the well-behaved pair (scikit-image, OpenCV float32), which should behave as one tool, and the biased recipes (Pillow −0.5 level; uint8 noise with +0.4 std mean shift), which change image brightness. Whether a model is sensitive to that is not known.
- *Reasoned.* **JPEG across libraries is not worth training on** when quality and subsampling are fixed: the inputs to the model would be identical files. The only JPEG contrast left is the default quality (75 against 95), which is a difference of strength, not of library, and is better treated as a reporting rule.
- *Hypothesis, untested.* That any of these pixel differences changes a trained model's accuracy or robustness. A mean absolute difference of 1 level out of 255 may well be invisible to a model; P3 does not measure that and makes no claim about it.

**6. What must the next phase control?**

- Blur: pass `channel_axis=-1` to scikit-image; fix the border mode and the kernel support in OpenCV; treat Pillow as a different algorithm, not as a setting; keep sigma away from 0 in OpenCV; decide where the output is rounded to uint8 and do it the same way for every tool.
- JPEG: always pass quality and subsampling; fix RGB/BGR order with a test; record the libjpeg-turbo version of each wheel; keep an uncompressed baseline, because quality 100 is not one.
- Noise: state the strength as a std on one scale and convert per library; draw the noise once, outside the libraries, if tools are to be compared on the same realization; otherwise compare over several seeds and never pixel by pixel; round once, to nearest; keep noise in floats until the sum; give every channel its own noise.
- Everywhere: an identity (strength 0) condition per tool, the same images for every tool, library and backend versions in the result files, and the dtype and range at every hand-over (scikit-image returns float 0..1).

## Audit and corrections

A pre-commit audit (`src/p3_audit.py`, output in `results/audit.txt`) rechecked the results independently of the summary script. What it changed:

| # | Found | Correction | Effect on numbers |
|---|---|---|---|
| 1 | The first full run seeded libc with 0 and 1 for Pillow's noise; glibc treats 0 as 1, so both "seeds" were the same noise. Found by the same-library control (difference 0) | seeds 1000 and 1001; noise experiment rerun | Pillow noise rows replaced; conclusions unchanged |
| 2 | The blur table headed "native" compared Pillow and OpenCV with scikit-image called with `channel_axis=-1`, which is not its default; the strict-default pairs were in the data but not in the report | new setting label A1; separate tables for A and A1; figure redrawn with the strict-default pairs | none (labels only); the strict-default scikit-image differences (1.8–9.2) are now reported |
| 3 | Pillow's and OpenCV's noise were labelled "native" although both are recipes written here | new setting label AR | none (labels only) |
| 4 | The report said the JPEG bytes were also equal at 4:4:4, but bytes had only been compared at the default subsampling (pixels at 4:4:4), and quantisation tables only for the first image | bytes and tables now compared for every image at default, explicit 4:2:0 and explicit 4:4:4; JPEG experiment rerun | claim confirmed: 18,000 file pairs equal |
| 5 | One percentile of Pillow's near-zero noise (51.5) was copied from the run before correction 1 | 51.4 | one figure |
| 6 | "2.86–2.90" for the cross-library noise difference at std 0.01 also dated from before correction 1 | 2.86–2.89 | one figure |
| 7 | The source note on Pillow at sigma 0.2 gave a neighbour weight of 2.6% | 0.67% per pass, 2.4% measured over three passes | text |
| 8 | The audit's first replay of `effect_noise` reused the second value of each random pair and did not match Pillow. The C code computes that value but never uses it | replay corrected; it then matches bit for bit; the unused value is noted in `SOURCE_ANALYSIS.md` | none |

After corrections 2 to 4 every number in the summary files is identical to the pre-audit run except for the setting column.

## Limitations

- One environment: x86-64 Linux, CPython 3.12.3, the wheels listed in `requirements-lock.txt`. Other versions, platforms (ARM rounding code differs in OpenCV) or wheels built with other options may behave differently. In particular the JPEG result is for these two libjpeg-turbo builds only.
- 1000 images, 32×32, uint8 RGB, from the training set. Border effects scale with image size; larger images will show smaller border shares.
- Noise statistics use two seeds per library. The comparison against the ideal distribution is descriptive; no formal test was run, and deviations in the third decimal are within what the sample size allows.
- "Native" noise for Pillow and OpenCV is a recipe written for this study, because neither library has the function. Other recipes give other results, as the two deliberately wrong ones show.
- Pillow's noise was made repeatable by seeding libc from outside Pillow. In ordinary use it is not repeatable, and anything else in the process that calls `rand()` changes it.
- Float outputs are compared with a tolerance of 1e-6 level for "changed", since converting uint8 to float and back is not exact in the last bit.
- The first full run used libc seeds 0 and 1 for Pillow and produced identical noise for both (glibc maps 0 to 1). The same-library control exposed it; the seeds were changed to 1000 and 1001 and the noise experiment rerun. All numbers here are from the corrected run.
- The sample is balanced by class (100 each), not drawn at the training set's natural proportions; CIFAR-10 is balanced, so the two coincide. 16 of the 1000 images are grey (R = G = B), which is why some colour-dependent comparisons show 1.6% identical images.
- Statements such as "identical at sigma 0.1" describe these 1000 images. The audit shows which arithmetic produces them, and for Pillow that arithmetic does not exclude a change on more extreme inputs.
- No model was trained. Nothing here says which difference matters downstream.

## Output

- `results/blur.csv.gz`, `jpeg.csv.gz`, `noise.csv.gz`: one row per image and comparison (perturbation, setting, strength, a, b, image index, the five metrics)
- `results/noise_stats.csv.gz`, `noise_pooled.json`: mean and spread of the realized noise per image, and pooled
- `results/summary_blur.csv`, `summary_jpeg.csv`, `summary_noise.csv`, `summary_noise_stats.csv`: the distributions across images
- `results/summary_p3.txt`: every table, as printed by `src/p3_analyze.py`
- `results/checks.json`: kernel sizes, quantisation tables, file sizes, byte comparisons, repeatability checks
- `results/env.json`, `results/cv2_build_info.txt`, `requirements-lock.txt`: the environment
- `results/audit.txt`: the pre-commit audit (`sh p3/run/p3_cifar.sh audit`)
- `results/summary_p3_smoke.txt`, `checks_smoke.json`: the 20-image smoke run
- `docs/fig_p3_blur.png`, `fig_p3_noise.png`, `fig_p3_diff.png`
