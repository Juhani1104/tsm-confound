# P3. Do image libraries make the same perturbation? (CIFAR-10, pixels only)

**The same nominal blur, JPEG quality or noise level is not always the same image: it depends on the library, and mostly on its defaults.**

The rest of this repository shows that a pitch or tempo robustness test can end up measuring the audio tool. P3 asks the same question for images, before any model is involved. It applies Gaussian blur, JPEG compression and Gaussian noise to the same 1000 CIFAR-10 training images with Pillow, OpenCV and scikit-image, reads the code each library actually runs, and measures how far apart the outputs are.

<p align="center">
  <img src="docs/fig_p3_blur.png" width="760"
       alt="Mean absolute difference between blur implementations against sigma. Native defaults: OpenCV and Pillow each differ from scikit-image by 8 to 9 grey levels at sigma 3, and from each other by under 2. Single causes: the border default in OpenCV reaches 1.9; Pillow's box blur stays 0.5 to 1 away from a sampled Gaussian; OpenCV's fixed-point arithmetic stays below 0.1; scikit-image per channel equals the float reference">
</p>

<sub>Gaussian blur on 1000 CIFAR-10 training images, 0–255 scale. Left: the libraries as called by default; the two scikit-image lines are dominated by its default of blurring across the colour channels. Right: the differences taken apart, one cause at a time.</sub>

- **Blur differs, and the largest part is a default.** `skimage.filters.gaussian(image, sigma)` blurs red, green and blue into each other unless `channel_axis=-1` is passed: a third to a half of the blur's own effect, with no warning. OpenCV's default border adds 0.1–1.9 grey levels on average (up to 85 in single values) and Pillow's box-blur approximation 0.5–1 (up to 36).
- **JPEG does not differ.** With the quality passed, Pillow and OpenCV write byte-identical files for every image and quality tested, from two different libjpeg-turbo builds. scikit-image has no JPEG codec: its files are Pillow's. Only the default quality differs (75 in Pillow, 95 in OpenCV). Quality 100 is not lossless in any of them.
- **Noise depends on the recipe.** Only scikit-image has a function that adds Gaussian noise, and it takes a variance, not a standard deviation. Its noise and OpenCV's (`randn` into a float array) match the ideal distribution. Pillow's `effect_noise` is 0.5 grey level too dark at every strength, and at a std of 0.001 it changes half of all values where the others change 5%.

## Libraries compared

Every perturbation is applied to the same uint8 RGB images, with no resize (`src/p3_perturb.py`).

| Perturbation | Pillow 13.0.0 | OpenCV 5.1.0 | scikit-image 0.26.0 |
|---|---|---|---|
| Gaussian blur | `ImageFilter.GaussianBlur`: three box blurs per axis | `cv2.GaussianBlur`: sampled Gaussian, 8-bit fixed point on uint8 | `filters.gaussian`: a wrapper around `scipy.ndimage` |
| JPEG | bundled libjpeg-turbo 3.2.0 | bundled libjpeg-turbo 3.1.2 | none of its own: `io.imsave` → imageio → Pillow |
| Gaussian noise | no add-noise function; `Image.effect_noise` + `ImageChops.add` | no add-noise function; `cv2.randn` + `cv2.add` | `util.random_noise` (NumPy generator) |

## Results

The method, every table, the limitations and the record of what a pre-commit audit corrected are in [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md). The code each library runs, with file and line references for the versions used, is in [`SOURCE_ANALYSIS.md`](SOURCE_ANALYSIS.md). Numbers are the median across 1000 images. "Native default" means only the strength was passed; results that need one extra argument, or a recipe written here, are named as such.

| Comparison | Headline | Evidence |
|---|---|---|
| Blur, native defaults, sigma 1 | mean absolute difference 0.81 (Pillow vs OpenCV), 5.02 (Pillow vs scikit-image), 5.25 (OpenCV vs scikit-image); the blur itself moves the image by about 9 | [`summary_p3.txt`](results/summary_p3.txt), [`summary_blur.csv`](results/summary_blur.csv) |
| Blur, scikit-image with `channel_axis=-1`, sigma 1 | 0.55 against Pillow, 0.47 against OpenCV; its own default differs from it by 5.0 at sigma 1 and 8.2 at sigma 3 | [`summary_blur.csv`](results/summary_blur.csv) |
| Blur, harmonized | scikit-image equals a float64 reference exactly; OpenCV on float input equals it up to rounding ties; OpenCV on uint8 is within 2 levels; Pillow stays 0.5–1 away (it is a different algorithm) | [`summary_blur.csv`](results/summary_blur.csv) |
| Blur near zero | at sigma 0.2 Pillow changes 5.6% of the values in the median image (99.7% of images); the others return the input. Pillow's code path was rewritten and reproduces it bit for bit. OpenCV raises at sigma 0 with automatic kernel size | [`audit.txt`](results/audit.txt), [`checks.json`](results/checks.json) |
| JPEG, quality 100 to 25 | Pillow and OpenCV: identical bytes and pixels for all 1000 images at 6 qualities and 3 subsampling settings (default, 4:2:0, 4:4:4). scikit-image: identical bytes to Pillow at the default subsampling | [`summary_jpeg.csv`](results/summary_jpeg.csv), [`checks.json`](results/checks.json) |
| JPEG, no quality passed | quality 75 against 95: mean absolute difference 5.2, more than either output differs from the original | [`summary_jpeg.csv`](results/summary_jpeg.csv) |
| JPEG quality 100 | 70% of values changed (40% at 4:4:4); no image unchanged. PNG round trip: all unchanged | [`summary_jpeg.csv`](results/summary_jpeg.csv) |
| Noise, own generator | scikit-image and OpenCV float32: mean 0, std as nominal. Pillow: mean −0.5 level at every strength, traced to the truncation inside `Image.effect_noise`, not to the recipe around it. OpenCV `randn` into uint8: mean +0.40 std, spread 0.58 std | [`summary_noise_stats.csv`](results/summary_noise_stats.csv), [`audit.txt`](results/audit.txt) |
| Noise, same realization | scikit-image, OpenCV and Pillow `ImageChops.add` agree except at isolated rounding ties; truncating conversions (Pillow mode F to L, NumPy `astype`) lower half of all values by 1 | [`summary_noise.csv`](results/summary_noise.csv) |
| Noise, different draws | two libraries differ pixel by pixel exactly as much as one library with two seeds (2.87 at std 0.01): chance, not implementation | [`summary_noise.csv`](results/summary_noise.csv) |

<p align="center">
  <img src="docs/fig_p3_noise.png" width="760"
       alt="Realized noise of four recipes against nominal std: scikit-image and OpenCV float32 have mean 0 and the nominal spread; Pillow's mean is half a grey level too low, which is twice the nominal std at 0.001; OpenCV randn into uint8 has mean plus 0.4 std and spread 0.58 std">
</p>

<sub>Each library's own noise, measured where clipping cannot occur. Difference images for all three perturbations are in `docs/fig_p3_diff.png`.</sub>

**Recommendations.** State the library, its version and every argument, not only the nominal strength. For blur pass `channel_axis=-1` to scikit-image and fix the border mode. For JPEG always pass quality and subsampling, and keep an uncompressed baseline. For noise give the std on one scale, add it in floats and round once to nearest. Blur and the biased noise recipes are worth a cross-library training experiment; JPEG at a fixed quality is not, because the files are the same.

## Reproducing

We used Python 3.12.3 on x86-64 Linux, CPU only. The packages are pinned in [`requirements-lock.txt`](requirements-lock.txt); the libjpeg-turbo and OpenCV build details of the run are in `results/env.json` and `results/cv2_build_info.txt`. Data goes in `p3/data/` (or set `P3_DATA`), which is not in git.

```
python3 -m venv p3/.venv && p3/.venv/bin/pip install -r p3/requirements-lock.txt
sh p3/run/p3_cifar.sh fetch    # download CIFAR-10, check md5, unpack the 5 training batches
sh p3/run/p3_cifar.sh select   # already done: p3/index/cifar10_p3.json
sh p3/run/p3_cifar.sh smoke    # 20 images, every variant, a few seconds
sh p3/run/p3_cifar.sh          # 1000 images, about a minute; summary and figures
sh p3/run/p3_cifar.sh audit    # independent checks of the finished run: results/audit.txt
```

| Level | Command | Needs |
|---|---|---|
| Redraw the figures | `p3/.venv/bin/python -I p3/src/p3_figures.py` | a full run (the example images are not in git) |
| Reprint the tables | `p3/.venv/bin/python -I p3/src/p3_analyze.py` | this folder |
| Rerun everything | `sh p3/run/p3_cifar.sh` | CIFAR-10 (163 MB download), about a minute on a CPU |

Strengths, seeds and sample sizes are in [`config.json`](config.json). Seeds: sample selection 0; noise 0 and 1 (libc `srand` 1000 and 1001 for Pillow, whose generator has no seed argument). A rerun in the same environment gives the same `summary_p3.txt` bit for bit.

The test batch is never used: `src/p3_fetch.py` unpacks only `data_batch_1` to `data_batch_5` and `batches.meta` from the archive, and `src/p3_common.py` opens only those five files. No model is trained anywhere in P3.

## Layout

```
p3/src/        the library calls (p3_perturb.py), the experiment, summary and figures
p3/run/        one shell script
p3/results/    per-image rows (csv.gz), summaries across images, checks, environment
p3/docs/       figures
p3/index/      which CIFAR-10 training images were used
p3/config.json strengths, seeds, sample sizes
```

P3 touches nothing outside `p3/`.

## Limitations

- One environment and one set of wheels. The JPEG result in particular holds for libjpeg-turbo 3.2.0 against 3.1.2 as built into these wheels.
- 1000 images of 32×32 pixels. Border effects are large at this size and will be smaller on larger images.
- Pillow and OpenCV have no add-noise function, so their "native" noise is a recipe written here. Other recipes give other results.
- Two seeds per library for the noise statistics, and no formal test against the ideal distribution.
- Whether the OpenCV wheel compiles the IPP Gaussian path, and whether the libjpeg-turbo builds use SIMD, is unknown; switching IPP off changed no output.
- Pixel differences only. Whether any of them changes a trained model is the question for the next phase, and is not answered here.
