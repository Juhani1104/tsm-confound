# 26. Experiment 24 with torchvision's TrivialAugmentWide (pre-registered)

**Status:** registered when this file is merged into the public `main`. At that point no network has been fine-tuned with TrivialAugmentWide on the full training data. The test images are not new: the 3,929 images of the official Imagewoof `val` folder were scored once in experiment 24 (22 December 2026) and once in experiment 25 (24 December 2026), by networks trained with rotation only. This experiment was planned after those results. Its design is that of experiment 24, and its expected values come from step 1, which used validation images only.

**Question:** experiments 22–25 trained with rotation only, at angles we chose. Most people train with a standard recipe. In torchvision (0.23.0, `transforms/autoaugment.py`), AutoAugment, RandAugment and TrivialAugmentWide all warp images with nearest neighbour by default (`interpolation=InterpolationMode.NEAREST`). Does a network trained with the default TrivialAugmentWide also gain more on nearest-neighbour rotations than on rotations made by a high-resolution reference?

## Step 1, already done (validation images only)

`src/r11_headroom.py` fine-tuned one network (seed 0) per TrivialAugmentWide arm on the training part of experiment 24 (7,220 images). It measured them on the validation part (1,805 images) against the network without augmentation from step 1 of experiment 24 (seed 0). That network was trained with the same crops, flips and colours. Points of accuracy, mean of both directions [95% interval over images]:

| Validation images, one seed | ±15° rotation | ±30° rotation | shear 15° |
|---|---|---|---|
| Loss of the network without augmentation, nearest / reference | 6.26 / 1.39 | 8.06 / 2.71 | 2.88 / 1.63 |
| Gain of the default (nearest) arm on nearest | +3.88 | +5.04 | +1.50 |
| Gain of the default arm on the reference | +0.08 | +0.03 | +0.30 |
| Inflation of the default arm | **+3.80 [2.66, 4.93]** | +5.01 [3.88, 6.15] | +1.19 [0.36, 1.99] |
| Default arm minus reference arm, tested with nearest / with the reference | +4.24 / -0.25 | +3.19 / -0.78 | +1.63 / -0.50 |

Accuracy without a change: 93.85 (no augmentation), 93.30 (nearest), 93.74 (bilinear), 93.30 (reference). All values are in `results/summary_r11_headroom.txt`. The decision rule of experiments 22–24 is met: nearest at ±15° costs at least 5 points, and at least 3 more than the reference. It costs 6.26 and 4.87 on these images, and 6.04 and 4.99 with the three networks of experiment 24.

Before training, a check compared the training operations of the arms on 256 validation images. For the geometric operations, the nearest and bilinear arms differ from the reference arm by 2.2–3.2 and 1.3–2.2 grey levels on average, against 77 for unrelated images. The colour operations are identical in every arm.

## Fixed design

Exactly that of experiment 24 (including its amendment), with these differences:

- **Training images:** after the crop of experiment 24, each image gets one TrivialAugmentWide operation, then the flip and light colour change of experiment 24. The ±20° rotations of experiment 24 are not used. The operations are those of torchvision 0.23.0 with 31 magnitude bins, drawn uniformly, with a random sign for the signed ones:
  - identity;
  - shear along x or along y, up to a factor 0.99 (the tangent of the shear angle);
  - translate along x or along y, up to 32 px;
  - rotate, up to 135°;
  - brightness, colour, contrast and sharpness, by a factor 1 ± up to 0.99;
  - posterize, from 8 to 2 bits;
  - solarize;
  - autocontrast;
  - equalize.

  The colour operations call torchvision's tensor functions. The five geometric operations use `grid_sample` with the arm's interpolation.
- **Arms:** the names of experiment 24 are kept, so that its code and report apply unchanged.
  - `none`: no TrivialAugmentWide.
  - `nearest`: torchvision's default. The geometric operation is applied to the 224 px crop with nearest neighbour.
  - `bilinear`: the same with bilinear.
  - `reference`: the crop and the geometric operation are applied together to the 448 px image (bicubic), then the image is shrunk as usual.

  The colour operations are the same in every arm.
- **Random numbers:** the operations come from their own random stream (seed + 1000). Each seed therefore has the same crops, flips, colours and operations in every arm.
- **Code:** `src/r11_train.py`, with the operations of `src/r11_headroom.py`.

Seeds 10 to 14, training on all 9,025 images of the official train folder, test on all 3,929 images of the official `val` folder scored once by these networks, the test changes, the measure and all contrasts of experiment 24 are unchanged.

## Primary question

- **N.** Inflation(nearest) at ±15 degrees is above 0, with both 95% intervals (images, seeds) above 0 and the larger p value below 0.05. Inflation(nearest) is the gain of the arm with torchvision's default interpolation on nearest-neighbour rotations, minus its gain on reference rotations. This is the only hypothesis test.

## Secondary

As in experiment 24. These are of most interest:

- the default arm's gain on reference rotations: is its gain in rotation robustness real?
- the default arm minus the reference arm, tested with nearest and with the reference: does the comparison of two implementations of the same recipe depend on the tool used to test them?
- inflation on shear, translation and zoom, which TrivialAugmentWide also trains with.

## Expected results, written before training

| Contrast | Expected, points |
|---|---|
| N (±15°) | +2 to +5.5 |
| Own gain of the default arm, ±15° | +2.5 to +5.5 |
| Gain of the default arm on the reference, ±15° | -1 to +1 |
| Inflation of the default arm, ±30° | +3 to +7 |
| Inflation of the default arm on nearest shear 15° | +0.3 to +2 |

## What each outcome allows us to say

| Outcome | Claim |
|---|---|
| N passes | Trained with torchvision's default TrivialAugmentWide, a network looks more robust to rotation when the test rotations are made with nearest neighbour, as torchvision's own transforms make them by default, than when they are made by a high-resolution reference. The report gives its gain on the reference rotations. |
| N fails | The inflation of experiments 23–25 needs rotation-only training. It does not carry over to this standard recipe in this setting. Reported as a failure. |

## Limits

- One recipe (TrivialAugmentWide; RandAugment and AutoAugment have the same default but were not run), one pretrained network, one dataset, and a disc mask.
- The test images were scored before, in experiments 24 and 25, by other networks.
- Our GPU implementation of the operations shears about the image centre. torchvision shears about the top-left corner, which adds a translation but leaves the interpolation unchanged.
- Step 1 used one seed per arm.

## Run it

```
python -I src/r9_headroom.py prepare      # if not already done for experiment 24
python -I src/r9_headroom.py train        # step 1 of experiment 24 (seed 0 is used here)
python -I src/r11_headroom.py train
python -I src/r11_headroom.py measure > results/summary_r11_headroom.txt
run/26_r11_trivialaugment.sh
```
