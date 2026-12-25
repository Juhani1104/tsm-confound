# 27. Experiment 24 with lower resolutions instead of rotation (pre-registered)

**Status:** registered when this file is merged into the public `main`. At that point no network has been fine-tuned with lower resolutions on the full training data. The test images are not new: the 3,929 images of the official Imagewoof `val` folder were scored in experiment 24 (22 December 2026), experiment 25 (24 December 2026) and experiment 26 (25 December 2026), by networks trained with rotation or TrivialAugmentWide. This experiment was planned after those results. Its design is that of experiment 24, and its question and expected values come from step 1, which used validation images only.

**Question:** experiments 22–26 changed images by warping them. Here the change is a lower resolution: the image is shrunk and resized back, as when a network sees a photograph taken at a lower resolution. Shrinking without antialiasing is the default of `torch.nn.functional.interpolate` (torch 2.8: `mode="nearest"`, `antialias=False`). OpenCV's `resize` and `tf.image.resize` do not antialias by default either. albumentations' `Downscale` (2.0.8) shrinks to a factor 0.25 with nearest neighbour by default. Augmenting with such a tool, does a network look more robust to low resolution than one augmented with an antialiased reference when both are tested with that tool, and less robust when both are tested with the reference?

## Step 1, already done (validation images only)

`src/r12_headroom.py`, on the split of step 1 of experiment 24 (7,220 training and 1,805 validation images from the official train folder).

**Damage without training.** The three networks without augmentation of step 1 of experiment 24 were tested with the change made by each tool (`results/summary_r12_damage.txt`). Shrinking without antialiasing did not cost them more than the reference. The excess damage (damage under the tool minus damage under the reference) of nearest neighbour was +0.76, -1.07, -0.66 and -1.20 points at factors 0.75, 0.5, 0.375 and 0.25. By the rule of experiments 22–24 (damage at least 5 and excess damage at least 3) the change does not qualify. In experiments 23–26 the inflation was close to the excess damage, so we expected no inflation.

**Networks trained with lower resolutions.** We then fine-tuned one network per arm and seed (0, 1, 2) with the training images described below, and compared each with the network without augmentation of the same seed, which was trained with the same crops, flips and colours (`results/summary_r12_headroom.txt`). Points of accuracy, mean of 3 seeds [95% interval over images] (per seed):

| Validation images, 3 seeds | factor 0.5 (112 px) | factor 0.25 (56 px) |
|---|---|---|
| Damage to the network without augmentation, nearest / reference | 5.54 / 6.61 | 20.55 / 21.75 |
| Gain of the nearest arm, tested with nearest / with the reference | +3.19 / +3.55 | +14.29 / +12.34 |
| Gain of the reference arm, tested with nearest / with the reference | +3.56 / +4.52 | +12.50 / +15.00 |
| Inflation of the nearest arm | -0.35 [-1.00, +0.28] | +1.96 [+0.68, +3.21] (1.83, 1.66, 2.38) |
| **Nearest arm minus reference arm, tested with nearest** | -0.37 [-1.05, +0.30] | **+1.79 [+0.89, +2.71]** (1.55, 1.88, 1.94) |
| **Nearest arm minus reference arm, tested with the reference** | -0.98 [-1.66, -0.31] | **-2.66 [-3.58, -1.75]** (-3.16, -1.99, -2.83) |
| Bilinear arm minus reference arm, tested with bilinear / with the reference | -0.13 / -0.33 | +0.66 / -1.72 |

Accuracy without a change: 93.78 (no augmentation), 93.04 (nearest), 93.59 (bilinear), 93.43 (reference).

As expected, there was no inflation at factors 0.5 and 0.375. At 0.25 the ranking of the nearest and reference arms reverses with the tool used to test them, in each of the 3 seeds. The clean accuracies of the two arms differ by 0.39 points, much less than the deficit on the reference. The excess damage did not predict this: it was -1.20 at 0.25, yet the nearest arm's inflation was +1.96. Training made each arm better on its own tool than the first measurement suggested. Seed 0 was run first; seeds 1 and 2 were added to see whether the reversal held before writing this file.

Before training, a check on 256 validation images (`src/r12_train.py check`) compared the reference with Pillow's `resize` (bicubic, which antialiases). They agree on 87–93% of pixels, and at most 0.012% differ by more than 1 grey level. The nearest tool equals taking pixel floor(i × 224 / size), as documented. A factor of 1 leaves the images unchanged.

## Fixed design

Exactly that of experiment 24 (including its amendment), with these differences:

- **Training images:** after the crop of experiment 24, each image is, with probability 0.5, shrunk to round(224 × f) px with f drawn uniformly from 0.25 to 1, then resized back to 224 px (bilinear). Then come the flip and light colour change of experiment 24. The ±20° rotations of experiment 24 are not used. Every image is rounded to 8 bits after each resize.
- **Arms:** the names of experiment 24 are kept, so that its code applies unchanged.
  - `none`: no change.
  - `nearest`: the 224 px crop is shrunk with `torch.nn.functional.interpolate` and its defaults (nearest neighbour, no antialiasing).
  - `bilinear`: the same with `mode="bilinear"`, `antialias=False`.
  - `reference`: the crop of the 448 px image is shrunk directly to the small size, bicubic with antialiasing.
- **Random numbers:** the draws (whether to shrink, and f) come from their own random stream (seed + 1000). Each seed therefore has the same crops, flips, colours and sizes in every arm.
- **Test change:** every test image (224 px, made as in experiment 24) is shrunk to 168, 112, 84 and 56 px (f = 0.75, 0.5, 0.375, 0.25), then resized back to 224 px (bilinear). The shrinking is done by four tools:
  - `nearest`, `bilinear`: as in the arms;
  - `antialias`: bilinear with antialiasing, from 224 px, as torchvision's `Resize` does by default;
  - `reference`: as in the arm, from the 448 px image.

  The rotations and other changes of experiment 24 are not scored.
- **Code:** `src/r12_train.py`, with the resizing and training images of `src/r12_headroom.py`.

Seeds 10 to 14, training on all 9,025 images of the official train folder, test on all 3,929 images of the official `val` folder scored once by these networks, the measure (accuracy) and the intervals of experiment 24 (bootstrap over images, t over seeds) are unchanged.

## Primary question

- **F.** At factor 0.25, the nearest arm minus the reference arm is:
  - **F1:** above 0 when tested with nearest neighbour, with both 95% intervals (images, seeds) above 0 and the larger p value below 0.05; and
  - **F2:** below 0 when tested with the reference, with both 95% intervals below 0 and the larger p value below 0.05.

  F passes only if F1 and F2 both pass. This is the only hypothesis test.

## Secondary

For every factor: the damage and excess damage of the network without augmentation, the gain of every arm under every tool, the inflation of every arm, and every arm minus the reference arm under every tool, in accuracy and in the probability of the correct class; and the clean accuracy of every arm. These are of most interest:

- the nearest arm's inflation at 0.25 (the question of experiments 22–26);
- the same contrasts for the bilinear arm;
- the inflation at 0.5, which the excess damage predicted to be near 0.

## Expected results, written before training

| Contrast | Expected, points |
|---|---|
| F1 (0.25, nearest arm minus reference arm, tested with nearest) | +0.5 to +3.5 |
| F2 (0.25, the same, tested with the reference) | -4.5 to -1 |
| Inflation of the nearest arm at 0.25 | +0.5 to +3.5 |
| Inflation of the nearest arm at 0.5 | -1.5 to +1 |
| Excess damage of nearest neighbour to the network without augmentation, 0.25 | -3 to +0.5 |
| Clean accuracy, nearest arm minus reference arm | -1.2 to +0.4 |

## What each outcome allows us to say

| Outcome | Claim |
|---|---|
| F passes | Two networks trained with the same augmentation (shrinking to a lower resolution), implemented with and without antialiasing, are ranked in opposite orders depending on which of the two implementations makes the test images. Tested with the training tool, the network trained without antialiasing looks more robust to low resolution; tested with the antialiased reference, it is less robust. |
| F1 fails, F2 passes | Training without antialiasing gives less robustness to antialiased low resolution, but a test with the same tool does not reverse the ranking. Reported as a failure of F. |
| F2 fails | The test tool does not reverse the ranking in this setting. Reported as a failure. |

## Limits

- The primary question was chosen after step 1. Step 1 was planned to ask whether shrinking without antialiasing inflates the gain (it did not at 0.5 and 0.375), and showed the reversal at 0.25.
- The test images were scored before, in experiments 24, 25 and 26, by other networks.
- One way to shrink without antialiasing is tested (PyTorch's defaults; bilinear as a secondary arm). albumentations' `Downscale` also resizes back with nearest neighbour; here the way back is bilinear in every arm and every test.
- The reference is one choice of an antialiased shrink (bicubic from 448 px). Bilinear with antialiasing from 224 px, torchvision's default, costs the network without augmentation 2.2 to 3.1 points more than the reference at every factor; the claims are relative to the reference.
- One pretrained network, one dataset, one recipe, and a disc mask. Step 1 used 3 seeds per arm.

## Run it

```
python -I src/r9_headroom.py prepare      # if not already done for experiment 24
python -I src/r9_headroom.py train        # step 1 of experiment 24 (seeds 0-2 are used here)
python -I src/r12_headroom.py damage > results/summary_r12_damage.txt
python -I src/r12_headroom.py train
python -I src/r12_headroom.py measure > results/summary_r12_headroom.txt
run/27_r12_downscale.sh
```
