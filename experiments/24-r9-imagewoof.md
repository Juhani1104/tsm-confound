# 24. Experiment 23 repeated on Imagewoof (pre-registered)

**Status:** registered when this file is merged into the public `main`, after experiment 23. At that point no network has been fine-tuned on this data with rotation, and no image of the official Imagewoof `val` folder has been decoded.

**Question:** the same as experiment 23, on a second dataset. A pretrained ResNet-50 is fine-tuned at 224 px with rotated copies made by one tool. Is the measured gain larger on images rotated by the same tool than on images rotated by a high-resolution reference? One dataset can be a coincidence; two make the claim for the usual setting much firmer.

Imagewoof holds 10 dog breeds, photographed upright, so real rotation was expected to matter more than for flowers. Its training images come from ImageNet's training set, which the V1 weights saw during pretraining. Its `val` folder comes from ImageNet's validation set, which they did not see.

## Step 1, already done (validation images only)

`src/r9_headroom.py` split the official train folder 80/20 per class, fine-tuned three networks without rotation on the 80% (7,220 images) and measured on the 20% (1,805). Everything else and the decision rule are those of experiment 23, fixed before measuring. Accuracy without a change was 93.8%. Loss in points, mean of both directions:

| Rotation | nearest | bilinear | bicubic | reference |
|---|---|---|---|---|
| ±1° (screening) | 0.18 | 0.58 | 0.13 | -0.03 |
| ±5° | 0.92 | 0.70 | 0.28 | 0.07 |
| **±15°** | **6.04** | 1.54 | 1.29 | 1.05 |
| ±30° | 7.44 | 3.39 | 3.12 | 2.88 |

As for Flowers102, rotation qualifies at ±15 degrees with nearest neighbour only, and nothing else qualifies. Real rotation costs more than for flowers, but still little: 2.88 points at ±30°. All values are in `results/summary_r9_headroom.txt`.

The archive's md5 (`9aafe18bcdb1632c4249a76c458465ba`) differs from the one fastai lists for a file of the same size (`2cc1c1e36e20cb6fd24ffb978edcb487`). Our download matches the server's multipart ETag (`1c73e9aeef9bd7be3e4160ab7ae593d6-161`, last modified 2021-02-06), so the file on the server was replaced after fastai recorded its md5.

## Fixed design

Exactly that of experiment 23, with these differences:

- **Data:** training on all 9,025 images of the official train folder (including the validation images of step 1); test on all 3,929 images of the official `val` folder.
- **Classes:** 10.
- Training images stay in host memory and are copied to the GPU batch by batch. This changes nothing in what the network sees.

Arms, seeds (10 to 14), rotations in training (±20°, probability 0.5), test changes, the measure, the order of steps and all contrasts are those of experiment 23.

## Primary question

- **N.** Inflation(nearest) at ±15 degrees is above 0, with both 95% intervals (images, seeds) above 0 and the larger p value below 0.05.

## Secondary

As in experiment 23. The ranking against the reference arm at ±30° has more room here than for flowers (2.88 points of real loss), but still little.

## Expected results, written before training

| Contrast at ±15° | Expected, points |
|---|---|
| Own gain, nearest | +3.5 to +6 |
| Gain on the reference, nearest arm | -0.5 to +1.5 |
| N | +2.5 to +6 |

## What each outcome allows us to say

| Outcome of 23 and 24 | Claim |
|---|---|
| Both pass | For a pretrained ResNet-50 fine-tuned at 224 px, part of the measured gain from torchvision's default rotation augmentation is specific to nearest-neighbour interpolation, on two datasets |
| One passes | The claim holds for that dataset only; both results are reported |
| Neither | Reported as a failure. The image claim is limited to small networks at low resolution |

## Limits

- One pretrained model and recipe; a disc mask.
- The backbone saw the training images during pretraining (not the test images).
- Real rotation costs these networks little, so this says little about how much rotation augmentation helps against real rotations.

## Amendment, 2026-12-21

The first attempt of the registered run (rules at 9c130e6) was stopped by the system for lack of memory at 21:00 (UTC+8), while it loaded the training images: before any network was trained and before the test images were read. `train()` in `src/r9_train.py` now reads the images in pieces into one array in ordinary memory, instead of concatenating them and copying them into pinned memory (which PyTorch rounds up from 5.4 to 8 GB). Pinning gave no speed: the training loop indexes the buffer, and an indexed copy is not pinned. The images, their order and everything else are unchanged; the zip CRC of every array is checked. Nothing else in these rules changed.

## Run it

```
python -I src/r9_headroom.py prepare
run/24_r9_imagewoof.sh
```
