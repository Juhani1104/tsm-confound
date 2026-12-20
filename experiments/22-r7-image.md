# 22. Is the gain from rotation augmentation real, for image networks trained from scratch? (pre-registered)

**Status:** registered when this file is merged into the public `main`. At that point no network has been trained on this data with rotation augmentation, and no image of the official test folder has been decoded.

**Question:** Small networks learn the 10 classes of Imagenette, with rotated copies made by one tool. Is the measured gain larger when the test images are rotated by the same tool than when they are rotated by a reference that leaves almost no interpolation trace? This is question B of experiment 21, asked for images.

Here the tool is the interpolation used to rotate a small image: Pillow's nearest neighbour (the default of torchvision's `RandomRotation` and `RandAugment`) or bilinear. The reference rotates the image at four times the resolution, with bicubic interpolation, and then shrinks it.

Unlike pitch shifts in speech, a real rotation of 15 or 30 degrees does cost accuracy. So here the gain on the reference also measures real robustness, and the two can be told apart.

## Step 1, already done (validation images only)

`src/r7_headroom.py` trained three networks without rotation and measured how much accuracy each interpolation costs them, for rotation, shear, zoom and translation. Its rules were fixed before measuring and chose the change (rotation, the first in the fixed order to qualify) and its size (±5 degrees, the smallest qualifying size above the screening value). Accuracy without a change was 88.5%. Loss in points, mean of both directions and three seeds:

| Rotation | nearest | bilinear | bicubic | reference |
|---|---|---|---|---|
| ±1° (screening) | 0.04 | 3.17 | 0.82 | -0.09 |
| **±5°** | 3.73 | **5.64** | 1.65 | 0.36 |
| ±15° | 27.99 | 16.56 | 10.24 | 7.40 |
| ±30° | 40.07 | 28.37 | 23.95 | 22.17 |

The other changes also qualified, at shear 15° (nearest 9.79, bilinear 8.28, reference 4.55), zoom 1.05 (bilinear 5.20, reference 0.13) and translation by half a pixel (bilinear 14.24, reference 0.01). A bilinear shift by half a pixel averages neighbouring pixels, so it blurs the image. All values are in `results/summary_r7_headroom.txt`.

In training, rotations are computed on the GPU. `python -I src/r7_train.py check` compares them with Pillow on 512 validation images. More than 99.88% of the pixels inside the disc are equal for both interpolations at every angle checked. The rest are ties for nearest neighbour and differences of one level for bilinear. Pillow cuts off the fraction of bilinear results, so the GPU version does the same.

## Fixed design

- **Data:** Imagenette, 320 px version (md5 `3df6f0d01a2c9592104656642f5e78a3`, as in torchvision). Training: all 9,469 images of the official training folder, including the validation images of step 1. Test: all 3,925 images of the official `val` folder. Images are cut to the central square and stored at 256 px, as in step 1.
- **Network and input:** as in step 1. A small residual network sees 64 px images and only a centred disc of radius 30 px, so it never sees the corners filled by a rotation. 80 epochs, last epoch used, nothing selected on validation. Crops, flips and colour changes as in step 1.
- **Arms:** no rotation, nearest, bilinear, reference. In the last three, each training image is rotated with probability 0.5, by an angle drawn evenly from ±20 degrees. Nearest and bilinear rotate the 64 px crop. The reference crops and rotates the 256 px image together, with bicubic interpolation, and then shrinks it.
- **Seeds:** 10 to 14, none used in step 1. With the same seed, all arms have the same starting weights, image order, crops, colours, angles and choice of images. In step 1 the bilinear loss at ±5 degrees differed by about 1 point between seeds, so five seeds give an interval of about ±0.7 points. No seeds are added afterwards.
- **Test changes:** rotations of ±1, ±5, ±15 and ±30 degrees, and translation by ±0.5 px, shear by ±15 degrees and zoom by 1.05 in both directions. Each is made with Pillow's nearest, bilinear and bicubic on the 64 px image, and with the reference, exactly as in step 1.
- **Primary measure:** accuracy in points.
- **Order:** the test images are decoded only after all 20 networks exist, and scored once. If a run crashes, the same seed is started again.

Gain(arm, tool) is the accuracy of the arm minus that of the arm without rotation, on images rotated by that tool. Inflation(arm) is its gain on its own tool minus its gain on the reference.

## Primary questions

- **B.** Inflation(bilinear) at ±5 degrees is above 0.
- **N.** Inflation(nearest) at ±15 degrees is above 0. In step 1 nearest qualified at 15 degrees (27.99 against 7.40 for the reference), not at 5.

Each passes only if two 95% intervals are above 0: a bootstrap over test images (20,000 samples, seed 20261221, networks averaged) and a t interval over the 5 seeds. The p value is the larger of the two. Holm correction over B and N at 0.05.

## Secondary, reported whatever they show

1. "Most of the gain is specific to the tool" is claimed only if own gain minus 2 x reference gain is above 0, by both intervals.
2. B and N at every rotation size, and for each direction.
3. Repair: the gain of every arm on every tool, minus its gain on images without a change. On the other tools it shows whether the repair transfers, for example from bilinear to bicubic or nearest.
4. **Other changes with the same interpolation.** The arms see only rotations. If the bilinear arm also gains more on bilinear translation, shear and zoom than on their reference, the network has learned the interpolation, not the rotation.
5. Ranking of each tool arm against the reference arm, on its own tool and on the reference, at every size. At ±15 and ±30 degrees the reference rotation costs 7 and 22 points, so there the ranking on the reference reflects real robustness to rotation.
6. Accuracy without a change for every arm.
7. Sensitivity: every contrast with the probability of the correct class.

Secondary results are not corrected for multiple tests.

## Expected results, written before training

| Contrast | Expected, points |
|---|---|
| Own gain, bilinear, ±5° | +3.5 to +5.5 |
| Gain on the reference, bilinear arm, ±5° | 0 to +1 |
| B | +2.5 to +5 |
| Own gain, nearest, ±15° | +18 to +27 |
| Gain on the reference, nearest arm, ±15° | +3 to +7 |
| N | +12 to +22 |

As in experiment 21, B and N largely follow from step 1: augmentation can mostly win back what the tool took away. Here the reference rotation also costs accuracy at larger angles, so the secondary results can show whether augmentation with a tool buys real robustness, and how much of the measured gain it is.

## What each outcome allows us to say

| Outcome | Claim |
|---|---|
| B and N | For image networks trained from scratch, part of the measured gain from rotation augmentation is specific to the interpolation used, for both common choices |
| B only | The same, for bilinear only |
| N only | The same, for nearest neighbour only |
| Neither | Reported as a failure |

## Limits

- One dataset, one small network, 64 px input with a disc mask. Larger images may need less interpolation, so the size of the effect may not carry over.
- The tools are Pillow's. torchvision uses Pillow for PIL images and its own grid sampling for tensors; the check above shows the two agree here.
- Pillow cuts off the fraction of bilinear results, which makes images about half a level darker on average. This is part of the tool and is not separated here.
- Training angles cover ±20 degrees. The ±30 degree test goes beyond them and is secondary.
- The bootstrap treats test images as independent. Imagenette may contain near duplicates.

## Run it

```
python -I src/r7_headroom.py prepare
run/22_r7_image.sh
```

The script stops unless this page and the code are on the public `main` and unchanged, and checks the archive's md5.
