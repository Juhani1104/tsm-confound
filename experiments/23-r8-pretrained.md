# 23. Does the inflation remain for a pretrained ResNet-50 at 224 px? (pre-registered)

**Status:** registered when this file is merged into the public `main`. At that point no network has been fine-tuned on this data with rotation, and no image of the official Flowers102 test split has been decoded.

**Question:** Experiment 22 found the inflation with small networks trained from scratch at 64 px. A reviewer will ask whether it remains for the usual setting: a pretrained network fine-tuned at 224 px. Here an ImageNet-pretrained ResNet-50 is fine-tuned on Oxford Flowers102, with rotated copies made by one tool. Is the measured gain larger on images rotated by the same tool than on images rotated by a high-resolution reference?

Flowers102 is not part of ImageNet. The pretrained weights are torchvision's IMAGENET1K_V1 (`resnet50-0676ba61`), trained with crops and flips only. The V2 weights are not used, because their recipe includes TrivialAugment, whose rotations would already have shown the network the interpolations tested here.

## Step 1, already done (official val split only)

`src/r8_headroom.py` fine-tuned three networks without rotation on the official train split and measured how much accuracy each interpolation costs them on the official val split (1,020 images). Its rules, the same as in experiment 22, were fixed before measuring. Accuracy without a change was 93.0%. Loss in points, mean of both directions:

| Rotation | nearest | bilinear | bicubic | reference |
|---|---|---|---|---|
| ±1° (screening) | 0.18 | 1.14 | -0.07 | -0.05 |
| ±5° | 2.58 | 0.93 | 0.02 | -0.03 |
| **±15°** | **8.38** | 1.24 | 0.33 | 0.38 |
| ±30° | 5.28 | 2.19 | 1.13 | 1.06 |

Rotation qualifies at ±15 degrees, with nearest neighbour only. Nearest neighbour is the default interpolation of torchvision's `RandomRotation`, `RandAugment` and `TrivialAugmentWide`. Shear, zoom and translation do not qualify. All values are in `results/summary_r8_headroom.txt`.

Step 1 also shows what this setting cannot test:

- At 224 px, bilinear costs little (1.24 points at ±15°, against 16.56 at 64 px in experiment 22).
- Real rotation costs these networks little: the reference loses at most 1.06 points, even at ±30°. Flowers are photographed from many angles. So the gain on the reference has little room, and a change of ranking on the reference side is not expected to be visible here.
- The nearest loss is larger at ±15° than at ±30°. This is reported as found and not explained.

In training, rotations are computed on the GPU. `python -I src/r8_train.py check` compares them with Pillow at 224 px: at least 99.87% of the pixels inside the disc are equal for both interpolations at every angle checked.

## Fixed design

- **Data:** Oxford Flowers102 (md5 of `102flowers.tgz` `52808999861908f626f3c1f4e79d11fa`, as in torchvision). Training: the official train and val splits together, 2,040 images. Test: all 6,149 images of the official test split. Images are cut to the central square and stored at 448 px, as in step 1.
- **Network and fine-tuning:** as in step 1. All layers are fine-tuned for 30 epochs; the last epoch is used and nothing is selected on held-out data. Networks see 224 px and only a centred disc of radius 105 px.
- **Arms:** no rotation, nearest, bilinear, reference. In the last three, each training image is rotated with probability 0.5, by an angle drawn evenly from ±20 degrees, as in experiment 22. Nearest and bilinear rotate the 224 px crop. The reference crops and rotates the 448 px image together, with bicubic interpolation, and then shrinks it.
- **Seeds:** 10 to 14, none used in step 1. With the same seed, all arms have the same new output layer, image order, crops, colours, angles and choice of images. In step 1 the nearest loss at ±15° differed by up to 2.2 points between seeds, so five seeds give an interval of roughly ±1.2 points. No seeds are added afterwards.
- **Test changes:** as in experiment 22: rotations of ±1, ±5, ±15 and ±30 degrees, translation by ±0.5 px, shear by ±15 degrees and zoom by 1.05 in both directions, each with Pillow's nearest, bilinear and bicubic on the 224 px image and with the reference.
- **Primary measure:** accuracy in points.
- **Order:** the test images are decoded only after all 20 networks exist, and scored once. If a run crashes, the same seed is started again.

Gain(arm, tool) is the accuracy of the arm minus that of the arm without rotation, on images changed by that tool. Inflation(arm) is its gain on its own tool minus its gain on the reference.

## Primary question

- **N.** Inflation(nearest) at ±15 degrees is above 0.

It passes only if two 95% intervals are above 0: a bootstrap over test images (20,000 samples, seed 20261221, networks averaged) and a t interval over the 5 seeds, and the larger of the two p values is below 0.05. There is one primary question, so no correction.

## Secondary, reported whatever they show

1. "Most of the gain is specific to the tool": own gain minus 2 x reference gain, for nearest at ±15°.
2. Inflation of both tool arms at every rotation size, and for each direction.
3. Repair: the gain of every arm on every tool, minus its gain on images without a change.
4. Other changes with the same interpolation, as in experiment 22. Step 1 leaves them little room.
5. Ranking of each tool arm against the reference arm, on its own tool and on the reference. Step 1 leaves the reference side little room.
6. Accuracy without a change for every arm.
7. Sensitivity: every contrast with the probability of the correct class.

Secondary results are not corrected for multiple tests.

## Expected results, written before training

| Contrast at ±15° | Expected, points |
|---|---|
| Own gain, nearest | +5 to +8.5 |
| Gain on the reference, nearest arm | -0.5 to +1 |
| N | +4 to +8.5 |

As in experiments 21 and 22, N largely follows from step 1. What step 1 cannot tell us is whether fine-tuning a pretrained network learns to repair the nearest-neighbour damage as a network trained from scratch did.

## What each outcome allows us to say

| Outcome | Claim |
|---|---|
| N | Part of the measured gain from torchvision's default rotation augmentation is specific to nearest-neighbour interpolation, also for a pretrained ResNet-50 fine-tuned at 224 px |
| Not N | Reported as a failure. The claim of experiment 22 is then limited to small networks at low resolution |

## Limits

- One dataset, one pretrained model, one fine-tuning recipe, a disc mask.
- At 224 px the bilinear effect seen at 64 px is mostly absent (step 1). The claim for this setting concerns nearest neighbour.
- Real rotation costs little on Flowers102, so this experiment says little about how much rotation augmentation helps against real rotations.
- The tools are Pillow's; torchvision uses Pillow for PIL images.
- The bootstrap treats test images as independent.

## Run it

```
python -I src/r8_headroom.py prepare
run/23_r8_pretrained.sh
```

The script stops unless this page and the code are on the public `main` and unchanged, and checks the md5 of the data and the hash of the weights.
