# 25. Experiment 24 with a second architecture, DINOv2 ViT-S/14 (pre-registered)

**Status:** registered when this file is merged into the public `main`. At that point no DINOv2 network has been fine-tuned with rotation, and no image of the official Imagewoof `val` folder has been decoded.

**Question:** experiments 23 and 24 used one model, a ResNet-50. Does the same happen with a vision transformer? DINOv2 ViT-S/14 is fine-tuned on Imagewoof at 224 px with rotated copies made by one tool. Is the measured gain larger on images rotated by the same tool than on images rotated by a high-resolution reference? And can its size be predicted before training, from the damage the tool does to a network trained without rotation?

**Model:** DINOv2 ViT-S/14 (facebookresearch/dinov2 at commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8`, weights `dinov2_vits14_pretrain.pth`, sha256 `b938bf1b…60cd9`). It was trained without labels on LVD-142M with crops, flips, colour jitter, grayscale, blur and solarization, and no rotation. The torchvision transformers (ViT, Swin) and ConvNeXt were not used: their recipes include RandAugment or TrivialAugment, whose rotations would already expose them to the interpolations tested here.

## Step 1, already done (validation images only)

`src/r10_headroom.py` (Flowers102) and `src/r10w_headroom.py` (Imagewoof) fine-tuned three networks without rotation on the training part of experiments 23 and 24 and measured on their validation part. Everything else is as in those experiments.

**Recipe.** A first attempt kept R8's recipe (SGD, learning rate 0.001, 0.003 or 0.01). It failed: clean accuracy on Flowers102 val was 39.0, 35.7 and 23.8%, while the frozen network with a logistic-regression probe gets 99.3%. Its damage table (`results/summary_r10_headroom_sgd_failed.txt`) shows no damage anywhere and was not used for any choice. The recipe was then changed to the usual one for vision transformers: AdamW (weight decay 0.05), learning rate 1e-3 for the linear layer and LR for the transformer, one epoch of linear warm-up, then cosine, gradients clipped at norm 1; R8's batch, epochs, label smoothing, crops, flips and colour changes. LR was chosen on Flowers102 by clean val accuracy alone (rule fixed before measuring): 1e-5 (98.8%), 3e-5 (98.4%), 1e-4 (94.5%). Imagewoof uses 1e-5 without choosing again.

Loss in points, mean of both directions and three networks:

| Data, clean accuracy | Rotation | nearest | bilinear | bicubic | reference |
|---|---|---|---|---|---|
| Flowers102, 99.1% | ±1° | 0.03 | 0.10 | 0.08 | 0.05 |
| | ±5° | 0.10 | 0.15 | 0.08 | 0.07 |
| | ±15° | 1.18 | 0.18 | 0.10 | 0.08 |
| | ±30° | 0.78 | 0.44 | 0.34 | 0.28 |
| Imagewoof, 95.1% | ±1° | 0.04 | 0.42 | 0.21 | 0.07 |
| | ±5° | 0.55 | 0.34 | 0.18 | -0.04 |
| | **±15°** | **3.86** | 0.57 | 0.40 | 0.30 |
| | ±30° | 3.91 | 1.75 | 1.43 | 1.27 |

Other changes on Imagewoof: shear 15° costs 1.53 with nearest and 0.41 with the reference; a bilinear shift by half a pixel costs 0.98, the reference 0.02. All values are in `results/summary_r10_headroom.txt` and `results/summary_r10w_headroom.txt`.

**The decision rule of experiments 22–24 says STOP for both datasets.** On Imagewoof, nearest at ±15° costs 3.86 points, 3.56 more than the reference, but the rule asks for a damage of at least 5. We register this experiment anyway, for this reason, written here before any training with rotation: the 5-point threshold was set in experiment 22 to make sure there was something to detect. This experiment asks a different question (a second architecture, and a prediction of the size), and an excess damage of 3.56 points is several times the precision of experiment 24 (95% intervals of about ±0.5 points for N). Flowers102 is not used: at 99% clean accuracy there is almost nothing to lose (excess damage 1.1 points).

## Fixed design

Exactly that of experiment 24 (including its amendment), with these differences:

- **Network and recipe:** DINOv2 ViT-S/14 with a linear layer on the class token, all layers fine-tuned with the recipe above, LR 1e-5. `src/r10_train.py`.
- **Data:** the arrays of `src/r9_headroom.py prepare`, linked from `data/imagewoof/r10` (the run script checks the links).

Arms (none, nearest, bilinear, reference), seeds 10 to 14, training on all 9,025 images of the official train folder, rotations in training (±20°, probability 0.5), test on all 3,929 images of the official `val` folder scored once, the test changes, the measure and all contrasts of experiment 24 are unchanged.

## Primary question

- **N.** Inflation(nearest) at ±15 degrees is above 0, with both 95% intervals (images, seeds) above 0 and the larger p value below 0.05. This is the only hypothesis test.

## Registered prediction

- **P.** Before training, from step 1: N will lie in **[+1.8, +4.3]** points. This is 0.5 to 1.2 times the excess damage on Imagewoof val (3.56 points), the range of inflation divided by excess damage in experiments 21–24 wherever excess damage was above 0.5 points (0.53 to 1.15; excess damage = damage to the network without augmentation under the tool minus under the reference). P holds if the point estimate of N lies in this range. The report also gives the 95% intervals.

## Secondary

As in experiment 24, plus, at every rotation size and for both tool arms, the excess damage on the test images and inflation minus excess damage.

## Expected results, written before training

| Contrast at ±15° | Expected, points |
|---|---|
| Own gain, nearest | +2 to +4.5 |
| Gain on the reference, nearest arm | -0.5 to +1 |
| N | +1.8 to +4.3 |

## What each outcome allows us to say

| Outcome | Claim |
|---|---|
| N passes, P holds | Tool-specific inflation also appears in a self-supervised vision transformer, smaller than in the ResNet-50, and its size was predicted before training from the damage to a network trained without rotation |
| N passes, P fails | Inflation appears in this architecture; the prediction from excess damage was off, and we say by how much |
| N fails | The image claim for normal-size models is limited to ResNet-50; reported as a failure |

## Limits

- One transformer, one dataset, one recipe; a disc mask.
- Imagewoof's training images come from ImageNet's training set and its `val` folder from ImageNet's validation set. LVD-142M was assembled by retrieval from a large web pool; we did not check it for near-duplicates of the test images.
- The recipe was changed once in step 1 (above), before any damage under rotation was used.
- Real rotation costs these networks little, as in experiments 23 and 24.

## Run it

```
python -I src/r9_headroom.py prepare
mkdir -p data/imagewoof/r10 && ln -s ../v1/train.npz ../v1/val.npz data/imagewoof/r10/
run/25_r10_dinov2.sh
```
