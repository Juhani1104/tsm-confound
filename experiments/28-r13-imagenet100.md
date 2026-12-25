# 28. Experiment 26 on ImageNet-100, with test images never opened (pre-registered)

**Status:** registered when this file is merged into the public `main`. At that point no network has been trained on the full training data, and the test images (the 5,000 official ImageNet validation images of the 100 classes) have been downloaded, checked and counted, but never decoded by any of our scripts. This experiment was planned after experiment 26 (R11) and answers two of its limits: Imagewoof has 10 classes and 9,025 training images, and its test images had been scored before. Its design is that of experiment 26; its learning rate and expected values come from step 1, which used training images only.

**Question:** the question of experiment 26 on a larger and harder dataset. Does a network trained with torchvision's default TrivialAugmentWide (nearest neighbour) gain more on nearest-neighbour rotations than on rotations made by a high-resolution reference?

## Data

- **Images:** ImageNet-1k (ILSVRC 2012) from Hugging Face, `ILSVRC/imagenet-1k` at revision `49e2ee26f3810fb5a7536bbf732a7b07389a47b5`, as parquet. The sha256 of all 308 train and validation shards is in `index/imagenet1k_parquet.json`, and each download was checked against it.
- **Classes:** the 100 classes of CMC (Tian et al. 2020; `imagenet100.txt` of HobbitLong/CMC, md5 `9974508e5d4cc0098b70e8b6a0fe6067`), in `index/imagenet100.txt`. Labels 0–99 follow the sorted wnids. Hugging Face's labels are mapped through its `classes.py`, which is parsed, not run. All 126,689 training file names start with the wnid of their label.
- **Training images:** all 126,689 official train images of these classes, 754 to 1,300 per class.
- **Test images:** the 5,000 official validation images of these classes, 50 per class. They are kept as downloaded and decoded once, by `test`.
- **Storage:** as in experiments 23–26, every image is cut to its central square and resized to 448 px (bicubic). It is then kept as JPEG quality 95 without chroma subsampling, because the training images would take 76 GB as arrays. All images, test images included, are decoded by torchvision's `decode_jpeg` on the CPU. On 1,024 Imagewoof images, decoded pixels differ from the 448 px original by 1.0 grey level on average.

## Step 1, already done (training images only)

`src/r13_imagenet100.py` held out 50 official train images per class (5,000, seed 20261226) as validation images and trained on the other 121,689.

**Learning rate:** chosen from 0.01, 0.02 and 0.04 by the clean validation accuracy of the network without augmentation, seed 0. The scores were 93.62, 92.42 and 90.52, so the rate is **0.01**. Nothing else was selected.

**Arms:** the four arms of experiment 26, two seeds each (0 and 1), measured with its step-1 measure. Points of accuracy, mean of both directions [95% interval over images] (seed 0, seed 1):

| Validation images, two seeds | ±15° rotation | ±30° rotation | shear 15° |
|---|---|---|---|
| Loss of the network without augmentation, nearest / reference | 12.54 / 2.19 | 15.71 / 6.05 | 4.70 / 1.90 |
| Gain of the default (nearest) arm on nearest | +8.87 | +10.35 | +2.47 |
| Gain of the default arm on the reference | +0.03 [-0.30, +0.37] | +1.25 [+0.81, +1.69] | +0.10 |
| Inflation of the default arm | **+8.84 [8.12, 9.55]** (8.98, 8.69) | +9.10 [8.39, 9.82] | +2.38 [1.95, 2.81] |
| Default arm minus reference arm, tested with nearest / with the reference | +7.74 / -0.12 | +5.44 / -0.60 | +2.06 / -0.35 |

**Clean accuracy:** 93.59 without augmentation, 92.81 nearest, 93.13 bilinear, 93.01 reference.

The decision rule of experiments 22–24 is met: nearest at ±15° costs at least 5 points, and at least 3 more than the reference. It costs 12.54 points, which is 10.35 more than the reference.

All values are in `results/summary_r13_headroom.txt` and `results/r13_headroom.npz`.

## Fixed design

Exactly that of experiment 26 (and through it, experiment 24 with its amendment), with these differences:

- **Data and storage:** as above.
- **Training:** batch 128 instead of 32, 3 epochs instead of 30, learning rate 0.01 (cosine schedule over all steps), on all 126,689 training images. That is 380,000 training images seen per network, against 271,000 in experiment 26. Everything else is unchanged:
  - pretrained ResNet-50 V1 (`resnet50-0676ba61`), 224 px input and the disc mask of radius 105 px;
  - SGD with momentum 0.9, weight decay 1e-4, label smoothing 0.1;
  - crops (area 0.5 to 1), flips and light colour changes;
  - one TrivialAugmentWide operation per image, from its own random stream (seed + 1000);
  - the arms `none`, `nearest` (torchvision's default), `bilinear` and `reference`.
- **Hardware:** each network is trained on its own rented NVIDIA A100 (Modal), through `src/r13_modal.py`. Before uploading the code, `run/28_r13_imagenet100.sh` checks that it matches the public `main`.

**Unchanged from experiment 26:**
- seeds 10 to 14;
- the test changes (rotation by 1, 5, 15 and 30 degrees, translation 0.5 px, shear 15 degrees and zoom 1.05, in both directions);
- the tools (Pillow nearest, bilinear and bicubic at 224 px; the reference made at 448 px with bicubic, then shrunk);
- the measure, the intervals and all contrasts, through `src/r8_train.py` `report`.
- `check` compares the GPU rotation with Pillow's on 256 validation images before training.

## Primary question

- **N.** Inflation(nearest) at ±15 degrees is above 0, with both 95% intervals (images, seeds) above 0 and the larger p value below 0.05. Inflation(nearest) is the gain of the arm with torchvision's default interpolation on nearest-neighbour rotations, minus its gain on reference rotations. This is the only hypothesis test.

## Secondary

As in experiment 26. These are of most interest:

- the default arm's gain on reference rotations: is its gain in rotation robustness real?
- the default arm minus the reference arm, tested with nearest and with the reference: does the comparison of two implementations of the same recipe depend on the tool used to test them?
- inflation on shear, translation and zoom, which TrivialAugmentWide also trains with.

## Expected results, written before training

| Contrast | Expected, points |
|---|---|
| N (±15°) | +6 to +11.5 |
| Own gain of the default arm, ±15° | +6 to +11.5 |
| Gain of the default arm on the reference, ±15° | -1 to +1 |
| Inflation of the default arm, ±30° | +6 to +12 |
| Inflation of the default arm on nearest shear 15° | +1 to +4 |
| Default arm minus reference arm, ±15°, tested with nearest | +5 to +10.5 |
| Default arm minus reference arm, ±15°, tested with the reference | -1 to +1 |

## What each outcome allows us to say

| Outcome | Claim |
|---|---|
| N passes | On ImageNet-100, as on Imagewoof, a network trained with torchvision's default TrivialAugmentWide looks more robust to rotation when the test rotations are made with nearest neighbour than when they are made by a high-resolution reference. This holds on test images no earlier experiment had seen. The report gives its gain on the reference rotations. |
| N fails | The inflation of experiment 26 does not carry over to a 100-class dataset with this recipe. Reported as a failure. |

## Limits

- **Scope:** one recipe, one pretrained network and a disc mask. The ImageNet weights saw the training images, all 1,000 classes, during pretraining; the test images come from ImageNet's validation set, as in experiments 24–26.
- **Step 1:** used two seeds per arm.
- **Learning rate:** the lowest candidate scored best, so a lower rate might have been better still. The rule fixed the candidates in advance.
- **Storage:** JPEG storage at 448 px adds a small compression error that experiments 23–26 did not have. It is the same in every arm and for every tool.
- **Inherited from experiment 26:**
  - our GPU shear is about the image centre;
  - `report` prints the R8 heading "arms saw only rotations", which is wrong for these arms: they also saw shear and translation.

## Run it

```
ext/modaltool/bin/modal run src/r13_modal.py --step prepare   # downloads, checks and stores the images
ext/modaltool/bin/modal run src/r13_modal.py --step lr        # step 1
ext/modaltool/bin/modal run src/r13_modal.py --step arms
ext/modaltool/bin/modal run src/r13_modal.py --step measure   # writes results/summary_r13_headroom.txt
run/28_r13_imagenet100.sh
```

The Modal steps need a Modal token and a Modal secret `huggingface-secret` holding a Hugging Face token whose account accepted the ImageNet terms. `SMOKE=1 python -I src/r13_train.py smoke` runs everything locally on random images.
