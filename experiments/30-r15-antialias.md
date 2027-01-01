# 30. Must a held-out test implementation also antialias, and does its choice hold under a truth our code did not make? (pre-registered)

**Status:** registered when this file is merged into the public `main`. At that point no network has been trained on the full training data. The 3,669 images of the official Oxford-IIIT Pet test list have been downloaded and counted, but never decoded by any of our scripts. Pet was not used in experiments 1–29. The two planned tests come from exploratory checks done after experiment 29's registered result. Step 1, which used the official trainval list only, kept both as primary tests and gave the expected values.

**Question:** experiment 29 (R14, FGVC-Aircraft) passed its registered test C. At factor 0.25, the arm picked with a held-out implementation (torchvision's antialiased `Resize`) beat the arm picked with nearest by +7.83 points under our reference. Exploratory checks after it (`src/r14_truths.py`, `src/r14_dose.py`) found two things that this experiment tests prospectively:

- **Being held out is not enough.** Held-out implementations that do not antialias (PyTorch's bicubic without antialiasing, Pillow's nearest) picked the arm trained with nearest, as nearest did. Blurring before nearest moved the pick to the reference arm as the blur grew. So the rule needs a held-out implementation that also antialiases.
- **The truth is our own code.** The reference is one implementation of ours, so judging only by it is open to the charge of circular reasoning. The choice held under truths made from the original files with Pillow. Here every planned test must hold under two truths, the reference and Pillow's BOX filter applied to the original file.

## Data

- **Images:** the Oxford-IIIT Pet dataset (Parkhi et al. 2012).
  - `images.tar.gz` (md5 `5c4f3ee8e5d25df40f4fd59a7f44e54c`, 791,918,971 bytes) and `annotations.tar.gz` (md5 `95a8c909bbe2e81eed6a22bccdf3f68f`, 19,173,078 bytes), from the Oxford VGG site (now served at `thor.robots.ox.ac.uk/pets/`). Both checksums are the ones torchvision records.
  - Labels are the 37 breeds.
  - The official lists `annotations/trainval.txt` and `test.txt` give trainval 3,680 and test 3,669 images.
- **Storage:** each image's central square is resized to 448 px (bicubic) and kept as an 8-bit array. Test images are kept as downloaded and decoded once, by `test`.
- **Small originals:** most Pet images are smaller than this. In step 1, the short side was below 448 px for 3,501 of 3,680 trainval images (median about 335 px) and below 224 px for 186. So the 448 px copy is nearly always enlarged. Here the reference has little more resolution than the 224 px image. The question is about antialiasing, which does not need it.

## Step 1, already done (trainval only)

`src/r15_headroom.py` split the official trainval list: within each breed, in name order, alternately into train (1,841) and val (1,839). It fine-tuned on train and measured on val. Its plan, including the rule below, was committed before any Pet image was decoded.

**Rule fixed before measuring:** C, and separately A, becomes a primary test if, on val, its two picks differ and its value is at least 1 point under both truths. A test that misses this is secondary only. If both miss, the experiment is not run.

**Result** (`results/summary_r15_headroom.txt`; 1,839 val images, seeds 0 and 1; points, 95% interval over images):

| Quantity | Step 1 |
|---|---|
| C under the reference: factor 0.25, judging half, arm picked with `antialias` (`ds_reference`) minus arm picked with `nearest` (`ds_nearest`) | +3.26 [+1.69, +4.84] |
| C under `orig_box` | +2.56 [+1.09, +4.03] |
| A under the reference: arm picked with `antialias` minus arm picked with `bicubic_noaa` (also `ds_nearest`) | +3.26 [+1.69, +4.84] |
| A under `orig_box` | +2.56 [+1.09, +4.03] |
| C under `orig_lanczos` (secondary truth) | +2.61 [+1.09, +4.19] |
| Factor 0.25: arms picked with `area`, and with the Gaussian blur at every strength (0.5, 1, 1.5, 2) | all `ds_reference` |
| Factor 0.25: arm picked with `bilinear` and with `pil_nearest` (`ds_bilinear`), against `ds_reference`, under the reference | +2.29 [+0.82, +3.75] |
| Factor 0.375: arm picked with `nearest`, `bilinear` and `bicubic_noaa` (`ds_nearest`), against `ds_reference`, under the reference | +1.03 [−0.16, +2.23] |
| Factor 0.25: error of the estimate of `ds_nearest`'s gain, with `nearest` / `antialias` (under the reference) | +3.70 / −0.90 |
| Clean accuracy: `none`; `ds_reference` | 91.05; 90.95 |

**Decision:** under both truths the two picks differ and the value is at least 1, for C and for A. So both are primary tests.

`nearest` and `bicubic_noaa` picked the same arm, so in step 1 A equals C. In the registered run they may pick differently, so A and C are tested separately.

At 0.5 and 0.75, no implementation's pick cost more than 0.4 points under any truth, so there was little to choose there.

**Seeds:** the per-seed values of C under the reference were 5.11 and 1.41. With so large a spread, 5 seeds could leave the seed interval near 0 even if the effect is real. So the registered run uses 8 seeds (32 networks; 35 were loaded at once in experiment 29).

## Fixed design

Exactly step 1, with the seeds, training data and test data of a registered run.

- **Network and recipe:** as in experiments 24 and 29:
  - torchvision ResNet-50 with the IMAGENET1K_V1 weights;
  - all layers fine-tuned for 30 epochs: SGD with momentum 0.9, learning rate 0.01 (cosine), weight decay 1e-4, batch 32, label smoothing 0.1;
  - 224 px input made from the 448 px image, seen through a centred disc of radius 105 px;
  - random resized crops (area 0.5 to 1), flips and light colour changes;
  - the last epoch is kept, and nothing is selected.
- **Arms**, four, all made by the lower-resolution batch of experiment 27 (`src/r12_headroom.py`):
  - `none`: no further change.
  - `ds_nearest`, `ds_bilinear`, `ds_reference`: with probability 0.5, a lower resolution with a factor drawn from U[0.25, 1]. The image is shrunk with `torch.nn.functional.interpolate`'s defaults (nearest, no antialiasing), with bilinear without antialiasing, or directly from the 448 px image with antialiased bicubic. It is then resized back to 224 px (bilinear).
- **Random numbers:** all arms of a seed share the crops, flips, colours and batch order. The lower-resolution draws come from a second stream (seed + 1000).
- **Test changes:** lower resolution with factors 0.75, 0.5, 0.375 and 0.25. Each is made from the 224 px image down to 224 f px, and back to 224 px with bilinear, unless noted:
  - `nearest` and `bilinear` (as in the arms), the training tools;
  - `antialias` (torchvision `Resize`'s default) and `area` (box average): held out, antialiased;
  - `bicubic_noaa` (PyTorch bicubic, `antialias=False`) and `pil_nearest` (Pillow's NEAREST): held out, not antialiased, as in `src/r14_truths.py`;
  - `gauss0.5`, `gauss1`, `gauss1.5`, `gauss2`: a Gaussian blur, sigma = s × (1/f − 1)/2, then nearest, as in `src/r14_dose.py`. s = 1 is scikit-image's default antialiasing.
- **Truths:**
  - `reference`: the 448 px image straight to 224 f px with antialiased bicubic, as in experiment 29;
  - `orig_box`: the original file's central square at full resolution, straight to 224 f px with Pillow's BOX filter, which averages the area each output pixel covers, as a sensor with larger pixels would;
  - `orig_lanczos`: the same with Pillow's LANCZOS (secondary only).
- **Seeds and data:**
  - seeds 10 to 17;
  - training on the official trainval list (3,680 images, the train and val arrays of step 1 together);
  - test on all 3,669 images of the official test list, decoded and scored once.
- **Intervals:**
  - bootstrap over images (20,000 draws, seed 20261227);
  - t over the 8 seeds.
- **Code:** `src/r15_train.py`, which uses `src/r15_headroom.py` for everything else, run by `run/30_r15_antialias.sh`.

## Primary questions

Both are at factor 0.25, with candidates `ds_nearest`, `ds_bilinear` and `ds_reference`.

**Picking and judging.**
- The test images are sorted by name and split by position. Even positions (1,835 images) are for picking. Odd positions (1,834 images) are for judging.
- On the picking half, each test implementation picks the candidate with the highest accuracy (mean of the 8 seeds). A tie goes to the first candidate in the order above.
- On the judging half, the picks are compared under a truth, per seed and image.

**C, replication of experiment 29:** the arm picked with `antialias` minus the arm picked with `nearest`.

**A, antialiasing is needed:** the arm picked with `antialias` minus the arm picked with `bicubic_noaa`.

**Passing.** A test passes only if it passes under both truths, `reference` and `orig_box`. Under each truth, both 95% intervals (images, seeds) must lie above 0. If the two implementations pick the same arm, the test is 0, and it fails.

**Error rate.** Requiring both truths is an intersection-union test, so it needs no further correction. C and A are each one-sided at 2.5%, so together their false-positive rate is at most 5%.

## Secondary

For every factor, the report gives:
- the damage to `none` under every implementation and truth;
- the gain of every arm under every implementation and truth;
- the error of every implementation's estimate of `ds_nearest`'s gain, under each truth;
- for every implementation and every truth, the arm it picks, and its regret on the judging half against the best arm there.

It also gives the clean accuracy of every arm. These are of most interest:
- C and A under `orig_lanczos`;
- the picks of `area` and of `pil_nearest`, the second implementation of each kind;
- the Gaussian blur at each strength: from which strength on the pick at 0.25 is `ds_reference`.

## Expected results, written before training

From step 1, widened because the registered run trains on twice the images and uses 8 seeds.

| Quantity | Step 1 | Expected |
|---|---|---|
| C under the reference (primary) | +3.26 | +1 to +7 |
| C under `orig_box` (primary) | +2.56 | +0.5 to +6 |
| A under the reference (primary) | +3.26 | +1 to +7 |
| A under `orig_box` (primary) | +2.56 | +0.5 to +6 |
| Arm picked at 0.25 with `antialias`; with `nearest` and with `bicubic_noaa` | `ds_reference`; `ds_nearest` | `ds_reference`; not `ds_reference` |
| Arm picked at 0.25 with `area`, and with `gauss1`, `gauss1.5`, `gauss2` | `ds_reference` | `ds_reference` |
| Factor 0.375: `ds_reference` minus the arm picked with `nearest`, under the reference | +1.03 | 0 to +3 |
| Factor 0.25: error of `nearest`'s estimate of `ds_nearest`'s gain, under the reference | +3.70 | +1 to +7 |
| Clean accuracy of `none` | 91.05 | 87 to 96 |

## What each outcome allows us to say

| Outcome | Claim |
|---|---|
| C and A pass | On a second dataset, under our reference and under a truth made by other code from the original files, a held-out antialiased test picked a better arm than both the training tool and a held-out test without antialiasing. The rule is: test with an implementation that no candidate was trained with and that antialiases. |
| C passes, A fails | The held-out antialiased test picked better than the training tool, as in experiment 29. That antialiasing is needed was not shown here; the paper keeps it as an exploratory finding of experiment 29. |
| C fails, A passes | The held-out antialiased test beat the held-out test without antialiasing but not, significantly, the training tool. Reported as such. |
| Both fail | The rule was not confirmed on Pet. Experiment 29's result stands for FGVC-Aircraft only. |
| A test passes under one truth only | It fails. The report gives both truths. |

## Limits

- **Post hoc choices.** The need for antialiasing, the second truth and the Gaussian strengths come from exploratory checks of experiment 29, done after its result. They are tested here on new data.
- **What counts as antialiased.** Both truths antialias, as a camera does: each sensor pixel averages the light over its area. A truth without it would favour tests without it. That antialiasing is the physically right truth is an argument, not a result of this experiment.
- **Small originals.** Most Pet originals are smaller than 448 px, so the reference here has little extra resolution (see Data).
- **Scope.** One pretrained network, one dataset, one change (lower resolution), a disc mask and 8 seeds. C and A judge on 1,834 images. If `nearest` and `bicubic_noaa` pick the same arm, C and A are equal.

## Run it

```
python -I src/r15_headroom.py prepare
python -I src/r15_headroom.py train
python -I src/r15_headroom.py measure > results/summary_r15_headroom.txt
run/30_r15_antialias.sh
```

## Amendment, 2026-12-31: a re-execution, because the first run's files cannot be reached

**What happened.** The registered run was started on the machine that ran experiments 22–30 (RTX 3060 Ti), after this file was merged on 2026-12-29. Its files are on that machine, which we cannot reach before about 2027-01-20. These are the checkpoints, `results/r15_test.npz` and `results/summary_r15_test.txt`. No one has the numbers. One author recalls, without the files, that it may not have passed. This is unverified.

**What is done now.** The run is executed once more on Modal (`src/r15_modal.py`). The rules, code, seeds (10–17) and data checksums are those above. The rule and code files must match the public `main` at 139483d; the runner checks their hashes inside the machine. The GPU type is recorded. Nothing is tuned. The networks are new ones, so the numbers will not be bit-identical to the first run.

**Deviations, disclosed in the paper:**
- The test images are decoded and scored a second time, although the design says once. The first run's scores were never seen.
- A different GPU and software build are used.

**Commitments, fixed before this run starts:**
1. It is run once. Whatever it gives is reported, pass or fail.
2. When the first run's files are recovered, both are reported side by side. If they disagree on pass or fail for C or A, the first run is the registered result. This one is then reported as a replication on other hardware.
3. If the first run's files are never recovered, this run is reported as the registered result, with this amendment.
