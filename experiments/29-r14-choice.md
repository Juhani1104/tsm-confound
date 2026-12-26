# 29. A test with an implementation no candidate was trained with: does it give the right estimate and the right choice? (pre-registered)

**Status:** registered when this file is merged into the public `main`. At that point no network has been trained on the full training data, and the 3,333 images of the official FGVC-Aircraft test split have been downloaded and counted, but never decoded by any of our scripts. FGVC-Aircraft was not used in experiments 1–28. The question and the two planned tests come from an exploratory analysis of experiments 22–28, done after their results. Step 1, which used the official train and val splits only, kept one of them, C, as the primary test, and gave the expected values.

**Question:** in experiments 22–28, a test made with the implementation used in training overstated what the augmentation gave, and sometimes reversed the ranking of the arms. A reference made from a higher-resolution source fixes this, but needs the source and a careful implementation. The exploratory analysis of experiments 22–28 (`src/decisions.py`, `results/summary_decisions.txt`) suggested a simpler remedy that anyone can apply: test every candidate with an implementation of the change that none of the candidates was trained with. `src/toolcheck.py` packages this check. Here it is tested prospectively, on a dataset none of the earlier experiments used, for two decisions:

- **E, the estimate.** How much robustness does the default recipe add? For rotation in experiments 22–28, testing with the training tool overstated the gain of torchvision's default (nearest) by 0.5 to 21 points. A held-out implementation (Pillow's bicubic) was 0.42 points from the reference on average.
- **C, the choice.** Which implementation should one train with? At a lower resolution, factor 0.25 (experiment 27), testing with the training tool picked the arm trained with that tool. Under the reference, that arm was 2.21 points worse than the best arm. Testing with a held-out implementation (torchvision's antialiased `Resize`) picked the best arm.

For rotation, the arms of the pretrained networks differed by only 0.3–0.4 points under the reference, so there was little to choose. At factor 0.25, the training tool overstated the gain by only about 1 point. So rotation tests E and the lower resolution tests C. This split was chosen after seeing experiments 22–28.

## Data

- **Images:** FGVC-Aircraft 2013b (Maji et al. 2013), `fgvc-aircraft-2013b.tar.gz` from the Oxford VGG site, md5 `d4acdd33327262359767eeaa97a4f732`, 2,753,340,328 bytes, as the server reported. The labels are the 100 variants (`variants.txt`), and the official lists `images_variant_{train,val,test}.txt` give the splits: train 3,334, val 3,333, test 3,333 images.
- **Storage:** each image loses its bottom 20 rows, which hold a copyright banner, as the dataset's README says. Its central square is then resized to 448 px (bicubic) and kept as an 8-bit array. Test images are kept as downloaded and decoded once, by `test`.

## Step 1, already done (train and val only)

`src/r14_headroom.py` fine-tuned on the official train split and measured on the official val split. Its plan, including the rule below, was committed before any image was decoded.

**Rule fixed before measuring:**
- E becomes a primary test if, on val, |E1| ≤ 0.5 and E2 ≥ 2.
- C becomes a primary test if the two tests pick different arms and C ≥ 1.
- A part that misses its condition is secondary only. If both miss, the experiment is not run.

**Result** (`results/summary_r14_headroom.txt`; 3,333 val images, seeds 0 and 1; points, 95% interval over images):

| Quantity | Step 1 |
|---|---|
| E1: rotation 15°, gain of `ta_nearest` tested with `bicubic` minus with the reference | +0.93 [+0.53, +1.34] |
| the same with `spline` | +0.39 [+0.05, +0.74] |
| E2: the same with `nearest` | +16.41 [+15.25, +17.58] |
| C: factor 0.25, judging half, under the reference: arm picked with `antialias` (`ds_reference`) minus arm picked with `nearest` (`ds_nearest`) | +9.09 [+7.41, +10.83] |
| the same with `area` (picks `ds_reference`) | +9.09 [+7.41, +10.83] |
| Rotation 15°: arm picked with `bicubic` (`ta_reference`) minus arm picked with `nearest` (`ta_nearest`) | +2.00 [+0.98, +3.02] |
| Rotation 30°: the same (`ta_bilinear` against `ta_nearest`) | +1.20 [+0.14, +2.27] |
| Factor 0.25: error of the estimate of `ds_nearest`'s gain, with `nearest` / `antialias` / `area` | +3.74 / +0.29 / +1.40 |
| Clean accuracy: `none`; best arm (`ta_reference`) | 72.22; 73.67 |

**Decision:** |E1| = 0.93 is above 0.5, so E is secondary only. The two tests picked different arms and C = 9.09 ≥ 1, so C is the one primary test.

The held-out estimate missed by about one eighteenth of the training tool's error, but not by 0.5 or less. Unlike the pretrained networks of experiments 24–26, the rotation arms here differed by 2 points under the reference, so the choice also mattered for rotation. That comparison stays secondary.

Before training, `src/r14_headroom.py check` compared the second held-out rotation with Pillow, on 64 val images. scipy, with spline order 0 and 1 and the same map, matched Pillow's nearest and bilinear on 99.9–100% and about 51.5% of pixels. With order 1, no pixel was off by more than 1 grey level. With order 0, at most 0.08% were, all at ties on pixel boundaries. Pillow's bilinear drops fractions. So the spline tool rotates by exactly Pillow's geometry. At factor 0.25, the area tool equals a 4 × 4 box average.

## Fixed design

Exactly step 1, with the seeds, training data and test data of a registered run.

- **Network and recipe:** as in experiment 24 (R9):
  - torchvision ResNet-50 with the IMAGENET1K_V1 weights;
  - all layers fine-tuned for 30 epochs: SGD with momentum 0.9, learning rate 0.01 (cosine), weight decay 1e-4, batch 32, label smoothing 0.1;
  - 224 px input made from the 448 px image, seen through a centred disc of radius 105 px;
  - random resized crops (area 0.5 to 1), flips and light colour changes;
  - the last epoch is kept, and nothing is selected.
- **Arms**, seven:
  - `none`: no further change.
  - `ta_nearest`, `ta_bilinear`, `ta_reference`: one TrivialAugmentWide operation per image, as in experiment 26 (R11). The five geometric operations use nearest neighbour (torchvision's default), bilinear, or the 448 px image with bicubic followed by the usual shrink.
  - `ds_nearest`, `ds_bilinear`, `ds_reference`: with probability 0.5, a lower resolution with a factor drawn from U[0.25, 1], as in experiment 27 (R12). The image is shrunk with `torch.nn.functional.interpolate`'s defaults (nearest, no antialiasing), with bilinear without antialiasing, or directly from the 448 px image with antialiased bicubic. It is then resized back to 224 px (bilinear).
- **Random numbers:** all arms of a seed share the crops, flips, colours and batch order. The TrivialAugmentWide and lower-resolution draws come from a second stream (seed + 1000).
- **Test changes,** each made by five implementations:
  - **Rotation** by 5°, 15° and 30°, both directions averaged:
    - `nearest` and `bilinear` (Pillow), the training tools;
    - `bicubic` (Pillow), held out;
    - `spline` (scipy.ndimage, cubic spline, the same map), held out, from a second library;
    - `reference`: bicubic on the 448 px image, then the usual shrink.
  - **Lower resolution** with factors 0.75, 0.5, 0.375 and 0.25:
    - `nearest` and `bilinear` (as in the arms), the training tools;
    - `antialias` (bilinear with antialiasing from 224 px, torchvision `Resize`'s default), held out;
    - `area` (box average, as OpenCV's `INTER_AREA`), held out;
    - `reference` (as in the arm).
  - Every way back to 224 px is bilinear.
- **Seeds and data:**
  - seeds 10 to 14;
  - training on the official train and val splits (6,667 images);
  - test on all 3,333 images of the official test split, decoded and scored once.
- **Intervals:**
  - bootstrap over images (20,000 draws, seed 20261227);
  - t over the 5 seeds.
- **Code:** `src/r14_train.py`, which uses `src/r14_headroom.py` for everything else, run by `run/29_r14_choice.sh`.

## Primary question

**Gain.** An arm's gain is its accuracy minus that of `none` on the same changed images, in points, averaged over the two rotation directions.

**C, the choice.** At factor 0.25, the candidates are `ds_nearest`, `ds_bilinear` and `ds_reference`.
- The test images are sorted by image id and split by position. Even positions (1,667 images) are for picking. Odd positions (1,666 images) are for judging.
- On the picking half, each test picks the candidate with the highest accuracy (mean of the 5 seeds). A tie goes to the first candidate in the order above.
- **C** is the accuracy, on the judging half and under the reference, of the arm picked with `antialias` minus that of the arm picked with `nearest`, per seed and image. Both 95% intervals (images, seeds) must lie above 0.
- If both tests pick the same arm, C is 0, and it fails.

**Error rate.** C is a one-sided test with 95% intervals, so its false-positive rate is at most 2.5%. There is no other hypothesis test.

**E, the estimate, now secondary.** At rotation 15°, for the default arm `ta_nearest`, the report still gives, with the same intervals:
- **E1:** its gain tested with `bicubic` minus its gain tested with the reference, and whether both intervals lie within (−1, +1);
- **E2:** its gain tested with `nearest` minus its gain tested with the reference, and whether both intervals lie above +1.

These are descriptions, not a test of the experiment.

## Secondary

For every angle and factor, the report gives:
- the damage to `none` under every implementation;
- the gain of every arm under every implementation;
- the error of every implementation's estimate of the default arm's gain;
- for every test, the arm it picks, and its regret on the judging half against the best arm there;
- the arm picked with each held-out implementation, minus the arm picked with `nearest` and with each arm's own tool.

It also gives the clean accuracy of every arm, and what `src/toolcheck.py` reports for rotation 15° and factor 0.25, with and without the reference. These are of most interest:

- E1 with `spline`, the second held-out implementation;
- C with `area`, the second held-out implementation;
- the same comparisons for rotation, among the three `ta_` arms, at 15° and 30°.

## Expected results, written before training

From step 1, widened because the registered run trains on twice the images (train and val) and uses 5 seeds.

| Quantity | Step 1 | Expected |
|---|---|---|
| C (primary) | +9.09 | +4 to +14 |
| Arms picked for C, with `antialias` and with `nearest` | `ds_reference`, `ds_nearest` | the same |
| C with `area` in place of `antialias` | +9.09 | +4 to +14 |
| E1 (`bicubic`) | +0.93 | −0.5 to +2 |
| E1 with `spline` | +0.39 | −0.7 to +1.3 |
| E2 (`nearest`) | +16.41 | +9 to +24 |
| Rotation 15°: arm picked with `bicubic` minus arm picked with `nearest` | +2.00 | 0 to +4 |
| Factor 0.25: error of `nearest`'s estimate of `ds_nearest`'s gain | +3.74 | +1 to +7 |
| Clean accuracy of `none` | 72.22 | 74 to 86 |

## What each outcome allows us to say

| Outcome | Claim |
|---|---|
| C passes | On a dataset not used before, a test with an implementation that no candidate was trained with picked an implementation to train with that was better, under the reference, than the one picked by testing with the training tool. |
| C fails | The remedy was not shown to improve the choice on this dataset. Reported as such, together with the exploratory analysis it came from. |

Whatever C gives, E1 and E2 are reported as descriptions: how far the held-out and the training-tool estimates of the default recipe's gain were from the reference.

## Limits

- **Post hoc choices.** The remedy, and the split of rotation for E and lower resolution for C, were chosen after experiments 22–28. Step 1 then kept C only. Bicubic and antialias were the held-out implementations of that analysis. Spline and area were added in the plan of step 1, before any image was decoded.
- **What counts as right.** "Right" means the reference, which is itself one implementation (bicubic on a source of twice the resolution, then an antialiased shrink).
- **What counts as held out.** An implementation is held out only with respect to the candidates. Had one candidate been trained with bicubic, bicubic would not qualify.
- **Scope.** One pretrained network, one dataset, one recipe, a disc mask and 5 seeds. C judges on 1,666 images.

## Run it

```
python -I src/r14_headroom.py prepare
python -I src/r14_headroom.py check
python -I src/r14_headroom.py train
python -I src/r14_headroom.py measure > results/summary_r14_headroom.txt
run/29_r14_choice.sh
```
