# 32. Zoom: a registered test of when inflation costs a choice

**Status:** registered when this file and its code are merged into the public `main`. Only stages 0 and 1 have run, on random data and test patterns: no network has been trained on the three datasets with zoom or scored on them under zoom. The design check `src/r17_design.py` (`results/summary_r17_design.txt`) uses experiment 31's scores only.

## Why this experiment

Experiment 31 found two results:
- Testing with the implementation used in training inflates the measured gain of augmentation (H1).
- A held-out test implementation improves the choice of augmentation, mainly for downsampling (H2).

An exploratory analysis afterwards (`src/r16_mechanism.py`, `results/summary_r16_mechanism.txt`) described which settings cost a choice. In it, a is the arm trained with the implementation t, and r is the reference arm.

- **An identity:** S(a, t) − S(r, t) = D − cost, where D = infl(a) − infl(r) and cost = S(r, T) − S(a, T).
  - The network without augmentation cancels, so an inflation shared by every arm cannot change a choice.
  - Between two candidates, choosing with t costs nothing when its ranking agrees with the truth's. When the rankings disagree, it costs the accuracy gap between the two arms.
- **Cost depends on the change.**
  - Rotation: the signed cost was below 1 point in 45 of 46 points of experiments 23–30 (negative values included).
  - Lower resolution at factor 0.25: the cost was +2.73, +7.66 and +4.39.
- **Neither measure on the network without augmentation that was tested predicts the cost.**

Our explanation, proposed after seeing those results:

> Training with t costs accuracy under the truth when the truth's change removes detail that t keeps as aliasing. The network learns to use that aliasing, which the truth does not contain. When t loses at least as much detail as the truth, training with t costs little, although the gain measured with t is still inflated.

It was built on rotation and lower resolution. This experiment tests it on a change chosen in advance, with three predictions.

**Zoom** is a random change of scale about the image centre: `RandomAffine(scale=...)` in torchvision, whose default interpolation is nearest neighbour. Experiment 23 tested zoom 1.05 in both directions on rotation-trained networks. Here are the first zoom-trained arms, and the first tests at these strengths.

1. **Direction.**
   - Zoom out shrinks the content. The truth, a camera farther away, averages the area of each pixel. Nearest-neighbour sampling of the 224 px image does not, so it aliases. **Predicted: cost > 0.**
   - Zoom in enlarges the centre. The truth, a camera closer, has more detail than any tool can make from the 224 px image. **Predicted: the gain is inflated, but the cost is small.**
2. **Aliasing.** Consider an arm trained with the same geometry, canvas and nearest-neighbour sampling, but with a low-pass filter before the sampling. The filter removes the aliasing; it also weakens some detail below the new Nyquist frequency. **Predicted: at zoom out this arm does better under the truth than the nearest arm.**
3. **Choice.**
   - At zoom out, a held-out antialiased implementation chooses a better arm than nearest.
   - At zoom in, nearest's choice loses little against the truth's own choice.

## Design

Everything not stated here is as in experiment 31 (`experiments/31-grid.md`): datasets and their lists, calibration split, recipes, seeds, test images as decoded there, one GPU type (A10G), and the image for Modal (torchvision 0.23.0).

| Factor | Levels |
|---|---|
| Datasets | Food-101, DTD, Caltech-256 |
| Networks | ResNet-50 IMAGENET1K_V1 and DINOv2 ViT-S/14, with the disc mask of radius 105 px (as in experiment 31) |
| Seeds | 100–104 |
| Arms | `none`: experiment 31's 30 networks, reused (checked in stage 2). New: `nearest`, `lowpass`, `reference` (90 networks) |
| Strengths (scale s) | zoom out 0.5, **0.375**, **0.25**; zoom in 1.25, **1.5**, 2 (primary in bold: 0.25 in step 1, 0.375 in step 2) |
| Test implementations | zoom out: `nearest`, `lowpass`, `bilinear`, `antialias` (held out), `resize_noaa` (held out, not antialiased). Zoom in: `nearest` (= `lowpass`), `bilinear`, `bicubic` (held out) |
| Truths | `reference`, `orig_box` |

Primary strengths:
- Step 1, the core test, is zoom out 0.25: the end of the zoom-out training range, as factor 0.25 was for lower resolution in experiment 31. The content is 56 px, and the border covers 94% of the image; inside the disc mask, the border is visible. This is strong zoom out.
- Step 2 extends the test to zoom out 0.375, a milder strength: the content is 84 px and the border covers 86%.
- 1.5 is the middle of the zoom-in range, keeping the central 44% of the area. Zoom in 2 would keep 25%.
- The symmetric pair 0.5 / 2 and every strength are reported (secondary).

### Training

With probability 0.5 an image is zoomed, out or in with probability 1/2 each, at s ~ U[0.25, 1] (out) or U[1, 2] (in). The three numbers per image are the three vectors that experiment 31's batch function draws from its second stream (seed + 1000): they decided then whether to change the image, the angle, and the factor. Here they decide whether to zoom, the direction and the scale. `none` ignores them.

The first stream (crops, flips, colours, batch order) is drawn exactly as in experiment 31. An image's path, starting from its random crop z of the 448 px image (side c):
- not zoomed, or arm `none`: z reduced to 224 px with `F.interpolate(mode="bilinear", antialias=True)`, as in experiment 31;
- `nearest`, `lowpass`: that image, rounded to whole numbers, then the test implementation of the same name (below), called, not rewritten;
- `reference`:
  - zoom out: z reduced to m = round(224 s) px the same way and pasted at the centre (below);
  - zoom in: the central square of z of side round(c/s), at offset ⌊(c − side)/2⌋, resized to 224 px the same way. When the side is below 224 px (strong zoom on a small crop), this enlarges bilinearly, like a tool; the report gives the share of such images.

Then the flip and the colour change, as in experiment 31. The colour step also changes the zoom-out border, as it changed rotation's corners.

`lowpass` is identical to `nearest` on zoom-in images, where σ = 0. So the two arms differ only on zoom-out images, and only by the filter.

### Implementations on the 224 px image (uint8, pixel centres at integer + 0.5)

- `nearest`, `bilinear`:
  - `torchvision.transforms.v2.functional.affine(x, angle=0, translate=[0, 0], scale=s, shear=[0, 0], interpolation=…, fill=0)` on a float tensor, rounded and clamped to 0..255;
  - this is `RandomAffine(scale=…)` on tensor input.
- `bicubic` (zoom in, held out): `torch.nn.functional.grid_sample(mode="bicubic", padding_mode="zeros", align_corners=False)`, with the grid torchvision builds for the same call, so it uses the same centre and coordinates. The result is clamped and rounded. (torchvision's tensor `affine` refuses bicubic.)
- `lowpass`:
  - a separable Gaussian with σ = 0.5·√(1/s² − 1) px, for s < 1, then `nearest`. The radius is ⌈4σ⌉, with reflect padding (`blur` of `src/r15_headroom.py`);
  - σ assumes that the input already carries a Gaussian blur of 0.5 px, and adds the blur needed at the target scale (the scale-space rule): 1.94 px at 0.25, 1.24 at 0.375 and 0.87 at 0.5;
  - for s ≥ 1, σ = 0 and the filter is the identity.
- `antialias` (zoom out, held out): `F.interpolate(x, (m, m), mode="bilinear", antialias=True)` with m = round(224 s), rounded, pasted into a zero canvas at offset o = ⌊(224 − m)/2⌋ on both axes. At the tested strengths, m is 112, 84 and 56, and o is 56, 70 and 84.
- `resize_noaa` (zoom out, held out): the same with `antialias=False`. It uses the same kernel and geometry as `antialias`, and only the antialiasing differs.

### Truths

- `reference`, from the 448 px image, with the reduction of the clean path (`shrink` of `src/r8_headroom.py`, antialiased bilinear):
  - zoom out: the whole image reduced to m px and pasted at o;
  - zoom in: the central square of side round(448/s), at offset ⌊(448 − side)/2⌋, reduced to 224 px. The side is 358, 299 and 224 at the tested strengths.
  - At s = 1 this is the clean image; at s = 2, the central 224 px of the 448 px image.
- `orig_box`, from the original file, on its central square of side k (the short side) as in experiment 31:
  - zoom out: Pillow `resize((m, m), BOX)` over that square, pasted at o;
  - zoom in: Pillow `resize((224, 224))` over the centred sub-square of side k/s, given as a float box. It uses BOX when k/s ≥ 224 and BICUBIC otherwise.
  - At s = 1 this is experiment 31's `orig_box` without change, its own baseline, not the clean image.

For small originals, the zoom-in truths hold interpolated detail. `orig_box` does when k < 224 s. `reference` does when k < 448, because its 448 px image was enlarged from the original. The report gives every quantity by stratum: k < 224 s, 224 s ≤ k < 448, and k ≥ 448. It also gives the number of images in each. On calibration, the median k is 512 (Food-101), 426 (DTD) and 260 (Caltech-256). The share with k < 448 is 36%, 58% and 83%. So for most Caltech-256 images, the zoom-in `reference` truth is interpolated.

## Quantities

For each cell (dataset × network) and strength, with S an accuracy in points (mean over seeds and test images), T a truth, and arms n = `nearest`, l = `lowpass`, r = `reference`:

| Name | Definition |
|---|---|
| cost(a) | S(r, T) − S(a, T) |
| infl(a) | [S(a, nearest) − S(none, nearest)] − [S(a, T) − S(none, T)] |
| diff | cost(n) at zoom out v − cost(n) at zoom in 1.5, computed per seed and image (v = 0.25 in step 1, 0.375 in step 2) |
| alias | S(l, T) − S(n, T) |
| choice(t, u) | truth accuracy of the arm implementation t picks minus the arm u picks |
| gap(t) | choice(T, t): the truth accuracy of the arm the truth itself picks, minus that of t's pick. The truth picks on the other half of the images, as t does, so gap is not a distance from the best candidate |

**Picks are cross-fitted.**
- Among n, l and r, picks are made on the even-position images and judged on the odd ones. Then picks are made on the odd images and judged on the even ones, and the two halves are averaged.
- Every image is judged once, and never by picks made on it. This is new relative to experiment 31 (one split). The design check below shows why.
- A tie goes to the first candidate in the order n, l, r.

**Intervals.**
- Cells are pooled with equal weight (6).
- In each bootstrap draw, each dataset gets one multinomial draw of its 5 seeds and one draw of its test images with replacement. Both networks, every arm, implementation, truth, strength and direction share them, because both networks use the same seeds and images. Datasets are drawn independently.
- 20,000 draws, seed 20270201.
- For choices, picks are redone in every draw and also held at the data's picks, and both versions must pass.
- Experiment 31's version (cells independent) is reported as a sensitivity check.

## Primary tests

Each component must hold under both truths, and for choices under both pick versions (intersection–union). Each component is one-sided at 2.5%:
- "> 0": fewer than 2.5% of draws at or below 0, that is, the 95% lower bound is above 0;
- "within ±1": the 95% interval lies inside (−1, +1), two one-sided tests at 2.5% each;
- "< 1": the 95% upper bound is below 1.

| Family | Components (zoom out at v, zoom in at 1.5) | Claim it supports |
|---|---|---|
| **H3-cost** (direction) | cost(n) out > 0; infl(n) in > 0; cost(n) in within ±1; diff > 0 | The explanation predicts where inflation costs |
| **H3-alias** (mechanism) | alias out > 0 | With geometry and sampling fixed, a low-pass filter in training improves accuracy on zoomed-out images under the truth. This supports aliasing as a cause; sharpness remains an alternative |
| **H3-choice** (consequence) | choice(`antialias`, nearest) out > 0; gap(nearest) in < 1 | The rule says when a held-out antialiased test is needed |

A family's p-value is the largest bootstrap p-value among its components: the share of draws on the failing side of its bound.

The families are tested in two steps, each with Holm at 2.5% one-sided over the three families:
1. **Step 1, zoom out 0.25.** The smallest family p-value is compared with 0.025/3, the next with 0.025/2, the last with 0.025; the procedure stops at the first failure.
2. **Step 2, zoom out 0.375**, only if all three families pass step 1. The same Holm procedure, again at 0.025 in all. The zoom-in components are the same in both steps.
3. If any family fails step 1, step 2 is not tested. Its estimates and intervals are still reported in full, and confirmatory claims stop at step 1.

Error is controlled at 2.5% over all six tests:
- If a null of step 1 is true, a false result in step 2 can only follow a false result in step 1, which Holm controls.
- If every null of step 1 is false, only step 2 can err, and its Holm controls it.

A family is confirmed only if its step passes it, and each claim is made only from its own family and step. The order is fixed. No result, and no accuracy of `none`, changes it.

### Why these margins and this power

The margin of ±1 point (and < 1 for gap) is the difference we accept in the six-cell average: about ten images per thousand, net. It was chosen with experiment 31's results in view:
- It lies below the costs of lower resolution at factor 0.25 in experiments 27, 29 and 30: +2.73, +7.66 and +4.39. It also lies below experiment 31's H2 for lower resolution, +3.54 / +2.21, and the one rotation point above 1 point, +2.05 (experiment 29, 30°).
- It lies above the pooled rotation costs: +0.40 / −0.15 at 15°, and +0.64 / −0.32 at 30°.

It is a judgment. The report also gives every verdict under ±0.5 and ±2, which do not count.

The design check (`src/r17_design.py`, `results/summary_r17_design.txt`) uses stand-ins from experiment 31 for zoom:

| Zoom quantity | Stand-in from experiment 31 |
|---|---|
| zoom out v | lower resolution v (0.25 and 0.375) |
| zoom in | rotation 15° |
| alias | only its spread is taken (bilinear arm minus nearest arm at lower resolution v) |

It resamples as above and simulates the two steps, with choices under both pick versions, as registered. The picks-redone version is computed in the check (`redone`). For the simulation, its distribution around the estimate is held at the shape it has on the stand-ins.

| If zoom behaves like… | Step 1 (0.25): cost / alias / choice | Step 2 (0.375): cost / alias / choice |
|---|---|---|
| the stand-ins, with the filter removing all of the cost | 100% / 100% / 100% | 88% / 99% / 45% |
| the same, with the filter removing half of the cost | 100% / 100% / 100% | 85% / 58% / 40% |
| the same, with the filter removing a quarter | 100% / 88% / 100% | 75% / 15% / 31% |
| zoom out 40% as strong, the filter removing half | 98% / 66% / 66% | 2% / 4% / 0.5% |
| zoom out 30% as strong, the filter removing half | 72% / 36% / 23% | 0.2% / 1% / 0.1% |
| no effect anywhere | 0% / 0.2% / 0% | 0% / 0% / 0% |

Step 1 has the power of Holm at 0.25 alone. Step 2 has the power of Holm at 0.375 alone, except where a family fails step 1.

The stand-in estimates, pooled (reference / `orig_box`):

| Quantity | 0.25 | 0.375 |
|---|---|---|
| cost out | +3.48 / +2.10 | +1.19 / +0.67 |
| diff | +3.08 / +2.26 | +0.79 / +0.82 (SE 0.23 / 0.18) |
| choice out, picks fixed | +3.33 / +1.98 | +0.99 [+0.62, +1.36] / +0.53 [+0.21, +0.84] |
| choice out, picks redone, 95% | [+2.49, +3.55] / [+1.26, +2.17] | [+0.33, +1.20] / [−0.02, +0.72] |

At zoom in 1.5 (both steps): infl +4.65 / +4.47, cost +0.40 / −0.15 and gap +0.39 / +0.39.

- At 0.375, H3-choice is limited by choice out under `orig_box` with picks redone: on the stand-ins, its interval already reaches below 0. Cross-fitting raised its power with picks fixed from 53% to 89%; with both versions required it is 45%. This is why 0.25 comes first.
- The registered bootstrap is conservative (`experiments/31-grid.md`, Limits), and the power above uses it for both the spread and the test.

## Secondary, all reported

- Every S: every arm, implementation, truth and strength, clean included. The s = 1 baselines of every path: pixel and accuracy differences from the clean image.
- cost, infl and alias at every strength, for n and l. The symmetric pair (0.5 out, 2 in) with its diff. The share of the cost the filter removes, alias / cost(n), with its numerator and denominator.
- The identity S(a, t) − S(r, t) = D − cost at every point, and the loss of each two-arm choice, max(±cost, 0).
- Choices at every strength, with picks and margins:
  - `antialias` against `resize_noaa`: same kernel and geometry, antialiasing on or off, both held out (at 0.25, `resize_noaa` and `bilinear` give nearly the same images, so their comparisons nearly coincide);
  - always `bilinear`;
  - `bicubic` against nearest at zoom in;
  - gap of every implementation's pick.
- Per stratum of k at zoom in, with counts and paired differences. The number of zoom-out images with k < m, where `orig_box` enlarges.
- The excess damage of `none` and the share of the truth's failures not reproduced, as in the exploratory analysis. These are diagnostics only.
- Per cell, per dataset, per network, with the spread, and the sensitivity with experiment 31's independent cells.

## Expected, written before any run

| Quantity (primary strength) | Basis | Expected, reference / `orig_box` |
|---|---|---|
| cost(n) out, 0.25 | lower resolution 0.25 (+3.48 / +2.10) | +1.5 to +5 / +0.8 to +3.5 |
| cost(n) out, 0.375 | lower resolution 0.375 (+1.19 / +0.67) | +0.6 to +1.8 / +0.2 to +1.2 |
| infl(n) in | rotation 15° (+4.65 / +4.47); zoom in may inflate less | +1 to +5 |
| cost(n) in | rotation 15° | −0.5 to +0.7 |
| diff | the rows above | 0.25: +1 to +4.5 / +0.5 to +3.5; 0.375: +0.3 to +1.5 |
| alias out | none; the filter should remove between a quarter and all of cost(n) | 0.25: +0.4 to +5 / +0.2 to +3.5; 0.375: +0.2 to +1.5 / +0.1 to +1.0 |
| choice out, 0.25 | lower resolution 0.25, cross-fitted (+3.33 / +1.98) | +1.5 to +4.5 / +0.8 to +3 |
| choice out, 0.375 | lower resolution 0.375, cross-fitted (+0.99 / +0.53) | +0.4 to +1.5 / +0.1 to +0.9 |
| gap(nearest) in | rotation 15°, cross-fitted | 0 to +0.7 |

## What each outcome allows us to say

Each confirmed family supports its claim, within scope: these datasets and networks, and an arm trained with both directions. Step 1 confirms a claim at strong zoom out (0.25). Step 2, if reached and passed, extends that family's claim to 0.375.

| Confirmed in step 1 (0.25) | Claim in the paper |
|---|---|
| cost, alias, choice | **H3 confirmed as a predictive account, on a change chosen in advance.** Training with nearest costs accuracy under the truth where the change reduces resolution. With geometry and sampling fixed, a filter before sampling recovered accuracy; this supports the aliasing nearest keeps as a cause, with sharpness as the remaining alternative. The consequence is a rule that worked on this new change: where the change reduces resolution, choose with a held-out antialiased implementation; where it does not, the training tool's choice lost less than 1 point, although its measured gains are inflated. |
| cost, choice | The prediction and the rule hold; the mechanism is not confirmed. If alias's interval excludes half of cost(n), the paper says most of the cost is not aliasing. |
| cost, alias | Where inflation costs, and why, are confirmed; the consequence for choices is not. The report says which part failed. |
| cost | The direction is predicted correctly; neither the mechanism nor the rule is confirmed. |
| alias or choice without cost | Each is stated on its own. The direction account is not confirmed, and the failing components are named. |
| none | H3 stays the exploratory account of experiment 31, reported with these estimates. |

| Step 2 (0.375) | What it adds |
|---|---|
| reached; a family passes | That family's claim also holds at a milder strength. |
| reached; a family fails | The claim stays at strong zoom out. The failure is classed as below. |
| not reached | 0.375's estimates and intervals are reported in full, without confirmatory claims. |

For every component that fails, the report says which kind of failure it is:
- **contradicted**: the 95% interval lies wholly on the wrong side. For example, cost out below 0, cost in above +1 or below −1, or gap above 1.
- **not shown**: otherwise, that is, too imprecise.

A family whose every component meets its bound at 2.5%, but which fails Holm's stricter level, is reported as **meets every bound, not confirmed by Holm**, with its p-value. It is not reported as imprecise.

It also reports these cases separately:
- truths that disagree;
- pick versions that disagree;
- a reversed direction.

If the run stops at a gate or at the spending cap, H3 is reported as not evaluated, by rule. No strength is changed and nothing is re-run to rescue a test.

H1 and H2 of experiment 31 stand as registered, whatever this gives. Secondary results can narrow a claim but cannot rescue a family.

## Validation before spending (gates)

Every stage must pass before the next. A failed gate stops the run: we fix the cause, rerun only that stage, and record the failure here.

| Stage | Where, cost | Checks | Gate |
|---|---|---|---|
| 0 | local, $0 | `src/r17_selftest.py` on synthetic scores: a planted effect is recovered in each family; with no effect, each family rarely passes; boundaries (cost in at ±0.99 and ±1.01; gap at 0.99 and 1.01); one truth passing; reversed directions; negative cost; ties; cross-fitting never judges an image by picks made on it; Holm's order; step 2 is never tested unless all three families pass step 1; with the zoom-in cost on the margin (+1), H3-cost and H3-choice are rarely confirmed; incomplete scores, a missing seed, and image lists not matching the test list's SHA-256 are refused. `src/r17_design.py` reproduces its summary. | all pass (done 2027-01-02: every check passed; planted cost 7, alias 5, choice 7 and inflation 20 recovered as 6.98, 4.95, 6.98 and 20.12; no family confirmed in 30 runs without effect, nor H3-cost or H3-choice in 20 runs on the margin) |
| 1 | Modal, at most $3, random data and test patterns | **Geometry** on an impulse, a diagonal line, a checkerboard, a constant, and even and odd sizes: every path at s = 1 gives its own baseline (tools: the input; `reference`: the clean image; `orig_box`: experiment 31's `orig_box`); a centred square stays centred within 0.5 px, and an off-centre point lands within 1 px of its zoomed position, at every strength; at the primary strengths, every implementation differs from its truth inside the content; `lowpass` leaves less power in the upper half of the band than `nearest` on noise and on a zone plate; `lowpass` equals `nearest` at s ≥ 1. Checked first on CPU (`python -I src/r17_zoom.py local`), then on the GPU. **Training equals testing:** for the same image and s, the training path of `nearest` and `lowpass` returns exactly the test implementation's image. **Replay:** for `none`, the new batch function gives batches bit-identical to experiment 31's, with the same generator states after every batch. For every new arm, images where no zoom is drawn are bit-identical to `none`'s. **Smoke:** 4 arms × 2 networks × 2 seeds, 2 epochs; complete scores pass `validate`; seconds per step are measured. **Guards**, first locally with fake networks (`python -I src/r17_guardtest.py`): a replay differing on one image stops stage 2 and then training; a failed gate stops its job; test scoring refuses with any gate missing or any reused network changed; reruns neither retrain saved networks nor reset their counts; the report refuses another test list. | all pass; projected stages 2 and 3 fit the cap (done 2027-01-02 on A10G, torchvision 0.23: every check passed. The replay is bit-identical, with equal generator states. On test patterns GPU and CPU differ in up to 0.5% of pixel values, for `antialias` and `reference` at 0.375; this is not a gate, and every comparison runs on one device. The smoke run trained 16 networks and scored all 38 image sets; `validate` and the report ran. Seconds per step: ResNet-50 0.049–0.057, DINOv2 0.063–0.070, 9–13% slower than experiment 31's arms (`results/r17_bench.json`). Projected stages 2 and 3: about $36–38.) |
| 2 | Modal, at most $5, calibration only | **Checkpoints:** the SHA-256 of all 30 `none` networks is recorded, and their clean calibration accuracy must match experiment 31's record within one image. The test list's SHA-256 is recorded from its names; no test image is opened. **Reuse:** `none` is retrained under the new code for DTD, seed 100, both networks. It is trained in a new folder on every run of this stage, and its correctness must equal the reused network's on every calibration image, as experiment 31's stage 2 repeat found. **Damage table:** the 30 `none` networks on calibration under every path and strength. **Images not degenerate:** on calibration images, at every strength, every path gives values in 0..255 and content of the registered size at the registered place. The content's pixel variance is at least a quarter of the clean image's, on average. **Strata:** counts of k by dataset. No accuracy is a gate: `none` never saw zoom, so its accuracy at 0.25 may be near chance while the trained arms are not. The damage table and the excess damage of `none` are reported only. | all pass, on each dataset. The diagnostics are saved first, with a pass record; any failure then stops the stage, and stage 3 refuses to start without three pass records. If reuse fails: an amendment decides whether to retrain the 30 `none` networks under the new code (about $8 more). Run 1 on DTD (2027-01-02) failed on DINOv2's replay: see Amendment 1 |
| 3 | Modal, at most $37, A10G only | The 90 networks. After each job, on calibration: weights finite; each arm's correct images at least the reused `none`'s (scored in the same job) minus a tenth of the images, that is at most 10 points below, compared as counts. A failed gate makes its job fail and stops the run; passing networks are not retrained. Test scoring starts only after a preflight finds all 30 gates passed, all 90 networks, and all 30 reused networks unchanged since stage 2. The report is `python -I src/r17_report.py`. Scores are written once, and a second scoring is refused. Then `validate`, the primary tests and the report. If the cap would be passed before scoring, nothing is scored and H3 is not evaluated. | report whatever it gives |

**Spending.** Experiment 31 cost, by Modal's billing: $53.8 to train 210 networks (about $0.26 each), $11.93 to score them, and about $4.4 for stages 1–2.

B needs:
- 90 networks, about $23, plus the 2 replay networks;
- scoring of 120 networks on 37 image sets each, about three quarters of experiment 31's 30 × 199 network-sets, about $9;
- stages 1–2, $3–6.

That is about $35–39; the total cap is **$45**. Spending is read from `modal billing report` before each stage. A stage that would pass the cap does not start.

## Limits

- The explanation was proposed after seeing rotation and lower resolution. This tests it on one new change.
- The direction contrast is confounded by geometry: the border at zoom out, the crop at zoom in, and object size. The alias family removes these, because both arms share geometry, canvas and sampling. It does not separate aliasing from sharpness: the filter also attenuates some detail below the new Nyquist frequency.
- One arm is trained in both directions. So which direction's training causes a test difference cannot be separated.
- The primary strengths are not symmetric; the symmetric pair is reported. The core test, zoom out 0.25, is strong: the content is 56 px. Milder zoom out is confirmed only through step 2. If 0.25 is so strong that even the trained arms cannot use it, step 1 fails, and 0.375 is reported without confirmatory claims.
- The test images are experiment 31's. They were scored there for rotation and lower resolution, never for zoom.
- Both truths are implementations of an argument (a camera). For small originals their zoom-in detail is interpolated: see the strata.
- The margin, the cross-fitting and the resampling were chosen with experiment 31's results in view, through the design check. No zoom result was seen.
- The bootstrap is conservative, so the tests are too.

## Amendment 1, 2027-01-02: DINOv2's replay becomes a diagnostic

**What happened.** Stage 2 ran on DTD after this file was merged (PR #27, 2027-01-02 14:37 UTC). Every check passed except the replay: DINOv2's `none` (seed 100), retrained under the new code, differed from experiment 31's network in correctness on 23 of 752 calibration images. ResNet-50's matched on every image. No test image was opened. Record: `results/summary_r17_stage2_dtd_run1.txt`.

**Why.** The gate assumed GPU training is bit-reproducible, from experiment 31's stage 2 repeat, but that repeat was ResNet-50 only. DINOv2's training uses two operations with no deterministic CUDA implementation: the backward passes of Flash Attention and of the bicubic interpolation of the position embedding. An exploratory diagnostic (`src/r17_diag_modal.py`, `results/summary_r17_stage2_diag.txt`) retrained the same network three more times: twice with the new code and once with experiment 31's code. Pairs among these differ on 26–39 images. Experiment 31's own code, rerun, differs from its own network on 26. The replay's 23 is below every such pair. Stage 1 had shown the new batches bit-identical to experiment 31's. So the failure measures GPU nondeterminism, not a difference in the code, and no retraining can pass the gate as written.

**Decision: the 30 reused networks are kept.** Retraining them (about $8) would give other draws of the same nondeterministic training, not better baselines. `none` enters one primary component, `infl_in` of H3-cost, as well as the per-seed gates and secondary diagnostics. H3-alias, H3-choice and the other cost components compare the new arms only.

**Changes to stage 2** (`stage2` in `src/r17_zoom.py`; guard tests updated and passing):
1. ResNet-50's replay keeps its gate: equal correctness on every calibration image. DINOv2's replay is reported, not gated: the images that differ in each direction, and the accuracy difference.
2. New gate on the reused weights: on every dataset, for both networks, every seed and every calibration image, the scoring path's clean correctness must equal a direct prediction of the same weights (experiment 31's clean scoring call). This separates scoring errors from training randomness. The gates on the reused weights stay: the 30 hashes, and clean calibration accuracy within one image of experiment 31's record.
3. The SHA-256 of the calibration and fit files is recorded. Every run of stage 2 also keeps its own timestamped record, so no run is overwritten.
4. Stage 2 runs again on all three datasets, DTD first, after this amendment is merged. Stage 3 still needs three pass records. Every DINOv2 replay is reported: run 1 (23 images), the diagnostic's three retrains, and the rerun's. If the new gate fails, the run stops and retraining `none` is reconsidered.

**Seen before this amendment**, disclosed in the paper: DTD's stage 2 output on calibration only (the damage table of `none` under every path, the variance ratios and the strata), the failed gate and the diagnostic. No test image was opened, and no network was trained with zoom.

## Run

Code:
- `src/r17_zoom.py`: implementations, truths, the batch function, training, gates and scoring. It imports experiment 31's code and does not rewrite it.
- `src/r17_analysis.py`: the quantities, the two steps and the report.
- `src/r17_selftest.py`: stage 0.
- `src/r17_guardtest.py`: the run's guards, locally with fake networks.
- `src/r17_report.py`: the report from the six score files.
- `src/r17_design.py`: the design check.
- `src/r17_modal.py`: the Modal steps.
- `src/r17_diag_modal.py`: the diagnostic of Amendment 1 (exploratory, done).

```
python -I src/r17_selftest.py                          # stage 0 (local)
python -I src/r17_zoom.py local                        # implementation checks on CPU (local)
python -I src/r17_guardtest.py                         # the run's guards (local)
modal run src/r17_modal.py --step check                # stage 1: GPU checks, random data
modal run src/r17_modal.py --step smoke                # stage 1: smoke run, random data
modal run src/r17_modal.py --step bench                # stage 1: seconds per step
modal run src/r17_diag_modal.py                        # amendment 1: DINOv2 replay diagnostic (done)
modal run src/r17_modal.py --step stage2 --name dtd    # stage 2: dtd first, then food101, caltech256
modal run src/r17_modal.py --step train3               # stage 3: 90 networks, gated
modal run src/r17_modal.py --step test3                # stage 3: test scores, once
python -I src/r17_report.py > results/summary_r17_test.txt
```
