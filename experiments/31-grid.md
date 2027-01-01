# 31. One fixed grid: does the implementation that measures a robustness gain inflate it, and change the choice?

**Status:** registered when this file is merged into the public `main`. Before that, stages 0–2 ran (synthetic scores, random images, and the training lists of the candidate datasets; results below). No test image of Food-101, DTD or Caltech-256 has been decoded by our scripts; their test lists have been read as names only.

**Why this experiment.** Experiments 22–30 asked the same question in different ways. They changed several things at once (dataset, network, change, strength, primary test), and they reused the Imagewoof test images up to four times. They are exploratory evidence for this design. Experiment 31 fixes one protocol and crosses every factor. The paper's image results come from this grid. Experiments 1–30 move to the appendix as the exploration that led to it.

## Question

Fix a nominal change and its strength: rotation by an angle, or a lower resolution by a factor. Then:

1. **Inflation.** How much of an augmentation's measured gain exists only under the implementation that measures it? Here the inflation of arm a under implementation t is G(a,t) − G(a,truth), where G(a,t) = S(a,t) − S(none,t). By algebra, it equals the excess damage of `none` under t minus the excess damage left in a. Both terms are reported for every cell.
2. **Choice.** Does the implementation used for testing change which augmentation is chosen, and how much does that cost under the truth?

## Grid (fully crossed)

| Factor | Levels |
|---|---|
| Change | rotation; lower resolution |
| Training arm | `none`; and, for each change, `nearest`, `bilinear`, `reference` (7 arms, `none` shared) |
| Test implementation | rotation: `nearest`, `bilinear`, `bicubic` (held out); lower resolution: `nearest`, `bilinear`, `antialias` (held out), `bicubic_noaa` (held out, no antialiasing) |
| Truth | `reference` (the change on the 448 px image, then antialiased bicubic to 224 px); `orig_box` (the original file at full resolution, changed with Pillow bicubic, reduced with Pillow BOX) |
| Strength (tested) | rotation ±5°, ±15°, ±30°; factor 0.5, 0.375, 0.25 |
| Network | ResNet-50 IMAGENET1K_V1, recipe of experiments 24/29/30; DINOv2 ViT-S/14, recipe of experiment 25 |
| Dataset | the first three eligible datasets (below) |
| Seeds | 5 (seeds 100–104); stage 2 uses seed 0 only |

Training: rotation arms use angles drawn from U[−20°, 20°] with probability 0.5, as in experiments 23–26. Lower-resolution arms use factors drawn from U[0.25, 1] with probability 0.5, as in experiment 30. One batch function serves all 7 arms (`src/r16_grid.py`). Crops, flips, colours and batch order come from the seed's stream. Whether a change is applied, the angle and the factor come from a second stream (seed + 1000). Every arm draws every number, so arms of a seed differ only on the images where a change is drawn. `none` is therefore shared by both changes.

Primary strengths, fixed now: rotation ±15°, factor 0.25.

Size: 7 arms × 2 networks × 5 seeds = 70 networks per dataset, 210 in all. Every network is tested once on the whole test list under every implementation, truth and strength.

## Datasets: eligibility fixed before any download

Candidates, in this order: SUN397 (official partition 1), Food-101, DTD (split 1; train and val together for training), Caltech-256 (without `257.clutter`; first 60 images per class for training, by file name, and the rest for testing), CUB-200-2011 (official split).

Checked 2026-12-31, before any download: SUN397's official address (vision.princeton.edu) returns 404, so it fails rule 3. The others respond.

A candidate is eligible if:

1. it was not used in experiments 1–30;
2. it is published with an official or fixed test split of at least 1,500 images;
3. it can be downloaded with a published checksum or a size and hash that we record before decoding;
4. on a calibration split taken from its training data only, `none` (ResNet-50, seed 0) has clean accuracy between 50% and 97%.

The first three eligible candidates are used. Every candidate examined, and why any is excluded, is reported. Training lists over 20,000 images and test lists over 10,000 are reduced to that size, in a fixed random order per class (seed 20270101), keeping class proportions (Food-101: 75,750 and 25,250 images). Calibration split, from the training list only: within each class, in name order, every fifth image is calibration and the rest is fit. Stage 2 trains on fit and measures on calibration. The registered run also trains on fit, so that calibration stays held out and every network can be checked without the test list (stage 3 gate). Test lists are read as names only until the code and this file are merged; each dataset's test list is then decoded once, after all 70 of its networks pass the gate.

## Primary tests

Each primary test pools the 12 cells (3 datasets × 2 changes × 2 networks) with equal weight, at the primary strength.

**H1, inflation.** The inflation of the `nearest` arm under `nearest`, pooled. It passes if the 95% interval lies above 0 under both truths.

**H2, choice.** For each cell, candidates are `nearest`, `bilinear` and `reference`. On a picking half of the test images, each implementation picks the arm with the highest mean accuracy over seeds. On the judging half, regret is the truth's best arm minus the picked arm. H2 is the training tool's regret (`nearest`) minus the held-out implementation's regret (`bicubic` for rotation, `antialias` for lower resolution), pooled. It passes if the interval lies above 0 under both truths.

Both tests use the halves of experiment 30: images sorted by name, even positions pick and odd positions judge. Intervals come from a bootstrap that resamples images within each cell and seeds within each cell, jointly, 20,000 draws, seed 20270103. Requiring both truths is an intersection-union test. H1 and H2 are each one-sided at 2.5%.

## Secondary, all reported

- Every cell of the matrix S(arm, implementation, strength), clean accuracy included.
- Inflation of every arm under every implementation, split into its two terms, in both directions (`nearest`→`bilinear` and `bilinear`→`nearest`). Negative values are reported.
- Per-cell values of H1 and H2, and their spread across cells.
- **Always `bilinear`**: the regret of picking with `bilinear`, against the held-out implementation. No direction is predicted. This is the simplest alternative a reviewer will ask about.
- **Difficulty matched.** On the calibration split, before testing, list every pair of implementations at the same change and strength whose damage to `none` differs by less than 1 point. For those pairs, the interaction is reported on the test images. Cells with no such pair are listed as not estimable. No other angle or factor is substituted.
- Picks and regret for `bicubic_noaa` (held out, no antialiasing), as the test of experiment 30's rule.

## Stage 2 results (training data only), and the datasets

Calibration: ResNet-50, seed 0, trained on fit (80% of the training list) and measured on cal. Arms trained: `none`, `rot_nearest` and `ds_nearest`, plus `none` a second time. Files: `results/summary_r16_stage2_{food101,dtd,caltech256}.txt`.

| Dataset | Clean accuracy of `none` | Rotation ±15°: excess damage of nearest | ±15°: inflation of `rot_nearest` (reference / orig_box) | Factor 0.25: inflation of `ds_nearest` (reference / orig_box) |
|---|---|---|---|---|
| Food-101 | 68.49 | +9.95 | +9.62 / +9.41 | +1.35 / +1.09 |
| DTD | 65.96 | +5.65 | +4.92 / +3.59 | +4.92 / +1.73 |
| Caltech-256 | 79.92 | +6.23 | +5.89 / +5.79 | +2.67 / +2.44 |

- **Eligibility:** all three pass rule 4. With SUN397 excluded (rule 3), they are the first three eligible candidates. CUB-200-2011 is not used.
- **Repeat:** `none` trained twice gave identical predictions on every calibration image of every dataset, on the same GPU type. So the registered run uses one GPU type throughout, A10G.
- **Held-out lower-resolution tool:** `antialias` (torchvision's default) damages more than the reference, at every factor and in every dataset. Its excess damage at 0.25 is +6.14, +3.59 and +6.02. It blurs more than the bicubic reference. This was not known when H2 was written; H2 is kept as written.
- **Small originals:** Caltech-256's originals have a median short side of 267 px, so its 448 px copies, and its reference, are mostly enlarged. This also holds for half of DTD.
- **Difficulty-matched pairs**, from `none`'s damage on cal, used for both networks. Format: change, strength, the two implementations.
  - Food-101: lowres 0.5 nearest/reference; lowres 0.5 bilinear/reference; lowres 0.375 nearest/reference; lowres 0.25 nearest/bilinear.
  - DTD: rotate 5 bilinear/reference; lowres 0.5 bilinear/reference; lowres 0.375 nearest/bilinear; lowres 0.25 nearest/reference.
  - Caltech-256: rotate 5 bilinear/reference; rotate 30 bilinear/reference; lowres 0.5 nearest/bilinear, nearest/reference, bilinear/reference; lowres 0.375 bilinear/reference; lowres 0.25 nearest/reference, bilinear/reference.
  - No pair matches at rotation ±15°. As expected, difficulty and implementation cannot be separated there. That goes in the limits.

## Expected, written before the registered run

From stage 2 (ResNet-50, one seed). Experiment 25 found DINOv2's inflation about 0.6 times ResNet-50's.

| Quantity | Stage 2 basis | Expected |
|---|---|---|
| H1 pooled, truth reference | ResNet mean +4.90 (rotation +6.81, lowres +2.98) | +2 to +7 |
| H1 pooled, truth orig_box | ResNet mean +4.00 | +1.5 to +6 |
| H1 per cell, rotation, ResNet-50 | +4.9 to +9.6 | above +2 in each dataset |
| H1 per cell, lowres | +1.1 to +4.9 | above 0 in most cells; some near 0 |
| H2 pooled | no stage-2 basis | 0 to +3; it may fail |

## Machines and interruptions

- Every registered network is trained and tested on A10G.
- A machine that Modal preempts restarts its job. Networks already saved are skipped, and an unfinished network is trained again from the start.
- A score file is written only when complete. A score step that restarts has shown no score.
- Each dataset's test list is decoded once, after all 70 of its networks exist, and is kept for scoring.

## What each outcome allows us to say

Main claims, from the two primary tests:

| H1 (inflation) | H2 (choice) | Claim in the paper |
|---|---|---|
| pass | pass | Across 3 new datasets, 2 changes and 2 networks, testing with the implementation used in training inflates the gain of augmentation, and it changes the choice. A held-out antialiased test picks better. This is the strongest version: a measurement bias that changes decisions, plus a rule that fixes it. |
| pass | fail | The bias in measured gains is general, but in this grid it rarely changes which augmentation is picked. The paper becomes: reported robustness gains are overstated by a predictable amount. There is no claim about choices. |
| fail | pass | Not expected: the picks differ, but the pooled inflation is not shown. Report it as found, and make no general claim. |
| fail | fail | Experiments 22–30 do not generalize to this grid. Report the null result with its intervals. The paper's claim narrows to the settings of experiments 22–30, and it says so. |

Secondary results narrow or extend these claims. None of them can rescue a primary test that failed.

| Secondary result | If it comes out | What it adds |
|---|---|---|
| Split of the inflation | excess damage left in the arm is near 0 | Mechanism, by arithmetic: augmentation undoes the tool's own damage, and that repair is counted as robustness. |
| Difficulty-matched pairs | interaction near 0 | Inflation lives where implementations damage unequally. A cheap check needs no training: the excess damage of an unaugmented network predicts the bias. |
| Difficulty-matched pairs | interaction clearly above 0 | Stronger: even at equal difficulty, networks learn features of the implementation. |
| Difficulty-matched pairs | no matched pair | Difficulty and implementation cannot be separated here. That goes in the limits. |
| Always `bilinear` | about as good as the held-out test | The practical rule becomes: never test with the training tool. Any other smooth implementation works. |
| Always `bilinear` | worse than the held-out test | The rule must name a held-out, antialiased implementation. |
| `bicubic_noaa` picks | wrong, like `nearest` | Being held out is not enough; the test must antialias (experiment 30's rule, on new data). |
| Per change | H2 holds for lower resolution only | The decision claim is limited to lower resolution. |
| Per network | DINOv2 much smaller | The bias depends on pretraining. The claim is limited to the networks where it appears. |

## Validation before spending (gates)

Every stage must pass before the next starts. A failed gate stops the run. We fix the cause and rerun only that stage, and every failure is recorded here.

| Stage | Where, cost | Checks | Gate |
|---|---|---|---|
| 0 | local CPU, $0 | `src/r16_selftest.py`: the analysis on synthetic scores. A hand-computed case. Planted inflation 9 and choice 3 are recovered. Without inflation, H1 almost never passes. Incomplete results are refused: a missing cell, a missing seed, or a change identical to the clean images. | all PASS (done 2026-12-31: 9.06 and 3.03 recovered; 0 of 60 null runs passed) |
| 1 | Modal, at most $3, random data | The grid's changes are the functions of experiments 24 and 30, called, not rewritten. Rotation reference and `orig_box` at size 0 equal the clean image and Pillow's BOX reduction exactly. A change of size 0 returns the clean image under every implementation and truth. At the primary strength, every implementation differs from the truth. Arms of a seed get identical crops where no change is drawn. A full smoke run (all 7 arms × 2 networks × 2 seeds, 2 epochs) produces complete scores that pass `validate`. Seconds per epoch are measured. | all pass; projected cost of stages 2 and 3 at most $90 (done 2026-12-31: every check passed after two fixes — a loose threshold replaced by exact comparisons, and a missing results folder; the smoke run trained all 28 networks and `validate` accepted the scores; seconds per step of 32 images: A10G 0.048 ResNet-50, 0.062 DINOv2; A100 0.035, 0.039; projected stage 3 about $60–70 on A10G) |
| 2 | Modal, at most $15, training data only | For each candidate dataset, a calibration split of its training data: `none` (ResNet-50, seed 0), one rotation arm and one lower-resolution arm. Eligibility rule 4. Damage table. The list of difficulty-matched pairs. Training loss falls. `none` (seed 0) is trained twice. GPU training is not bit-reproducible, so the gate is clean accuracy within 2 points; the share of identical predictions is reported. | 3 eligible datasets; then the expected ranges are written and this file is merged (registration) (done 2027-01-01: Food-101, DTD and Caltech-256 eligible; `none` trained twice gave identical predictions on every calibration image of each; Food-101's run was preempted by Modal and restarted from its saved networks) |
| 3 | Modal, at most $70, A10G only | The registered run, 30 jobs (dataset × network × seed, 7 arms each). After each job, on calibration (held out): weights finite, and clean accuracy of every arm at most 10 points below stage 2's `none` (Food-101 68.49, DTD 65.96, Caltech-256 79.92). DINOv2 may exceed stage 2 by any amount. The test list of a dataset is decoded only after all 70 of its networks pass; scores are written once, and a second scoring is refused. Then `validate`, `primary` and the full report (`src/r16_report.py`). Checked first on random data (2027-01-01): 28 networks, every gate passed, test decoded, both networks scored, the report printed every section; the check found and fixed one bug (an automatic lint fix had removed the import that installs DINOv2, so DINOv2 checkpoints were loaded into ResNet-50; an import-time assertion now refuses this). | report whatever it gives |

Total spending stops at $100 whatever the stage.

## Limits

- The truth is an argument (a camera averages over each pixel's area), not a measurement. The second truth uses other code on the original files.
- Two pretrained networks. ResNet-50 V1 was pretrained with bilinear resizing, which may favour bilinear tests. DINOv2 was pretrained differently.
- 12 cells are a fixed set, not a sample of all settings. The pooled interval describes these cells.

## Run

Code: `src/r16_grid.py` (training, changes, scoring), `src/r16_data.py` (datasets), `src/r16_analysis.py` (every number in the report) and `src/r16_modal.py` (Modal). It reuses `src/r8_headroom.py`, `src/r12_headroom.py`, `src/r15_headroom.py`, `src/r14_truths.py` and `src/r10_headroom.py`.

```
python -I src/r16_selftest.py                              # stage 0
modal run src/r16_modal.py --step check | smoke | bench    # stage 1
modal run src/r16_modal.py --step download --name NAME     # then prepare, calibrate: stage 2
modal run src/r16_modal.py --step train3 [--net resnet50]  # stage 3: 30 jobs of 7 networks (or one network's 15)
modal run src/r16_modal.py --step test3                    # decode each test list once, score
python -I src/r16_report.py > results/summary_r16_test.txt
```

## Result (registered run, finished 2027-01-01)

Everything above this section is the registration as merged (PR #24) before any test image was decoded. This section was added afterwards.

All 210 networks passed the stage 3 gate. Clean accuracy on calibration: ResNet-50 63.96–80.37, DINOv2 77.13–91.83. Each test list was decoded once and scored once: Food-101 9,999 images, DTD 1,880, Caltech-256 10,002. Scores: `results/r16_test_{food101,dtd,caltech256}_{resnet50,dinov2}.npz`. Report: `results/summary_r16_test.txt`, from `python -I src/r16_report.py`.

| Test | Truth | Pooled (points) | Registered 95% interval | Verdict |
|---|---|---|---|---|
| H1, inflation | reference | +3.93 | [+3.65, +4.22] | **pass** |
| | orig_box | +3.42 | [+3.16, +3.68] | |
| H2, choice | reference | +1.96 | picks redone [+1.38, +2.14]; picks fixed [+1.68, +2.25] | **pass** |
| | orig_box | +1.05 | picks redone [+0.49, +1.31]; picks fixed [+0.74, +1.37] | |

Both primary tests pass, so the first row of the outcome table applies, narrowed by the secondary results below.

- **H1 per cell:** above 0 in all 12 cells under both truths, from +1.35 to +8.18. Pooled over the 6 cells of each change (registered interval): rotation +4.65 [+4.38, +4.92] (reference), +4.47 [+4.19, +4.75] (`orig_box`); lower resolution +3.21 [+2.73, +3.70], +2.36 [+1.93, +2.80].
- **H2 comes from lower resolution.** Pooled over the 6 lower-resolution cells: +3.54 [+2.46, +3.84] (reference), +2.21 [+1.11, +2.56] (`orig_box`), picks redone. Over the 6 rotation cells: +0.38 [+0.06, +0.68] and −0.10 [−0.43, +0.33]: not above 0 under both truths. In every lower-resolution cell, `antialias` picks the reference arm and `nearest` picks the nearest arm (per cell +0.68 to +4.83). In rotation, per-cell H2 is +0.05 to +0.79 under the reference and −0.83 to +0.82 under `orig_box`, with 3 cells below 0. By the outcome table's "Per change" row, the claim about choices is limited to lower resolution.
- **Split of the inflation:** in the report, for every arm, implementation, strength and truth.
- **Always `bilinear`:** the held-out pick beats the `bilinear` pick by +1.18 (reference) and +0.43 (`orig_box`). Both intervals lie above 0. So in this grid, the rule must name a held-out, antialiased implementation; "any other smooth implementation" is not enough.
- **`bicubic_noaa`** picks the nearest arm in all 6 lower-resolution cells. `antialias`'s pick beats it by +3.54 and +2.21. Experiment 30's rule holds on new data: among the held-out implementations tested, the one without antialiasing chose like `nearest`.
- **Difficulty-matched pairs:** the interaction is 0 to +0.8 in most pairs. The exceptions are all lower resolution (ResNet-50 / DINOv2):
  - factor 0.25, nearest/reference: DTD +10.19 / +8.29, Caltech-256 +7.41 / +3.36;
  - factor 0.25, bilinear/reference: Caltech-256 +4.00 / +1.84;
  - factor 0.375, nearest/reference: Food-101 +3.07 / +1.67.

  In three of these cases `none`'s mean damage under the two implementations also stays within 0.5 point on the test images: DTD and Caltech-256 ResNet-50 at 0.25 (−0.47, −0.25), and Food-101 DINOv2 at 0.375 (+0.08). There the interaction remains, so the mean difficulty of the two implementations does not explain it. Mean damage does not capture differences in which images, or which frequencies, each implementation damages.
- **Clean accuracy** of every arm is within about 1 point of `none`.

### Differences from the registration

An independent re-analysis of the score files, done after the result and before this section, found the following. None changes a verdict that can be recomputed from the scores. Item 2 concerns scores that were never computed.

1. **Interval.** The registration specifies one bootstrap that resamples seeds and images jointly within each cell. The merged code (`src/r16_analysis.py` in PR #24) instead gave two separate intervals: images, with the seed means fixed; and t over seeds. Both were above 0. The analysis now computes the registered interval (`joint`), and the verdicts above use it. The two earlier intervals are printed beside it, and they give the same verdicts.
   - The registration does not say whether H2's pick is redone in each draw. Both versions are reported, and both must pass.
   - The result was known when this was corrected. The correction only replaces the computed interval with the registered one. It changes no verdict.
2. **The rotation reference's reduction.** The registration says the reference reduces the rotated 448 px image with antialiased bicubic. The code as merged reduces it with antialiased bilinear. That is `shrink` from `src/r8_headroom.py`, the same reduction that makes every 224 px input, in training and in testing. The lower-resolution reference is antialiased bicubic, as written. The scores are those of the merged code. Rotation scores with the registered bicubic reduction were not computed, so whether they would change any rotation number is unknown.
3. **What each network is tested on.** "Every network is tested … under every implementation" holds within its change only. Each change is tested on its own arms plus `none`; rotation arms are not tested under lower resolution, or the reverse. No primary test needs that pairing. But the registration's wording, "every network is tested … under every implementation" (Size) and "every cell of the matrix S" (Secondary), was broader than what ran. The report's matrix S covers each change separately.
4. **The stage 2 repeat.** The check compared correct/wrong on each calibration image, not the predicted class. "Identical predictions" above means identical correctness.
5. **Test list sizes.** The cap of 10,000 keeps class proportions with per-class rounding. This gives 9,999 images for Food-101 and 10,002 for Caltech-256.
6. **Ties in picking** were not specified; the code takes the first candidate in the order nearest, bilinear, reference. No tie occurred in the picks on the data. The smallest margin between the top two arms was 0.048 points; it is 0.032 if the truth's choice of its best arm on the judging half is included. Ties can occur inside bootstrap draws; there the first candidate is taken.
7. **Difficulty-matched pairs** were listed from one network: ResNet-50, seed 0, on calibration. The same list was used for both networks, as stated in stage 2. "Every pair" (Secondary) means every pair among the three trained implementations, nearest, bilinear and reference. Held-out implementations and `orig_box` were not paired.
   - On the test images, `none`'s damage stayed within 1 point in 25 of the 32 pair–network cases.
   - The pairs show where an interaction remains at similar difficulty. They do not control difficulty for DINOv2 or for the whole test population.
8. **The first report was incomplete.** It left out several registered secondary tables: the full matrix S, the inflation of every arm under every implementation and truth, per-cell regret, the spread across cells, the cells with no matched pair, and `none`'s damage on the test images for each matched pair. They are now in the report.

### Limits that this result adds

- `reference` and `orig_box` are both implementations, and neither is a measured truth. They agree on the direction of both pooled primary results. By change they do not always agree: rotation's H2 is +0.38 under the reference and −0.10 under `orig_box`.
- The registered interval is conservative on synthetic data. With no inflation and no seed effect (`src/r16_selftest.py`'s null), its standard error was about 1.5 times the true spread of the pooled estimate, and its lower bound was above 0 in 0 of 300 runs (nominal 2.5%). Resampling seeds and images together counts their interaction twice. Real seed-to-seed variation makes the excess smaller, but the verdicts above come from a conservative test.
- `validate` refuses missing or malformed score arrays. It takes the number of images from the clean array and does not check image identities; the test lists are fixed by name in `src/r16_data.py`.
- Pooled intervals describe these 12 cells. The registered bootstrap resamples each cell on its own, although cells of one dataset share test images and the two changes share each seed's `none`.
