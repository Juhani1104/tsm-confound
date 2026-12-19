# 20. Is the gain from augmentation real, or only a fit to the tool? (pre-registered)

**Status:** registered when this file is merged into the public `main`. The 240 tracks have not been scored at that point.

**Question:** A genre probe is trained with pitch-shifted copies made by one tool. Does the choice of test tool decide which augmentation looks better (A)? Does the measured gain remain when the same shift is made without time-stretching artifacts (B)?

## Why a second test

Stage one (160 tracks, experiment 18) used accuracy. Its primary test failed: AST interaction +4.38 points [-0.94, +9.69]. Accuracy keeps only right or wrong for each track. After that result we looked for a more sensitive measure on tracks that were already used, and chose the probability of the correct class. Question B was also chosen after looking at the old 400 tracks. Both are therefore tested once here, on 240 tracks that have never been scored. The paper will report the stage-one failure and this change.

## Fixed design

- **Tracks:** the 240 tracks in `index/fma_r3_holdout.json` that are not in `index/fma_r3_stage1.json` (30 per genre). They are all that is left of the official FMA-small test set, so the number was not chosen by a power calculation. If the effects are as large as in the 160 tracks, z would be about 3.1 (A, AST), 3.5 (A, PANNs) and 4.5 (B). No tracks will be added afterwards. Undecodable tracks, or tracks shorter than 12 s, are excluded and listed. No replacements.
- **Probes:** the cached training embeddings and logistic regression of experiment 18, unchanged. Arms: clean only, clean + librosa copies, clean + torchaudio copies (shifts drawn from ±200 cents). Encoders: AST and PANNs.
- **Test shifts:** +200 and -200 cents, averaged within each track, with librosa, torchaudio, resample and signalsmith at the settings in `src/transforms.py`.
- **Primary measure:** probability of the correct class, in percentage points. It is bounded, so no floor has to be chosen.
- **Intervals:** 20,000 bootstrap samples over tracks, seed 20261220, 95% percentile intervals, two-sided p.

## Primary questions

- **A.** (librosa-trained minus torchaudio-trained, tested on librosa) minus (the same, tested on torchaudio) is above 0 **for both AST and PANNs**. The p value of A is the larger of the two.
- **B.** AST only: the gain from librosa augmentation over the clean-only probe, measured on librosa shifts, minus the same gain measured on resample shifts, is above 0.

Holm correction over A and B at 0.05. B uses AST alone because the PANNs probe gained little from augmentation in the original matrix. Its B result is reported as secondary.

## Secondary, reported whatever they show

1. Ranking flip: both sides of A have opposite signs and both intervals exclude 0. Claimed for an encoder only if this holds for the probability **and** for the calibrated probability. Calibration is one temperature per probe, chosen by Brier score in 5-fold cross-validation on the clean training tracks.
2. "Most of the gain is specific to the tool" is claimed only if own gain minus 2 x resample gain is above 0.
3. B with signalsmith as the reference, and B for PANNs.
4. Sensitivity: every contrast with accuracy, and with log probability floored at 1e-4.

## Expected results, written before scoring

Probability of the correct class, percentage points:

| Contrast | Old 400 tracks | Stage-one 160 tracks | Expected on 240 |
|---|---|---|---|
| A, AST | +6.0 [3.8, 8.3] | +4.3 [0.9, 7.5] | +4 to +6 |
| A, PANNs | +5.4 [3.0, 7.8] | +5.0 [1.7, 8.5] | +4 to +6 |
| B, AST | +8.7 [5.9, 11.6] | +7.8 [3.7, 11.9] | +7 to +9 |
| B, PANNs (secondary) | +3.4 [0.8, 5.9] | +6.0 [2.2, 10.1] | +2 to +6 |

We expect no significant gain on resample shifts, and A with accuracy may not be significant. We do not expect the ranking flip to pass: on the 160 tracks no encoder had both sides significant, and on the old 400 no encoder had both sides significant after calibration. The resample and signalsmith scores of the 160 tracks were computed only for this planning step.

## What each outcome allows us to say

| Outcome | Claim |
|---|---|
| A and B | The test tool affects which augmentation looks better, and the measured gain is at least partly specific to the tool ("mostly" only under secondary 2) |
| B only | The gain is at least partly specific to the tool. No claim about comparing augmentations |
| A only | Augmentation helps more on its own tool. Close to Mintun et al. (2021), so a weak result |
| Neither | Reported as a failure, in the appendix |

## Limits

- Frozen encoders with linear probes, one dataset and one split of training shifts. This is not evidence about networks trained from scratch.
- The clean-only probe loses little on resample shifts, so there is little for augmentation to recover there. B therefore means that augmentation repaired damage done by the tool. It does not show that augmentation cannot help with real pitch changes.
- Resample also changes the tempo, by about 12% at 200 cents. Signalsmith, which keeps the tempo, is the check on this.

## Run it

```
run/20_confirm.sh
```
