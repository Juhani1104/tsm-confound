# R1–R3 prospective confirmation, 2026-12-20

**Status.** A feasibility round has already been run and looked at: the first 8 of the 24 pieces in R1 and in R2, and 160 of the 400 tracks in R3. Its rules were fixed beforehand but were not public, so it does not count as pre-registered. What is registered here, before any scoring, is the part not yet run:

- **R1 and R2:** the other 16 pieces in each list (entries 9 to 24). Primary contrasts, thresholds and analysis are those below, unchanged. The 16 are analysed on their own, and the first 8 are reported separately.
- **R3:** the accuracy test below was run on the 160 tracks and its primary contrast failed. For the other 240 tracks it is replaced by `20-r3-confirmation.md`.

Feasibility results:

| Test | Primary contrast | Result |
|---|---|---|
| R1, 8 pieces | Edwards advantage at 10 cents, librosa minus direct tuning (F1 points) | +16.02 [12.68, 19.72] |
| R2, 8 pieces | F1 after timing correction minus before (points) | +65.59 [56.15, 75.53] |
| R3, 160 tracks | AST interaction, accuracy (points) | +4.38 [-0.94, +9.69], failed |

Run everything that is left with `run/20_confirm.sh`. It stops unless the registered files match the public `main`.

The original specification follows.

These experiments follow the 12/20 exploratory results and use fixed new
examples or new processing conditions. The statistical unit is the piece/track.
Report all prespecified contrasts, including negative results. Technical smoke
uses previously scored items only. 20,000 paired bootstrap samples, seed
20261220, 95% percentile interval. No tuning on the holdout scores.

## R1 direct-tuning reference
24 MAESTRO v3 test MIDI performances, selected from sorted eligible performances
(minimum duration 36s) excluding both maestro_pick and maestro_holdout with seed
20261220; fixed manifest index/maestro_direct_render.json. Renderer TinySoundFont
0.3.7 at 32 kHz and soxr_hq to 16 kHz, preserving the same rounded MIDI event
schedule. Render 33s, score the first 29s, onset F1 within 50ms in source time,
original MIDI pitch (all magnitudes below 50 cents). Apply one common gain per
piece/font based on clean peak. Clean, ±1 and ±10c direct tuning, Librosa,
Signalsmith and resampling (source-time scaling for resample). Fixed released
Kong and Edwards checkpoints, no fitting. Fonts are the bank-0 program-0 pianos:

- FluidR3_GM (Ubuntu fluid-soundfont-gm 3.1-5.3build1, MIT);
  SHA256 74594e8f4250680adf590507a306655a299935343583256f3b722c48a1bc1cb0.
- TimGM6mb (Ubuntu timgm6mb-soundfont 1.3-5build1, GPL-2);
  SHA256 c5378b62028c920cb11e4803327983fee2f2cdff5dc89c708e39da417e51c854.

Primary: at ±10c the Edwards-minus-Kong change from clean under Librosa minus
under direct tuning, averaging both directions and fonts within each piece.
Support requires interval lower bound > 0 and point estimate >= 3 F1 points.
Report clean F1, all tool/direction/font means and the ±1c contrast. Validate
relative tuning with isolated sustained note FFT and equal sample length.
Direct render controls event schedule and tuning for these synthesizers;
neither it nor resampling is an unrestricted ground truth for recorded audio.

## R2 independent mapping
The 24 existing maestro_holdout performances have not been scored with the
large-block Rubber Band condition. Original magnitudes and directions from
the manifest, 93s input and first 89s source-time scoring consistent with
holdout_piano.py. Reuse existing clean F1 with exact same checkpoint/preprocessing.
For each piece and ± magnitude compare Pedalboard large-block R3 and 4096-frame
pylibrb R3. Predict time map from hop decisions on independent synthetic noise
before scoring. Validate map on a separate decaying burst train spaced 1.2s
using observed onset lags. For independent correction, apply predicted lag
directly to output onsets; do not fit to MIDI or model predictions.
Primary: average large-block aligned-minus-nominal F1 over both models
and both directions within each piece. Support if lower CI > 0 and mean >= 5
F1 points. Report per-model recovery, absolute F1, clean score, small-block
control, and burst-map error. Use old pilot pieces only for technical smoke.

## R3 FMA model selection
All 400 remaining official FMA-small test tracks unused in the previous
400-track FMA classification evaluation, fixed IDs and labels in
index/fma_r3_holdout.json (50 per genre). Use existing training embeddings
from train_tool_matrix_fma_train.npz, identical AST/PANNs feature extraction
and logistic regression C=0.5 with training examples weight 0.5 per clean and
augmented copy. Main recipe exactly as previous matrix: clean and Librosa
or Torchaudio ±200c at their earlier fixed defaults, middle 10s mono 32kHz.
Report clean-only probes and both augmented probes. Fixed primary AST,
secondary PANNs. Define D_L and D_T as Librosa-trained minus Torchaudio-trained
accuracy under the respective test recipe, pooling directions within track.
Primary interaction D_L-D_T; support for ranking flip requires D_L>0 and
D_T<0 with both 95% intervals excluding zero and interaction CI above zero.
Practical interaction threshold >= 3 pp. Any undecodable track is recorded
and excluded by the same preexisting minimum 12s audio rule. No replacements.
