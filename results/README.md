# Results

## Tests of the main claims: `confirmatory/`

Rules, data and thresholds were fixed before each run. For P1, R1, R2, R3, R6 and R7 they were also on the public `main` before the run. For the held-out piano test they were committed locally about an hour before the run (18 December 2026, 07:50 +0800) but pushed only after it, so GitHub does not show the order. Every test is listed, whether it passed or not.

| Test | Question | Primary result [95% interval] | Outcome | Rules | Files |
|---|---|---|---|---|---|
| Held-out piano, 24 pieces | Is the advantage of Edwards' augmented model larger under a phase vocoder than under resampling? | +9.64 F1 points [7.98, 11.62] | passed | `src/holdout_piano.py` | `holdout_piano.jsonl`, `summary_holdout_piano.txt` |
| P1, Beat This!, 998 tracks, 12 models | Does Rubber Band augmentation help more against Rubber Band than against resampling? | +0.08 F points [-0.04, +0.20] | **failed** | `src/bt_tool_matrix.py` | `bt_tool_matrix.jsonl.gz`, `bt_train_p1.jsonl`, `summary_bt_tool_matrix.txt` |
| R1, 16 pieces, 2 soundfonts | Does that advantage remain when the piano is retuned directly, without a tool? Librosa minus direct tuning, 10 cents | +11.82 F1 points [9.26, 14.53] | passed | `experiments/18-r1-r3-holdout.md` | `r1_direct_confirm.jsonl.gz`, `summary_r1_confirm.txt`, `summary_r1_details.txt` |
| R2, 16 pieces | Does a timing correction, computed without labels or model output, recover Rubber Band's loss? | +66.11 F1 points [59.23, 72.65] | passed | `experiments/18-r1-r3-holdout.md` | `r2_timing_confirm.jsonl.gz`, `summary_r2_confirm.txt` |
| R3-A, 240 tracks | Does the test tool affect which augmentation looks better? | AST +4.16 [1.24, 7.08], PANNs +5.21 [2.19, 8.31], points of probability | passed | `experiments/20-r3-confirmation.md` | `r3_per_track.csv.gz`, `summary_r3_confirm_holdout.txt` |
| R3-B, 240 tracks | Is the gain from librosa augmentation larger on librosa shifts than on resample shifts? (AST) | +7.39 points of probability [3.60, 11.19] | passed | `experiments/20-r3-confirmation.md` | same as R3-A |
| R6-B, speech, 11,005 clips, 20 networks trained from scratch | Is the gain from librosa augmentation larger on librosa shifts than on resample shifts? (FFT 2048, ±100 cents) | +6.49 points of accuracy [5.71, 7.40] | passed | `experiments/21-r6-speech.md` | `r6_test_compact.npz`, `summary_r6_test.txt` |
| R6-F, same networks | Is that difference larger with FFT 2048 than with FFT 512 (the hop changes with it)? | +5.35 points of accuracy [4.69, 6.15] | passed | `experiments/21-r6-speech.md` | same as R6-B |
| R7-B, images, 3,925 test images, 20 networks trained from scratch | Is the gain from bilinear rotation augmentation larger on bilinear rotations than on a high-resolution reference? (±5°) | +4.25 points of accuracy [3.71, 4.79] | passed | `experiments/22-r7-image.md` | `r7_test_compact.npz`, `summary_r7_test.txt` |
| R7-N, same networks | The same for nearest-neighbour rotation (±15°) | +21.22 points of accuracy [20.10, 22.35] | passed | `experiments/22-r7-image.md` | same as R7-B |

Read with these limits:

- **R3, accuracy instead of probability:** for AST neither A (+2.92 [-2.08, +7.71]) nor B (+5.42 [-0.21, +10.83]) is significant. An earlier test of A with accuracy, on 160 other tracks, also failed.
- **R3, ranking flip:** not shown. No encoder has both sides significant.
- **R3-B, how much:** the AST gain is +6.56 points on librosa shifts and -0.83 [-2.87, +1.20] on resample shifts.
- **R1:** Edwards' model keeps a small advantage under direct tuning, +0.96 [0.61, 1.32].
- **R1, tuning check:** the directly tuned references are within 0.01 cents of the target at ±1 and ±10 cents, for both soundfonts. `summary_r1_details.txt` has the measured values and the mean for every tool, direction and soundfont.
- **P1, secondary:** S1 (corrected labels) +0.16 [0.03, 0.29] passed after Holm, and S2 (0.00) did not.
- **R6, B and F were expected to pass.** The rules say so, based on the validation clips. On the test clips, too, the networks without augmentation lose 8.5 points to librosa 2048 but only 0.5 to resampling, so there is little to gain on resample shifts. The intervals in the table are over speakers. Those over the 5 seeds are [6.20, 6.78] for B and [4.99, 5.71] for F.
- **R6, ranking:** the librosa 2048 arm beats the resample arm by 5.87 points on librosa 2048 and is 0.22 points worse on resample. Both intervals exclude 0, but the second number mainly reflects clean accuracy, as the rules say.
- **R6, expectations missed:** the librosa 512 arm gained 1.76 points on its own tool (expected at most 1.7) and 0.62 on resample (expected at most 0.5).
- **R6, scope:** one dataset, one small network, 1 s clips.
- **R7, B and N were expected to pass**, as the rules say, and both fell in the expected ranges (B +2.5 to +5, N +12 to +22). The intervals in the table are over images. Those over the 5 seeds are [3.76, 4.74] for B and [20.00, 22.45] for N.
- **R7, "most of the gain is specific to the tool":** for bilinear, own gain minus 2 x reference gain is above 0 at ±5° (+4.54) and ±15° (+1.79), but not at ±30° (+0.83 [-0.08, +1.73]).
- **R7, scope:** one dataset, one small network, 64 px input with a disc mask.

### R6, secondary: does the repair transfer to other tools?

Points of accuracy won back at ±100 cents, after subtracting the arm's gain on clips without a shift. Not corrected for multiple tests.

| Trained with | on librosa 2048 (loss 8.47) | on librosa 512 (loss 2.22) | on signalsmith (loss 0.89) | on resample (loss 0.46) |
|---|---|---|---|---|
| librosa 2048 | +6.64 | +1.17 | +0.56 | +0.15 (seed interval includes 0) |
| librosa 512 | +2.77 | +1.36 | +0.26 | +0.22 |
| resample | +0.66 | +0.31 | +0.19 | +0.26 |

Networks trained from scratch learn to undo most of the damage of their own tool (78% for librosa 2048). Part of this carries over between the two librosa settings. Training with resample wins back only 8% of the librosa 2048 loss.

### R7, secondary: ranking against the reference arm, and other changes

Accuracy of each tool arm minus that of the reference arm, in points. All intervals (images and seeds) exclude 0. Not corrected for multiple tests.

| Arm | Rotation | tested with its own tool | tested with the reference |
|---|---|---|---|
| nearest | ±15° | +20.47 | -2.89 |
| nearest | ±30° | +28.57 | -6.82 |
| bilinear | ±15° | +5.47 | -0.61 |
| bilinear | ±30° | +9.51 | -2.05 |

Tested with its own tool, each arm looks better than the reference arm. Tested with the reference, it is worse. Unlike R3 and R6, the reference side measures real robustness here: a reference rotation of 15° or 30° costs the network without rotation 7 and 21 points.

The arms saw only rotations. Yet the bilinear arm's inflation on a bilinear shift by half a pixel is +11.89 [11.04, 12.75] (that shift costs the network without rotation 13.64 points), +3.82 on bilinear zoom by 1.05 and +1.79 on bilinear shear by 15°. The nearest arm's is +6.55 on nearest shear. The reference arm's is at most +0.63 anywhere. The networks learn the interpolation, not only the rotation.

`r3_per_track.csv.gz` is written by `src/r3_per_track.py` from embeddings that are too large for git. `r6_test_compact.npz` is written by `src/r6_compact.py`, which also recomputes B and F from it. `r7_test_compact.npz` is written by `src/r7_compact.py`, which reruns the accuracy report from it. The `.jsonl.gz` files hold the raw model predictions or per-track scores. Unpack them before passing them to the analysis scripts.

## Everything else in this folder

Exploratory experiments. The scripts read and write these paths.

| Files | Experiment |
|---|---|
| `check_transforms.*`, `artifacts2.*` | 01, the tools |
| `timbre*`, `beats.*` | 02, FMA genre and beats |
| `replicate.txt` | 03, published piano result |
| `piano_*`, `summary_piano_*` | 04, piano transcription |
| `guitar.jsonl`, `summary_guitar.txt` | 05, guitar |
| `nsynth*`, `summary_nsynth*` | 06, NSynth |
| `truevar.jsonl`, `summary_truevar.txt` | 07, real and simulated pitch |
| `aidetect*`, `summary_aidetect.txt` | 08, AI-music detection |
| `rb_*`, `rb4_check.txt`, `bt_lagcurves.*` | 09, Rubber Band drift |
| `vocoder_*` | 10, phase-vocoder timing |
| `bt_spect_check_*` | 11, Beat This! data |
| `bt_train*`, `bt_eval*`, `bt_threshold.*`, `summary_bt*` | 12, Beat This! training |
| `summary_r6_headroom.txt` | 21, speech, step 1 (validation clips) |
| `r7_headroom.npz`, `summary_r7_headroom.txt` | 22, images, step 1 (validation images) |
| `r8_headroom.npz`, `summary_r8_headroom.txt` | 23, pretrained ResNet-50, step 1 (official val split) |
| `r9_headroom.npz`, `summary_r9_headroom.txt` | 24, pretrained ResNet-50 on Imagewoof, step 1 (validation images) |
