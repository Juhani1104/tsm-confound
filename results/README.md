# Results

## Tests of the main claims: `confirmatory/`

Rules, data and thresholds were fixed before each run. For P1, R1, R2 and R3 they were also on the public `main` before the run. For the held-out piano test they were committed locally about an hour before the run (18 December 2026, 07:50 +0800) but pushed only after it, so GitHub does not show the order. Every test is listed, whether it passed or not.

| Test | Question | Primary result [95% interval] | Outcome | Rules | Files |
|---|---|---|---|---|---|
| Held-out piano, 24 pieces | Is the advantage of Edwards' augmented model larger under a phase vocoder than under resampling? | +9.64 F1 points [7.98, 11.62] | passed | `src/holdout_piano.py` | `holdout_piano.jsonl`, `summary_holdout_piano.txt` |
| P1, Beat This!, 998 tracks, 12 models | Does Rubber Band augmentation help more against Rubber Band than against resampling? | +0.08 F points [-0.04, +0.20] | **failed** | `src/bt_tool_matrix.py` | `bt_tool_matrix.jsonl.gz`, `bt_train_p1.jsonl`, `summary_bt_tool_matrix.txt` |
| R1, 16 pieces, 2 soundfonts | Does that advantage remain when the piano is retuned directly, without a tool? Librosa minus direct tuning, 10 cents | +11.82 F1 points [9.26, 14.53] | passed | `experiments/18-r1-r3-holdout.md` | `r1_direct_confirm.jsonl.gz`, `summary_r1_confirm.txt`, `summary_r1_details.txt` |
| R2, 16 pieces | Does a timing correction, computed without labels or model output, recover Rubber Band's loss? | +66.11 F1 points [59.23, 72.65] | passed | `experiments/18-r1-r3-holdout.md` | `r2_timing_confirm.jsonl.gz`, `summary_r2_confirm.txt` |
| R3-A, 240 tracks | Does the test tool affect which augmentation looks better? | AST +4.16 [1.24, 7.08], PANNs +5.21 [2.19, 8.31], points of probability | passed | `experiments/20-r3-confirmation.md` | `r3_per_track.csv.gz`, `summary_r3_confirm_holdout.txt` |
| R3-B, 240 tracks | Is the gain from librosa augmentation larger on librosa shifts than on resample shifts? (AST) | +7.39 points of probability [3.60, 11.19] | passed | `experiments/20-r3-confirmation.md` | same as R3-A |

Read with these limits:

- **R3, accuracy instead of probability:** for AST neither A (+2.92 [-2.08, +7.71]) nor B (+5.42 [-0.21, +10.83]) is significant. An earlier test of A with accuracy, on 160 other tracks, also failed.
- **R3, ranking flip:** not shown. No encoder has both sides significant.
- **R3-B, how much:** the AST gain is +6.56 points on librosa shifts and -0.83 [-2.87, +1.20] on resample shifts.
- **R1:** Edwards' model keeps a small advantage under direct tuning, +0.96 [0.61, 1.32].
- **R1, tuning check:** the directly tuned references are within 0.01 cents of the target at ±1 and ±10 cents, for both soundfonts. `summary_r1_details.txt` has the measured values and the mean for every tool, direction and soundfont.
- **P1, secondary:** S1 (corrected labels) +0.16 [0.03, 0.29] passed after Holm, and S2 (0.00) did not.

`r3_per_track.csv.gz` is written by `src/r3_per_track.py` from embeddings that are too large for git. The `.jsonl.gz` files hold the raw model predictions or per-track scores. Unpack them before passing them to the analysis scripts.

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
