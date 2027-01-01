# Results

## Tests of the main claims: `confirmatory/`

Rules, data and thresholds were fixed before each run. For P1, R1, R2, R3, R6, R7, R8, R9, R10, R11, R12, R13 and R14 they were also on the public `main` before the run. The first attempt of R9 ran out of memory while loading the training images, before any network was trained or any test image read; the loading code was amended on `main` (#10) before the second attempt. For the held-out piano test they were committed locally about an hour before the run (18 December 2026, 07:50 +0800) but pushed only after it, so GitHub does not show the order. Every test is listed, whether it passed or not.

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
| R8-N, Flowers102, 6,149 test images, 20 pretrained ResNet-50 fine-tuned at 224 px | Is the gain from nearest-neighbour rotation augmentation (torchvision's default) larger on nearest rotations than on a high-resolution reference? (±15°) | +6.59 points of accuracy [6.14, 7.05] | passed | `experiments/23-r8-pretrained.md` | `r8_test_compact.npz`, `summary_r8_test.txt` |
| R9-N, Imagewoof, 3,929 test images, same recipe | The same question | +4.77 points of accuracy [4.25, 5.31] | passed | `experiments/24-r9-imagewoof.md` | `r9_test_compact.npz`, `summary_r9_test.txt` |
| R10-N, Imagewoof, 3,929 test images, 20 self-supervised vision transformers (DINOv2 ViT-S/14) fine-tuned at 224 px | The same question | +2.92 points of accuracy [2.46, 3.38] | passed | `experiments/25-r10-dinov2.md` | `r10_test_compact.npz`, `summary_r10_test.txt` |
| R10-P, same networks | Does R10-N lie in [+1.8, +4.3], predicted before training from the damage to networks without rotation on the validation images? | +2.92 | held | `experiments/25-r10-dinov2.md` | same as R10-N |
| R11-N, Imagewoof, 3,929 test images, 20 pretrained ResNet-50 fine-tuned with TrivialAugmentWide | Is the gain from torchvision's default TrivialAugmentWide (nearest neighbour) larger on nearest rotations than on a high-resolution reference? (±15°) | +3.76 points of accuracy [3.29, 4.24] | passed | `experiments/26-r11-trivialaugment.md` | `r11_test_compact.npz`, `summary_r11_test.txt` |
| R12-F, Imagewoof, 3,929 test images, 20 pretrained ResNet-50 fine-tuned with lower resolutions | Shrunk to 56 px and back: is the network trained with PyTorch's default shrink (nearest neighbour, no antialiasing) better than the one trained with an antialiased reference when tested with nearest (F1), and worse when tested with the reference (F2)? | F1 +1.68 [1.19, 2.19], F2 -2.73 [-3.27, -2.18] points of accuracy | passed | `experiments/27-r12-downscale.md` | `r12_test_compact.npz`, `summary_r12_test.txt` |
| R13-N, ImageNet-100, 5,000 test images never opened before, 20 pretrained ResNet-50 fine-tuned with TrivialAugmentWide | The same question as R11 | +8.57 points of accuracy [7.94, 9.20] | passed | `experiments/28-r13-imagenet100.md` | `r13_test_compact.npz`, `summary_r13_test.txt` |
| R14-C, FGVC-Aircraft, 3,333 test images never opened before, 35 pretrained ResNet-50 (7 arms) | Shrunk to a quarter and back: choosing which implementation to train with by testing with one that no candidate was trained with (antialiased `Resize`), is the chosen network better under the reference than the one chosen by testing with the training tool (nearest neighbour)? Picked on half the test images, judged on the other half | +7.83 points of accuracy [6.65, 9.00] | passed | `experiments/29-r14-choice.md` | `r14_test_compact.npz`, `summary_r14_test.txt` |
| 31-H1, Food-101, DTD and Caltech-256 (9,999, 1,880 and 10,002 test images never opened before), 210 networks: pretrained ResNet-50 and DINOv2 ViT-S/14, 7 arms, 5 seeds | Rotation (±15°) and lower resolution (a quarter): is the gain of the arm trained with nearest neighbour inflated when it is measured with nearest, against two truths? 12 cells pooled with equal weight | +3.93 [3.65, 4.22] (reference), +3.42 [3.16, 3.68] (`orig_box`) points of accuracy | passed | `experiments/31-grid.md` | `r16_test_*.npz`, `summary_r16_test.txt` |
| 31-H2, same networks | Does choosing with a held-out implementation (bicubic; antialias) pick an arm that is better under the truth than choosing with nearest? Picked on half the test images, judged on the other half | +1.96 [1.38, 2.14] (reference), +1.05 [0.49, 1.31] (`orig_box`); from lower resolution, near 0 for rotation | passed | `experiments/31-grid.md` | same as 31-H1 |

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
- **R8 and R9, N was expected to pass**, from the validation images, and both fell in the expected ranges (R8 +4 to +8.5, R9 +2.5 to +6). The intervals in the table are over images. Those over the 5 seeds are [5.72, 7.45] for R8 and [4.29, 5.25] for R9.
- **R8 and R9, the nearest arm's gain is specific to the tool:** at ±15° it gains +6.28 (R8) and +4.78 (R9) on nearest rotations, and -0.31 [-0.48, -0.13] and +0.01 [-0.23, +0.24] on the reference.
- **R8 and R9, rotation augmentation helps these networks little:** a reference rotation of 30° costs the network without rotation 0.77 (R8) and 1.81 (R9) points, and the reference arm gains +0.08 and +0.66 on it. So these runs show that the gain measured with nearest neighbour is not real, not that it hides a loss.
- **R8, R9 and R10, bilinear:** at 224 px its inflation is small (+0.2 to +0.5 points), and own gain minus 2 x reference gain is not above 0 in R9 at any angle. In R10 it is +0.04 to +0.15 and at no angle above 0 with both intervals.
- **R8 and R9, scope:** one pretrained model (ResNet-50, V1 weights) and one fine-tuning recipe, two datasets, a disc mask.
- **R10 was registered although step 1 said stop.** On the validation images nearest neighbour at ±15° cost the network without rotation 3.86 points, below the threshold of 5 used in R7 to R9. The rules give the reason before any training with rotation: R10 asks whether the effect appears in a second architecture and how large it is, not whether it can be detected. Flowers102 was dropped at step 1 (99% clean accuracy, little to lose). The fine-tuning recipe was changed once in step 1 (SGD to AdamW, after SGD failed on clean accuracy), before any damage under rotation was used.
- **R10, expected ranges:** the nearest arm gains +3.15 on nearest rotations (expected +2 to +4.5) and +0.24 [0.06, 0.41] on the reference (expected -0.5 to +1). The interval for N over the 5 seeds is [2.74, 3.10].
- **R10-P, what it predicts:** inflation equals the excess damage to the network without rotation (damage under the tool minus damage under the reference) minus the excess damage left in the nearest arm. So P predicted that training with nearest removes 50 to 120% of the excess damage. On the test images that excess damage is 3.13 points, and the nearest arm removes 93% of it (inflation minus excess damage -0.22 [-0.39, -0.04]; -0.46 [-0.66, -0.26] at ±30°). The ratio 0.5 to 1.2 comes from exploratory analysis of R6 to R9, not from a registered test.
- **R10, rotation helps little here too:** a reference rotation of 30° costs the network without rotation 1.01 points, and the reference arm gains +0.29 on it.
- **R10, scope:** one vision transformer, one dataset, one recipe, a disc mask. DINOv2's pretraining images (LVD-142M) were not checked for near-duplicates of the test images.
- **R10, the test images were not new, although its rules say so.** The status line of `experiments/25-r10-dinov2.md` says that no image of the official Imagewoof `val` folder had been decoded when the rules were merged. That sentence was copied from R9's rules and is wrong: R9 had scored the same 3,929 images with its ResNet-50 networks on 22 December. R10's networks, recipe and prediction P were fixed from validation images only, before any R10 network saw a test image, but the test set had been used once before.
- **R11, expected ranges:** all five values written before training fell inside them. N +3.76 (expected +2 to +5.5); the default arm's own gain at ±15° +4.03 (+2.5 to +5.5); its gain on the reference +0.27 (-1 to +1); its inflation at ±30° +3.62 (+3 to +7); its inflation on nearest shear by 15° +1.30 (+0.3 to +2). The interval for N over the 5 seeds is [3.18, 4.34].
- **R11, what the default recipe really gains:** at ±15° the default arm gains +0.27 [-0.01, +0.54] on reference rotations (seeds [0.10, 0.44]), and +4.03 on nearest ones. At ±30° it gains +0.99 [0.69, 1.29] on the reference and +4.61 on nearest. The arm that applies the same operations through the reference gains +0.54 and +1.37 on the reference. So TrivialAugmentWide does make these networks somewhat more robust to rotation, but tested with nearest neighbour the gain looks several times as large (4.61 against 0.99 at ±30°).
- **R11, inflation against excess damage (exploratory, computed after the run with the code of R10's report, not registered):** at ±15° nearest neighbour costs the network without TrivialAugmentWide 4.47 [3.94, 5.01] points more than the reference does, and the default arm removes 84% of it (inflation minus excess damage -0.71 [-0.96, -0.46]). At ±30° it removes 91% (-0.34 [-0.54, -0.14]). In R10 it was 93%.
- **R11, the test images were used before**, as its rules say: R9 (22 December) and R10 (24 December) scored the same 3,929 images with networks trained with rotation only. R11's design and expected values come from validation images only.
- **R11, report header:** `summary_r11_test.txt` reuses the report code of R9, whose header for shear, translation and zoom says "arms saw only rotations". In R11 the arms trained with all of TrivialAugmentWide, which includes shear and translation.
- **R11, scope:** one recipe (RandAugment and AutoAugment have the same default but were not run), one pretrained model, one dataset, a disc mask. Our GPU implementation shears about the image centre; torchvision shears about the top-left corner.
- **R12, expected ranges:** all six values written before training fell inside them. F1 +1.68 (expected +0.5 to +3.5); F2 -2.73 (-4.5 to -1); the nearest arm's inflation +1.08 at factor 0.25 (+0.5 to +3.5) and -0.93 at 0.5 (-1.5 to +1); the excess damage of nearest neighbour to the network without augmentation at 0.25 -2.00 (-3 to +0.5); clean accuracy, nearest arm minus reference arm, -0.12 (-1.2 to +0.4). The intervals over the 5 seeds are [1.04, 2.32] for F1 and [-3.59, -1.87] for F2.
- **R12, the excess damage does not predict the inflation here**, as in step 1 and as its rules say: at 0.25 shrinking without antialiasing costs the network without augmentation 2.00 points less than the reference does, yet the nearest arm's inflation is +1.08 [0.38, 1.78]. A tool that does not hurt untrained networks more than the reference can still make the arm trained with it look better.
- **R12, what training without antialiasing gains:** at 0.25 the reference change costs the network without augmentation 24.22 points. Tested with the reference, the nearest arm wins back 16.49 of them and the reference arm 19.22. The bilinear arm, which does not antialias either, shows the same reversal: +1.55 tested with nearest and -1.40 tested with the reference, both intervals excluding 0. Tested with its own tool it is +0.47 [0.01, 0.94] (seeds [-0.17, +1.11]).
- **R12, the test images were used before**, as its rules say: R9, R10 and R11 scored the same 3,929 images. The primary question was chosen after step 1 showed the reversal at 0.25, on validation images only.
- **R12, scope:** one pretrained model, one dataset, one recipe, a disc mask, and bilinear for the way back to 224 px in every arm and test. The reference is one antialiased shrink (bicubic from 448 px). torchvision's default (bilinear with antialiasing, from 224 px) costs the network without augmentation 2.1 to 4.1 points more than the reference, so the claims are relative to the reference.
- **R13, expected ranges:** all seven values written before training fell inside them. N +8.57 (expected +6 to +11.5); the default arm's own gain at ±15° +8.69 (+6 to +11.5); its gain on the reference +0.12 (-1 to +1); its inflation at ±30° +7.83 (+6 to +12); its inflation on nearest shear by 15° +2.03 (+1 to +4); the default arm minus the reference arm at ±15° +7.39 tested with nearest (+5 to +10.5) and -0.29 tested with the reference (-1 to +1). The interval for N over the 5 seeds is [7.87, 9.27].
- **R13, what the default recipe really gains:** at ±15° the default arm gains +0.12 [-0.17, +0.41] on reference rotations (seeds [-0.16, +0.39]), and +8.69 on nearest ones. At ±30° it gains +1.66 [1.28, 2.05] on the reference and +9.49 on nearest. The arm that applies the same operations through the reference gains +0.41 and +2.01 on the reference.
- **R13, inflation against excess damage (exploratory, computed after the run with the code of R10's report, not registered):** at ±15° nearest neighbour costs the network without TrivialAugmentWide 10.09 [9.40, 10.79] points more than the reference does, and the default arm removes 85% of it (inflation minus excess damage -1.52 [-1.85, -1.19]). At ±30° it removes 88% (-1.04 [-1.31, -0.78]).
- **R14, expected ranges:** all nine values written before training fell inside them. C +7.83 (expected +4 to +14), with the same picks as in step 1 (`ds_reference` with antialias, `ds_nearest` with nearest); C with area +7.83 (+4 to +14); E1 +0.40 (-0.5 to +2) and with spline +0.27 (-0.7 to +1.3); E2 +22.41 (+9 to +24); at rotation 15°, the arm picked with bicubic minus the arm picked with nearest +0.59 (0 to +4); the error of nearest's estimate of `ds_nearest`'s gain at 0.25 +6.24 (+1 to +7); clean accuracy of `none` 83.46 (74 to 86). The interval for C over the 5 seeds is [6.72, 8.93].
- **R14, E (secondary only, as step 1 decided):** at rotation 15°, the gain of torchvision's default (`ta_nearest`) is +9.60 on reference rotations. Tested with bicubic it is +10.00, off by +0.40 [0.15, 0.65] (seeds [-0.06, +0.86]); with spline it is +9.86, off by +0.27. Tested with nearest, its training tool, it is +32.01, off by +22.41 [21.41, 23.42]. Both criteria planned for E were met on the test images, but E is not a test of this experiment.
- **R14, the held-out implementations fix the choice everywhere, the estimate only for rotation and for 0.25.** Picking on one half and judging on the other with the reference, the held-out implementations picked the reference arm at every factor (regret 0), and the training tool picked `ds_nearest` at every factor (regret +0.68, +1.82, +3.35, +7.83 at 0.75, 0.5, 0.375, 0.25). For rotation, bicubic and spline erred by at most 0.40 in the default arm's gain at 5°, 15° and 30°, against 12.77 to 22.41 for nearest. But for lower resolutions at 0.75 and 0.375, antialias and area misestimated `ds_nearest`'s gain by 3.3 to 5.0 points, where nearest erred by 2.38 and 4.95; at 0.5 antialias erred by 6.36, area and nearest by 0.49. As the exploratory analysis of R7-R13 found for R12, an antialiased shrink from 224 px is not a stand-in for the reference at mild factors; it ranks the arms the same way, but its gains are not the reference's.
- **R14, without the reference arm (exploratory: planned after the registered result and committed before computing; `src/r14_noref.py`, `summary_r14_noref.txt`):** the held-out implementations share antialiasing with the reference arm, so they might pick it only because it resembles the truth. With only the arms trained with nearest and with bilinear as candidates, at the seven angles and factors, they picked the arm that was better under the reference in six; in the seventh (0.75) the two arms differ by 0.43 [-0.25, +1.12]. Mean regret on the test images: held-out 0.06 (both pairs), nearest 0.83, bilinear 0.06. On the val images of step 1: 0.02, 0.85 and 0.35 (bilinear picked its own arm at 0.25, costing 2.34). So on the test images the held-out implementations did as well as bilinear, not better, which the plan's reading asked for. Without the reference arm the stakes are small: the two arms differ by 0.3 to 1.9 points under the reference.
- **R14, under other truths, and with held-out tools that do not antialias** (exploratory: planned after the registered result and committed before computing; `src/r14_truths.py`, `summary_r14_truths.txt`, `r14_truths.npz`). The test images were decoded again for this. The clean scores and the reference scores at 0.25 came out identical to the registered ones.
  - *Other truths,* made from the original files at their full resolution, not from our 448 px copy. For lower resolution: Pillow's BOX filter (each pixel averages the area it covers, as a sensor with larger pixels would), LANCZOS, and libjpeg's DCT scaling. For rotation: bicubic on the full-resolution square, then shrunk with BOX or LANCZOS. Their mean grey-level gap to the reference is 0.6 to 3.6.
  - *Result for the choice.* Under every truth, the best of the three arms was the one that is best under the reference, at every setting but one. The exception is rotation by 5° under BOX, which made `ta_bilinear` best; there the arms differ by tenths of a point. The held-out implementations' mean regret was at most 0.08 under every truth, and 0 at every factor of lower resolution. Nearest's was 0.45 to 1.01 for rotation and 1.25 to 3.42 for lower resolution. At 0.25, the arm picked with nearest was worse by 3.71 to 7.83 points, depending on the truth. So the choice does not hinge on our reference.
  - *Result for the estimates.* The estimates do depend on the truth. Under the new rotation truths, bicubic's error in the default arm's gain at 15° is -2.65 and -2.70, against +0.40 under the reference; nearest's is +19.4. The new truths also shrink to 224 px differently from the clean images, which accounts for part of this.
  - *Held-out tools that do not antialias.* These are Pillow's NEAREST, which samples other pixels than PyTorch's default, and PyTorch's bicubic without antialiasing. At 0.25 they picked `ds_nearest` under every truth, as nearest did. Their mean regret over the four factors was 1.04 to 3.32, close to nearest's 1.25 to 3.42; antialias and area had 0. By the plan's reading, being held out is not enough: the held-out implementation must also antialias. What the training tool shares with these tests is aliasing, not code.
- **R14, varying only the strength of antialiasing** (exploratory: planned after the checks above and committed before computing; `src/r14_dose.py`, `summary_r14_dose.txt`, `r14_dose.npz`). Each test blurs the 224 px image with a Gaussian, sigma = s x (1/f - 1)/2, then shrinks it with nearest and enlarges it with bilinear. With s = 1, sigma is scikit-image's default for antialiasing; s = 0 is R14's nearest test, and its scores came out identical to the registered ones at every factor.
  - *Choice at 0.25.* Under all four truths the pick moves with s alone: `ds_nearest` at s = 0 and 0.25 (regret 3.71 to 7.83), `ds_bilinear` at 0.5 (2.28 to 6.13), and `ds_reference` from 0.75 on (0). So the amount of antialiasing, with the sampler held fixed, decides the choice.
  - *Reading.* The plan asked for a mean regret of at most 0.2 at s = 1 over 0.5, 0.375 and 0.25 under every truth. That was not met: 0.47 under the reference, 0.36 under BOX, 0.42 under LANCZOS and 0.10 under JPEG scaling. The cause is 0.5, where s = 1 (sigma 0.5 px) still picked `ds_bilinear` (regret 0.29 to 1.40). From s = 1.5 on, the regret was 0 at 0.5, 0.375 and 0.25 under every truth. So scikit-image's default strength is not quite enough here, while torchvision's antialiased `Resize` (R14) was.
  - *Estimates.* Too much blur keeps the right choice but spoils the estimate. At 0.25, the error in `ds_nearest`'s gain goes from +6.24 at s = 0 through +1.35 at s = 1 to -6.60 at s = 2, under the reference. At 0.375, s = 1.5 overstates it by 6.7 to 9.7. The choice is robust to the amount of antialiasing; the estimate is not.
  - At 0.75, sigma is at most 1/3 px and the images barely change, so every strength picks as nearest does (regret 0.50 to 0.82), as the plan expected.
- **31, does the excess damage of the network without augmentation predict the inflation?** (exploratory: planned after the registered result and committed before computing; `src/r16_excess.py`, `summary_r16_excess.txt`). By the identity, inflation = excess damage to `none` − excess damage left in the arm. The points are 72 per truth: each arm trained with nearest or bilinear, tested with the same implementation, at 3 strengths, in the 12 cells. The baseline's excess damage is measured on the even test images, and the inflation on the odd ones.
  - **Overall: it does not predict,** by the rule fixed before computing (Spearman's ρ at least 0.8 and leave-one-dataset-out error at most 1 point, under both truths). ρ is +0.59 (reference) and +0.67 (`orig_box`); the errors are 0.87 and 0.74 points.
  - **Rotation: close under the reference, looser under `orig_box`.** ρ is +0.95 and +0.71, the errors 0.31 and 0.64 points, with slopes 0.85–0.90 and 0.96–1.01. Under `orig_box` it misses the rule's 0.8. The augmented arm mostly repairs the tool's extra damage: the excess damage left is +0.18 of the baseline's (reference) and −0.27 (`orig_box`).
  - **Lower resolution: it does not (ρ +0.28 and +0.54).** At factor 0.25, the nearest arm's inflation is +1.55 to +7.11 under the reference. Yet `none`'s excess damage there is only −3.33 to +2.87, and the arm does better under nearest than under the truth by 0.67 to 4.88 points. Here the inflation comes from the arm fitting its own implementation, which a network without augmentation cannot show.
  - The stage 2 predictor (ResNet-50 seed 0, calibration split) is weaker: ρ +0.51 and +0.47.
  - The planned ratio "share not repaired" cannot be read as a share for lower resolution. Its numerator and denominator are both negative means: excess damage left −1.31 over excess damage to `none` −0.47 (reference), and −0.65 over −0.12 (`orig_box`).
- **31, when does inflation make a choice wrong?** (exploratory: planned after the registered result and committed before computing; `src/r16_mechanism.py`, `summary_r16_mechanism.txt`). Experiment 30's scores are read from its re-execution; that file is added to the repository with experiment 30's results. Notation:
  - a is the arm trained with the implementation t; r is the reference arm.
  - cost = S(r, truth) − S(a, truth): what training with t costs under the truth.
  - D = inflation(a) − inflation(r): the differential inflation.
  - **Identity (checked on every point):** S(a, t) − S(r, t) = D − cost. `none` cancels, so an inflation shared by every arm cannot change a choice; what matters is how much more one arm's gain is inflated than the other's (D). Between two candidates, t prefers its own arm when D exceeds the reference arm's accuracy advantage under the truth (cost). When t's ranking agrees with the truth's, the choice costs nothing; when they disagree, it costs the accuracy gap between the two arms. In experiment 31, t prefers its own arm in 122 points, and in 32 of them that arm is in fact the better one (cost < 0).
  - **Experiment 31:**
    - Rotation: t prefers its own arm in 35 of 36 points, but the mean loss of the two-arm choice is small: 0.24 (reference) and 0.10 (`orig_box`). The signed mean cost is +0.23 and −0.26.
    - Lower resolution: 27 of 36 points, with mean losses of 1.20 and 0.63 (signed cost +1.33 and +0.69).
  - **Experiments 23–30 (predictions stated before computing; both hold):**
    - Rotation: the signed cost is below 1 point in 45 of 46 points; negative values count as below. The exception is experiment 29 at 30°: +2.05.
    - Lower resolution, factor 0.25, nearest arm: cost is +2.73 (experiment 27), +7.66 (29) and +4.39 (30).
    - Mean loss of choosing with t: rotation 0.18, lower resolution 1.41.
  - **Predictors from the network without augmentation: neither qualifies.**
    - Excess damage: Spearman −0.36 and −0.06 with cost on experiment 31, −0.00 on 23–30.
    - The share of the truth's failures that t does not reproduce: +0.26, −0.32 and −0.28.
    - Example: on FGVC-Aircraft at 0.25, nearest damages `none` 2.67 points more than the reference, yet training with it costs 7.66.
    - So neither measure on the unaugmented network that was tested predicts cost. Others were not tested. The points share images, networks and datasets, so they are not independent.
- **R14, rotation choice:** at 15° the arms differ little under the reference (nearest's pick `ta_nearest` costs +0.61, bicubic's pick `ta_bilinear` +0.02, spline's pick none). At 30° nearest's pick costs +1.97 [1.31, 2.64], and both held-out implementations pick the best arm.
- **R14, scope:** one pretrained network, one dataset, one recipe, a disc mask and 5 seeds; C judges on 1,666 images. The held-out implementations, the split of rotation for E and lower resolution for C, and the decision to keep C only were chosen after R7-R13 and step 1 (train and val images only). Clean accuracy is 82.6 to 83.9 in every arm.
- **R13, data and hardware:** ImageNet-100 (the 100 classes of CMC), with 126,689 training images and the 5,000 official validation images of these classes as test images. No script had decoded those before the registered test. The pretrained weights saw the training images (all 1,000 classes) during pretraining. Images were stored as JPEG quality 95 at 448 px. Training ran on rented A100 GPUs (Modal), with batch 128, 3 epochs and learning rate 0.01, chosen in step 1. Clean accuracy is 89.8 to 90.4 in every arm, lower than on the validation images held out from the training set (92.8 to 93.6).
- **R13, report header and scope:** as in R11. The report header "arms saw only rotations" is wrong for these arms. The run covers one recipe, one pretrained model and a disc mask.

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

### R8 to R13, secondary: ranking against the reference arm, and other changes

Accuracy of the nearest arm minus that of the reference arm, in points [interval over images]. Not corrected for multiple tests.

| Data | Rotation | tested with nearest | tested with the reference |
|---|---|---|---|
| R8 Flowers102 | ±15° | +6.39 [5.93, 6.87] | -0.37 [-0.53, -0.21] (seed interval includes 0) |
| R8 Flowers102 | ±30° | +2.83 [2.50, 3.16] | -0.32 [-0.49, -0.15] |
| R9 Imagewoof | ±15° | +4.79 [4.24, 5.36] | -0.31 [-0.53, -0.09] (seed interval includes 0) |
| R9 Imagewoof | ±30° | +3.18 [2.69, 3.68] | -0.39 [-0.63, -0.16] |
| R10 Imagewoof, DINOv2 | ±15° | +3.20 [2.73, 3.69] | +0.07 [-0.10, +0.24] |
| R10 Imagewoof, DINOv2 | ±30° | +1.68 [1.26, 2.10] | +0.04 [-0.14, +0.22] |
| R11 Imagewoof, TrivialAugmentWide | ±15° | +4.63 [4.12, 5.15] | -0.27 [-0.49, -0.06] (seed interval includes 0) |
| R11 Imagewoof, TrivialAugmentWide | ±30° | +2.95 [2.52, 3.39] | -0.38 [-0.61, -0.17] |
| R13 ImageNet-100, TrivialAugmentWide | ±15° | +7.39 [6.83, 7.96] | -0.29 [-0.49, -0.09] |
| R13 ImageNet-100, TrivialAugmentWide | ±30° | +5.43 [4.95, 5.92] | -0.35 [-0.57, -0.13] |

At ±30° the ranking flips in R8, R9 and R11, with both intervals (images and seeds) excluding 0. The deficit on the reference side is about as large as the difference without any rotation (95.04 vs 95.27 in R8, 93.05 vs 93.43 in R9), so it mainly reflects clean accuracy, not robustness to rotation. In R10 the clean accuracies of the two arms are 0.09 points apart (94.72 and 94.81) and the ranking does not flip. In R11 they are 0.14 points apart (93.55 and 93.69), less than the deficit of 0.38 at ±30°. In R13 the ranking flips at ±15° and at ±30°, with both intervals excluding 0, and the two arms' clean accuracies are 0.02 points apart (89.90 and 89.88). So there the deficit is not a matter of clean accuracy: tested with the reference, the default arm is slightly less robust to rotation than the arm that made the same operations through the reference. The bilinear arm is within 0.11 points of the reference arm on the reference at every angle in R8 and R9, within 0.13 in R10 and within 0.10 in R11.

The arms saw only rotations. Yet the nearest arm's inflation on nearest shear by 15° is +1.79 [1.56, 2.03] (R8), +1.21 [0.89, 1.53] (R9) and +0.98 [0.68, 1.28] (R10). As in R7, the networks learn the interpolation, not only the rotation. Clean accuracy is 95.0 to 95.3 (R8), 93.0 to 93.4 (R9) and 94.6 to 94.8 (R10) in every arm: accuracy without a change does not reveal the inflation.

In R11 the arms trained with all of TrivialAugmentWide, shear included. Its default arm's inflation on nearest shear by 15° is +1.30 [0.99, 1.62]; on a half-pixel translation and a 5% zoom it is -0.05 and +0.10. Clean accuracy is 93.2 to 93.7 in every arm. In R13 (the same recipe on ImageNet-100) these are +2.03 [1.68, 2.39], +0.05 and +0.19.

### R12, secondary: ranking against the reference arm at each factor

Accuracy of the nearest arm minus that of the reference arm, in points [interval over images]. Not corrected for multiple tests.

| Factor | tested with nearest | tested with the reference |
|---|---|---|
| 0.75 (168 px) | +0.22 [-0.07, +0.52] | -0.19 [-0.49, +0.11] |
| 0.5 (112 px) | -0.18 [-0.53, +0.15] | -0.67 [-1.03, -0.30] (seed interval includes 0) |
| 0.375 (84 px) | +0.80 [0.42, 1.20] | -0.66 [-1.05, -0.26] (seed interval includes 0) |
| 0.25 (56 px) | +1.68 [1.19, 2.19] | -2.73 [-3.27, -2.18] |

Only at 0.25 does the ranking flip with both intervals excluding 0. At 0.5 and 0.375 every arm's inflation on nearest is below 0, the reference arm's included: there the reference change costs the network without augmentation more than nearest does (6.63 and 13.30 points, against 5.13 and 11.58) and leaves more to win back. Clean accuracy is 93.0 to 93.2 in every arm.

`r3_per_track.csv.gz` is written by `src/r3_per_track.py` from embeddings that are too large for git. `r6_test_compact.npz` is written by `src/r6_compact.py`, which also recomputes B and F from it. `r7_test_compact.npz` is written by `src/r7_compact.py`, which reruns the accuracy report from it. `r8_test_compact.npz`, `r9_test_compact.npz`, `r10_test_compact.npz`, `r11_test_compact.npz`, `r12_test_compact.npz`, `r13_test_compact.npz` and `r14_test_compact.npz` are written by `src/r89_compact.py`, which does the same (for R10 also the prediction P and the excess damage; for R14 the whole report). The `.jsonl.gz` files hold the raw model predictions or per-track scores. Unpack them before passing them to the analysis scripts.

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
| `r10_headroom.npz`, `r10w_headroom.npz`, `summary_r10_headroom*.txt`, `summary_r10w_headroom.txt` | 25, DINOv2 ViT-S/14, step 1 (Flowers102 and Imagewoof validation images; `_sgd_failed`: the first recipe) |
| `r11_headroom.npz`, `summary_r11_headroom.txt` | 26, ResNet-50 with TrivialAugmentWide on Imagewoof, step 1 (validation images, seed 0) |
| `r12_damage.npz`, `r12_headroom.npz`, `summary_r12_damage.txt`, `summary_r12_headroom.txt` | 27, lower resolutions, step 1 (validation images) |
| `r13_headroom.npz`, `summary_r13_headroom.txt` | 28, ResNet-50 with TrivialAugmentWide on ImageNet-100, step 1 (5,000 held-out training images, seeds 0 and 1) |
