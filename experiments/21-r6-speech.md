# 21. Is the gain from pitch augmentation real, for speech networks trained from scratch? (pre-registered)

**Status:** registered when this file is merged into the public `main`. At that point no network has been trained on this data with pitch augmentation, and no clip of the official test list has been decoded.

**Question:** Small networks learn 35 spoken words, with pitch-shifted copies made by one tool. Is the measured gain larger when the test clips are shifted by the same tool than when they are shifted by resampling (B)? Does the size of that difference depend on the tool's FFT size (F)? librosa's hop is a quarter of the FFT size by default, so the hop changes with it: 2048/512 against 512/128. Below, "FFT size" always means this pair.

Experiment 20 asked B with frozen encoders and linear probes. Here the whole network is trained.

## Step 1, already done (validation clips only)

`src/r6_headroom.py` trained three networks without pitch augmentation and measured how much accuracy each tool costs them. Its rules were fixed before measuring and chose the shift size (±100 cents) and whether F is asked (yes). Accuracy without a shift was 96.6%. Loss in points, mean of both directions:

| Shift | librosa, FFT 2048 (default) | librosa, FFT 512 | signalsmith | resample |
|---|---|---|---|---|
| ±10 cents | 3.56 | 0.32 | 0.57 | -0.01 |
| **±100 cents** | **8.08** | 1.83 | 0.91 | 0.26 |
| ±200 cents | 17.10 | 2.96 | 1.79 | 1.24 |
| ±300 cents | 23.70 | 4.77 | 3.24 | 3.20 |

The ±10 cent loss of librosa 2048 is one-sided: 6.91 points for +10 and 0.21 for -10. A check on 200 clips shows why. For +10 cents librosa's phase vocoder uses one phase step twice at the first frame. For -10 cents a 1 s clip is too short for it to skip a frame. Directions are therefore also reported separately. All values are in `results/summary_r6_headroom.txt`.

## Fixed design

- **Data:** Speech Commands v0.02, all 35 words, official lists: 84,843 training clips and 11,005 test clips, with no speaker in both. All test clips are used. Clips are cut or zero-padded to 1 s.
- **Arms:** no pitch augmentation, librosa 2048, librosa 512, resample. In the last three, each clip is replaced by a shifted copy with probability 0.5. There are 8 copies of each clip, with shifts drawn evenly from ±200 cents. All tools use the same shifts.
- **Network and training:** as in step 1 (30 epochs, last epoch used, nothing selected on validation). Seeds 10 to 14, none used in step 1. With the same seed, all arms have the same starting weights, clip order, time shifts and choice of clips.
- **Number of seeds:** in step 1 the losses at ±100 cents differed by at most 0.3 points between seeds. With that spread, five seeds give an interval of about ±0.2 to ±0.5 points. No seeds are added afterwards.
- **Test shifts:** ±10, ±100, ±200 and ±300 cents with librosa 2048, librosa 512, signalsmith and resample. Primary: ±100, both directions averaged.
- **Primary measure:** accuracy in points, the usual measure for this dataset and the one used in step 1.
- **Order:** the test clips are decoded only after all 20 networks exist, and scored once. If a run crashes, the same seed is started again.

Gain(arm, tool) is the accuracy of the arm minus that of the arm without augmentation, on clips shifted by that tool. Inflation(arm) is its gain on its own tool minus its gain on resample.

## Primary questions

- **B.** Inflation(librosa 2048) is above 0.
- **F.** Inflation(librosa 2048) minus inflation(librosa 512) is above 0.

Each passes only if two 95% intervals are above 0: a bootstrap over speakers (20,000 samples, seed 20261220, networks averaged) and a t interval over the 5 seeds. The p value is the larger of the two. Holm correction over B and F at 0.05.

## Secondary, reported whatever they show

1. "Most of the gain is specific to the tool" is claimed only if own gain minus 2 x resample gain is above 0, by both intervals.
2. B and F with signalsmith as the reference, at ±200 cents, and for each direction.
3. Repair: the gain of every arm on every tool, minus its gain on clips without a shift. This removes differences in clean accuracy. On the arm's own tool it shows whether the network learns to undo the damage. On the other tools it shows whether the repair transfers, for example from librosa 2048 to librosa 512 or signalsmith, or from resample to librosa 2048.
4. Ranking of the librosa 2048 arm and the resample arm, on librosa 2048 and on resample. At ±100 cents resampling costs the network without augmentation only 0.26 points, so **the resample side mainly shows which arm has the higher clean accuracy, not which is more robust to pitch**. A flip will be described in those words.
5. Accuracy without a shift for every arm.
6. Sensitivity: every contrast with the probability of the correct word.

Secondary results are not corrected for multiple tests.

## Expected results, written before training

| Contrast at ±100 cents | Expected, points |
|---|---|
| Own gain, librosa 2048 | +5 to +7.5 |
| Own gain, librosa 512 | +0.8 to +1.7 |
| Gain on resample, both librosa arms | -0.5 to +0.5 |
| B | +5 to +7.5 |
| F | +3.5 to +6.5 |

The prediction for F comes from the ±10 cent losses: the setting that does more damage when the pitch hardly changes should show more inflation.

B and F largely follow from step 1. Augmentation can mostly win back only what the tool took away: 8.08 points for librosa 2048, 1.83 for librosa 512 and 0.26 for resample. If augmentation repairs the damage at all, both will probably pass. What step 1 cannot tell us is:

- whether a network trained from scratch learns to repair the damage, and how much of it;
- whether that repair transfers to other tools. We have no firm expectation here.

## What each outcome allows us to say

| Outcome | Claim |
|---|---|
| B and F | For networks trained from scratch, the measured gain is at least partly specific to the tool, and the FFT size (with its hop) changes by how much |
| B only | The gain is at least partly specific to the tool. No claim about the FFT size |
| F only | The FFT size (with its hop) changes the measured gain. No claim that the gain is inflated |
| Neither | Reported as a failure |

## Limits

- One dataset, one small network, 1 s clips. The librosa damage depends on clip length.
- The network without augmentation loses only 0.26 points on resample shifts, so augmentation has little to gain there. If librosa augmentation repairs librosa's damage at all, B is likely to pass. B means that the measured gain is repair of the tool. It does not show that augmentation cannot help with real pitch differences between speakers. The same holds for F, so neither is a surprising result by itself.
- F cannot separate the FFT size from the hop, because both change together.
- Training shifts cover ±200 cents and the primary test uses ±100, so the test does not go beyond the trained range.
- Resample also changes the duration, by about 6% at 100 cents. Signalsmith, which keeps the duration, is the check on this.

## Run it

```
python -I src/r6_headroom.py prepare
run/21_r6_speech.sh
```

The script stops unless this page and the code are on the public `main` and unchanged.
