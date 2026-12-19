# SE calibration: a post-SMOKE diagnostic (Revision 4)

**Status: POST-SMOKE DIAGNOSTIC. Not part of the pre-registered confirmatory analysis.**

This diagnostic was proposed after the first SMOKE run (`records/smoke_run1_failed/`) and approved by the research team at Checkpoint 2. It was written and committed before it was run. It uses synthetic data only and never reads CIFAR-10 or CIFAR-10-C. It has no pass/fail threshold. Whatever it shows, it does not change:

- the SE estimator;
- the primary metric or the mask;
- the bounds, the TOST, Holm or the verdict rule;
- any other part of the design.

A result that suggests the SE is miscalibrated is reported to the research team as it is. The team decides what follows.

## Why

T4 and T5 in the first SMOKE run gave ten estimates. In that report the sum of their squared standardized errors was about 23.7 with 10 degrees of freedom. This raised the question whether the image-clustered SE is too small.

One run per condition cannot answer it. That sum also treated the ten values as independent, and they share their synthetic originals. This diagnostic replaces that remark with a direct calibration.

## Design

- **Seeds** 0–199, fixed, 200 replications. Each uses its own `numpy.random.default_rng(seed)`.
- **Data**, the T4/T5 generator of `src/cn_smoke.py`, unchanged and in the same order of draws:
  - 10,000 uniform uint8 originals of 32×32×3;
  - 10,000 labels (drawn so that the stream is the same, then not used);
  - five truncated severities, using the formula of `make_cifar_c.py` with `np.uint8`;
  - five rounded severities, using the same formula with `np.rint`.
- **Estimate**: `D_s` and its image-clustered SE from `cn_analyze.estimate` under the primary mask (original value 102..153), for each of the 10 conditions (2 quantizers × 5 severities). Each condition uses its own SE.
- **Theoretical expectation**, per seed and condition. The mask depends on the originals only, so given the originals the number of included values is fixed, and
  `E[D_s | x] = model_mean(n_o(x), model_pmf(255·c_s, q), CELLS["primary"])`.
  This is the censored Gaussian model of `cn_analyze`. Clipping at 0 and 255 is included exactly, then floor or rounding is applied, and the result is weighted by that seed's own counts of each original value 102..153. The nominal values (−0.5 for truncation, 0 for rounding) are reported beside it. Their difference is the clipping correction, expected below 2.2e-4 level.
- **Identity check**, first. Seed 20261219, with the T1 draws consumed first, must reproduce exactly the T4 and T5 means of the rerun `results/smoke.json`. If it does not, the script stops. The same output also gives the standardized errors of that SMOKE seed, each computed with its own SE and its own exact expectation.

## Reported, per quantizer and severity

| Quantity | Definition |
|---|---|
| empirical mean | mean of `D` over the 200 seeds; also its mean minus the expectation, with Monte Carlo SE |
| expectation | mean, min and max over seeds of the model expectation; nominal value; clipping correction |
| empirical SD | SD of `D` over seeds (ddof 1) |
| RMS estimated SE | `sqrt(mean(SE²))` over seeds |
| ratio | empirical SD / RMS SE, with an approximate 95% interval `ratio·(1 ± 1.96/sqrt(2·199))` (normal approximation for an SD) |
| standardized error | `z = (D − E) / SE`: its mean (with Monte Carlo SE) and SD |
| coverage | share of seeds whose `D ± 1.96·SE` contains `E`, with binomial Monte Carlo SE `sqrt(p(1−p)/200)` |

## Sharing between conditions

- Within one seed, all 10 conditions share the same synthetic originals `x`. Their noise draws are separate and consecutive draws of one generator.
- Truncated and rounded data use different noise draws.
- Different seeds use different generators.

Given `x`, the noise of the 10 conditions is independent. However, `x` is common to all of them, and it fixes the counts and the expectation.

The diagnostic reports the 10×10 correlation matrix of `z` across seeds and its largest off-diagonal value. The approximate SE of a zero correlation is 1/sqrt(199) ≈ 0.071. **No pooled chi-square over the conditions is computed.** The per-condition statistics are the result.

## Running

After T1–T12, the TOST boundary tests and the mechanism table have passed and been written:

```sh
sh run/cn.sh calibrate     # results/se_calibration.json, results/se_calibration_draws.csv
```

It uses 4 worker processes by default, CPU only. Results do not depend on the number of workers.
