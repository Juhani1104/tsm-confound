# P3 Phase 2, work A: is CIFAR-10-C Gaussian noise 0.5 level too dark?

**Status: Revision 4, SMOKE to be rerun; no result on the official data exists yet.**

- The pre-registration was first pushed as Revision 3 (commit `e6b9487`). At that time the CIFAR-10 archive and the official code were verified, but the CIFAR-10-C download from Zenodo was still in progress.
- The first SMOKE run stopped in T6 with a division by zero in the TOST at SE = 0. It is recorded in [`records/smoke_run1_failed/`](records/smoke_run1_failed/), and the approved fix is Revision 4 (`PREREGISTRATION.md`, section 12).
- The CIFAR-10-C download has since finished, and its md5 matches Zenodo.
- The structure check has **not** been done: `src/cn_inspect.py` needs a fix for numpy 2.5.5 that has not yet been approved.

The analysis script refuses to run until the md5 and the structure check have both passed. This page is updated once the analysis has run (see `EXPERIMENT_REPORT.md`, written after the analysis).

The script that made CIFAR-10-C (`make_cifar_c.py`, hendrycks/robustness) adds float64 Gaussian noise to each CIFAR-10 test image. It then stores the result with `np.uint8(...)`, which drops the fraction instead of rounding. If the released `gaussian_noise.npy` was made that way, every value that was not clipped is on average 0.5 level darker than its noisy value. This sub-study measures whether that is so in the released file. It does not train a model and makes no claim about accuracy or about the other corruptions.

It belongs to P3, the question of whether image-processing implementations act as hidden confounds between data augmentation and robustness evaluation. Here the case is an implementation-level artifact inside a public benchmark.

## Files

| File | What |
|---|---|
| [`PREREGISTRATION.md`](PREREGISTRATION.md) | question, data, correspondence gate, the one primary metric, mask, decision rule, scope; fixed before analysis |
| [`SOURCE_ANALYSIS.md`](SOURCE_ANALYSIS.md) | the generating code, line by line, from the float noise to the uint8 file; version caveats |
| [`INDEPENDENT_SPEC.md`](INDEPENDENT_SPEC.md) | the analysis specified for an independent re-implementation |
| `EXPERIMENT_REPORT.md` | results, audit, red-team review, limitations (after the analysis) |
| `config.json` | URLs, checksums, pinned commit, severities, mask, bounds |
| `src/cn_fetch.py` | resumable download, md5 checks, extraction, official code at its commit |
| `src/cn_inspect.py` | shapes, dtypes and labels only |
| `src/cn_smoke.py` | SMOKE and synthetic validation (synthetic data only): T1–T12, then TOST boundary tests, then mechanism table |
| `src/cn_tost_test.py` | fixed-input boundary tests of the TOST, including SE = 0 (Revision 4) |
| [`SE_CALIBRATION.md`](SE_CALIBRATION.md), `src/cn_se_calibration.py` | post-SMOKE diagnostic: SE calibration on 200 synthetic seeds; not confirmatory |
| [`records/`](records/) | permanent records of runs, such as the first, failed SMOKE run |
| `src/cn_analyze.py` | correspondence gate and primary analysis; refuses to run before the pre-registration is pushed |
| `src/cn_figures.py`, `src/cn_key_numbers.py`, `src/cn_env.py` | figure, key numbers for a later `verify/key_numbers.py`, environment record |
| `requirements-lock.txt` | `pip freeze` of the virtual environment |
| [`REVISION_HISTORY.md`](REVISION_HISTORY.md) | versions, commits, the SMOKE failure and its fix, procedural deviations |

## Reproduce

CPU only, about 4 GB of disk. From `p3/cifar_c_noise_bias/`:

```sh
sh run/cn.sh setup     # .venv from requirements-lock.txt (Python 3.12)
sh run/cn.sh fetch     # 2.9 GB from Zenodo (resumable) and CIFAR-10; md5 checked
sh run/cn.sh inspect   # results/structure.json
sh run/cn.sh smoke     # results/smoke.json, tost_boundary.json, synthetic_mechanism.json
sh run/cn.sh calibrate # results/se_calibration.json (post-SMOKE diagnostic)
sh run/cn.sh           # env, gate, primary analysis, figure, key numbers
```

Data, downloads, the virtual environment and the official code checkout stay in `data/` and `.venv/`, which Git ignores.
