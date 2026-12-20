# Revision history (Work A)

This replaces the earlier `revisions/` folder of snapshots and diffs. Those files are still in Git history at commit `7cbb04b`:

- `p3/cifar_c_noise_bias/revisions/v0_initial/`, `v1_revision1/` and `v2_revision2/`, also present at `e6b9487`;
- `v3_revision3/`;
- the diffs `r1_v0_to_v1.diff` to `r4_v3_to_v4.diff`.

To see any of them, run `git show 7cbb04b:p3/cifar_c_noise_bias/revisions/<path>`.

The primary metric, the mask (original value in 102..153), the tolerance [−0.6, −0.4], the SE estimator, the test (TOST + Holm, α = 0.05) and the verdict rule are the same in every version.

## Commits

| Commit | Content |
|---|---|
| `e6b9487` | Revision 3, the pre-registration as first committed and pushed (2026-12-19) |
| `7cbb04b` | Revision 4, after the first SMOKE failure (2026-12-20) |
| finalization commit (after `7cbb04b`) | NumPy fix in `cn_inspect.py`; this file replaces `revisions/`; format fix; identifying information removed. No change to the design |
| results commit | Structure check, SMOKE rerun, formal analysis, figure, key numbers, `EXPERIMENT_REPORT.md` |

## Versions before the first commit (all on 2026-12-19, none run on data or SMOKE)

| Version | Main changes |
|---|---|
| v0 | First complete draft, for Checkpoint 1 |
| v1 | Checkpoint 1 mathematical review of mask selection bias. The −0.5 derivation was made exact (`floor(e) + floor(−e) = −1`). The residual-clipping bound was corrected from 1.8e-4 to 2.2e-4 (a missing `Q(z)` term). The selection bias of the outcome mask was derived. Methods A (symmetric mask), B (conditional expectation) and C (censored likelihood) were added as exploratory. The exploratory likelihood now models clipping. SMOKE went from 9 to 12 checks |
| v2 | Conditional approval of v1. The correspondence gate separates nearest-neighbour ambiguity from arrangement errors, still with a strict stop. The descriptive labels describe the observed mean, not a mechanism. ±0.1 is stated as a mechanism-validation tolerance. TOST, Holm and the ratio-estimator SE are spelled out. The analysis refuses to run before both md5 values and the structure check pass |
| v3 | Final approval. The wording of `nn_ambiguity` changed: the observed distance is compatible with correct pairing but does not confirm it, and `T_s` is an approximate diagnostic threshold. The record of procedural deviations before the push was added. Committed as `e6b9487` |

## Revision 4: the SMOKE failure and its fix

The first SMOKE run (at `e6b9487`) stopped in T6, a known shift of exactly −1. That shift makes every image residual 0, so SE = 0, and `tost` raised `ZeroDivisionError`. T1–T5 had passed; T7–T12 had not run. The record is in `records/smoke_run1_failed/`.

The approved fix (option A, Checkpoint 2):

- `tost` is unchanged for SE > 0.
- At SE = 0 it uses the limit as SE → 0⁺: p = 0 strictly inside the bounds, 0.5 at a bound, 1 outside.
- A negative SE, or a non-finite D or SE, is an error.
- T6 was not changed.

Revision 4 also added:

- the fixed-input boundary tests TB1–TB9;
- a stop after T1–T12 if any of them fails;
- the post-SMOKE SE-calibration diagnostic (`SE_CALIBRATION.md`), which is not confirmatory;
- `run/cn.sh calibrate`;
- `!records/**/*.log` in `.gitignore`.

The design was frozen after Revision 4.

## Finalization (no change to the design)

- `cn_inspect.py` read `.npy` headers with the private `numpy.lib.format._read_array_header`, which numpy 2.5.5 does not have. It now uses the public `read_array_header_1_0` or `read_array_header_2_0` for the file's format version, and stops on any other version. The checks themselves (shape, dtype, labels) are unchanged.
- `SOURCE_ANALYSIS.md` quotes the official `gaussian_noise` function verbatim. Ruff 0.17.4 formats `python` code blocks in Markdown, and that rewrites the quotation (`.08` → `0.08`, `255.` → `255.0`). The block is now marked `text`, so the quotation stays exact and `ruff format --check .` passes.
- Hostname, user name, home directory and absolute paths were removed from the documents and from the failure record, and `cn_env.py` no longer records the hostname. Earlier commits (`e6b9487`, `7cbb04b`) still contain them, because Git history is not rewritten.

## Procedural deviations (details in `PREREGISTRATION.md`, sections 11 and 12)

- **Before the first push**, these were run without any data, synthetic or real, and were never used to choose the design:
  - arithmetic emulation of torchvision's round trip;
  - a script for the residual-clipping bounds;
  - `model_pmf`, `model_mean` and `CELLS` with uniform weights;
  - `estimate`, `tost` and `holm` on hand-worked examples.
- **Between the SMOKE failure and Revision 4:**
  - the download finished, and its md5 was checked and the files extracted;
  - one `cn_inspect.py` attempt failed at the header read;
  - the failure record was archived and its environment captured, after the run but from the unchanged `.venv`;
  - lint and byte-compilation were run.
- **In Revision 4:**
  - SMOKE now stops after T1–T12 on failure. Before, the mechanism table still ran.
  - The calibration script first checks that seed 20261219 reproduces T4/T5 exactly. This was not in the approved spec, and it only checks the generator.
- **At finalization:**
  - The failure record was sanitized (absolute paths, hostname), so its files are no longer byte-identical to the original logs. The checksums were updated.
- **After the analysis:**
  - An independent recomputation was added (`independent/recompute.py`, `results/independent.json`), and the README and the report now cite it. The pre-registration, the analysis code, the configuration and the original results are unchanged.
