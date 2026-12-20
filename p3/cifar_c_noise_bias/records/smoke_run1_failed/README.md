# First SMOKE run (failed at T6), kept with its content unchanged (sanitized)

This directory is a permanent record. It must not be deleted. Later runs write elsewhere.

**Sanitized at finalization.** The absolute project path in the traceback was replaced by the path relative to the repository root (`p3/cifar_c_noise_bias/...`). The hostname was removed from `env.json`. File names, line numbers, error types, timings and every result are unchanged. `stderr_traceback_and_time.txt` and `env.json` are therefore **no longer byte-identical** to the original logs, and `SHA256SUMS` holds the checksums of the sanitized files. `stdout.log` contained no identifying information and is still byte-identical to the original. The unsanitized versions are in Git history at commit `7cbb04b`.

| | |
|---|---|
| Code | commit `e6b9487a1574ad8e8c9b25c132a6c9cd7a9b1d3a` (Revision 3, the pushed pre-registration), branch `p3-blur-train` |
| Host | the lab machine (AMD Ryzen 7 7700, 16 threads), CPU only |
| Command | `/usr/bin/time -v .venv/bin/python -I src/cn_smoke.py > results/smoke.log 2> results/smoke_time.txt`, from `p3/cifar_c_noise_bias/` |
| Time | 2026-12-19, started about 22:07:42 +0800, ended 22:07:47 +0800 (14:07 UTC) |
| Wall clock | 5.13 s; peak resident memory 701,244 KiB; exit status 1 |
| Data | synthetic only, seed 20261219; no CIFAR-10 or CIFAR-10-C pixel was read |

Files:

- `stdout.log` is a byte-for-byte copy of `results/smoke.log`: the PASS lines of T1–T5.
- `stderr_traceback_and_time.txt` holds the traceback and the `/usr/bin/time -v` output from `results/smoke_time.txt`, sanitized as described above.
- `SHA256SUMS` holds the checksums of the three files as committed after sanitization.
- `env.json` is the environment. It was captured on 2026-12-20, after the run, from the same `.venv`, which had not changed since 2026-12-19 21:01:22 +0800, before the run. It matches `requirements-lock.txt`. The hostname was removed at finalization.

The unsanitized originals are not committed. They stay in the local `results/` folder.

## What happened

T1–T5 passed. The script stopped in T6 (a known shift of exactly −1) with `ZeroDivisionError: float division by zero` in `cn_analyze.tost`. Every masked value is shifted by exactly −1, so every residual `r_i = S_i − D·n_i` is 0 and the SE is exactly 0. `tost` divided by it. T7–T12 and the mechanism table did not run. `results/smoke.json` and `results/synthetic_mechanism.json` were not written.

| Check | Result | Detail (from `stdout.log`) |
|---|---|---|
| T1 | PASS | truncation −0.500275, rounding +0.000133 |
| T2 | PASS | delta −197 |
| T3 | PASS | |
| T4 | PASS | SUPPORTED; means −0.50220, −0.51547, −0.50217, −0.51364, −0.49319 |
| T5 | PASS | NOT SUPPORTED; means +0.01106, +0.00043, +0.00401, +0.01191, +0.02300 |
| T6 | ERROR | `ZeroDivisionError` in `tost`, SE = 0 |
| T7–T12 | not run | |

The research team approved the fix as option A: the zero-SE limit in `tost`, with T6 unchanged. That fix is Revision 4 (`PREREGISTRATION.md`, section 12).
