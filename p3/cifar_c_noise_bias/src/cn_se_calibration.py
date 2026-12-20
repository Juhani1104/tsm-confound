"""POST-SMOKE DIAGNOSTIC (Revision 4): calibration of the image-clustered SE on synthetic data.

NOT part of the pre-registered confirmatory analysis. It was proposed after the first SMOKE
run (records/smoke_run1_failed/) and approved at Checkpoint 2. Specification: SE_CALIBRATION.md.
It never reads CIFAR-10 or CIFAR-10-C, has no pass/fail threshold, and does not change the SE,
the metric, the mask, the bounds, the test or the verdict rule, whatever it shows.

usage: python -I src/cn_se_calibration.py [workers]
       writes results/se_calibration.json and results/se_calibration_draws.csv

For each seed 0..199, the T4/T5 generator of src/cn_smoke.py is used unchanged:
    rng = default_rng(seed); x = 10000 uniform uint8 images; y = labels (drawn, unused);
    truncated = corrupt(x, rng, 'trunc'); rounded = corrupt(x, rng, 'round')
and D_s and its own SE are computed with cn_analyze.estimate under the primary mask, for each
of the 10 conditions (2 quantizers x 5 severities).

Theoretical expectation: the mask depends on x only, so given x the count is fixed and
E[D_s | x] = model_mean(n_o(x), model_pmf(255 c_s, q), CELLS['primary']): the censored
Gaussian model of cn_analyze (clipping at 0 and 255 included exactly, floor or round),
weighted by the seed's own counts of each original value 102..153. The nominal values -0.5 and
0 are reported beside it, with the difference (the clipping correction).

Per condition: empirical mean of D, mean of the expectation, empirical SD of D (ddof 1), RMS
of the estimated SE, the ratio empirical SD / RMS SE, mean and SD of z = (D - E) / SE, and the
share of seeds whose 95% interval D +- 1.96 SE contains E, each with an approximate Monte Carlo
uncertainty. Sharing: within a seed, the 10 conditions use the same originals x and separate,
consecutive noise draws from one generator; seeds use separate generators. The correlation
matrix of z across seeds is reported. No pooled chi-square over conditions is computed.

Identity check (before the 200 seeds): seed 20261219 with the T1 draws consumed first must give
exactly the T4 and T5 means and SEs of results/smoke.json; otherwise the script stops.
"""

import csv
import json
import math
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cn_analyze as A  # noqa: E402
from cn_common import RESULTS, SEVERITIES, SIGMA, N, severity_block  # noqa: E402
from cn_smoke import SEED, corrupt  # noqa: E402

SEEDS = list(range(200))
QUANTS = ("trunc", "round")
NOMINAL = {"trunc": -0.5, "round": 0.0}
COND = [(q, s) for q in QUANTS for s in SEVERITIES]
PMF = {(q, s): A.model_pmf(255 * SIGMA[s], q) for q, s in COND}


def generate(rng):
    """The T4/T5 data of cn_smoke.main, in the same order of draws."""
    x = rng.integers(0, 256, size=(N, 32, 32, 3), dtype=np.uint8)
    rng.integers(
        0, 10, size=N
    )  # labels, drawn as in cn_smoke so the stream is the same
    return x, {"trunc": corrupt(x, rng, "trunc"), "round": corrupt(x, rng, "round")}


def measure(x, c):
    n_o = np.bincount(x.ravel(), minlength=256).astype(np.float64)
    out = []
    for q, s in COND:
        e = A.estimate(*A.image_sums(x, severity_block(c[q], s), A.mask_primary))
        theory = A.model_mean(n_o, PMF[(q, s)], A.CELLS["primary"])
        out.append((e["mean"], e["se"], theory, e["n_values"]))
    return out


def one_seed(seed):
    x, c = generate(np.random.default_rng(seed))
    return seed, measure(x, c)


def identity_check():
    rng = np.random.default_rng(SEED)
    rng.uniform(0, 255, 2_000_000)  # T1
    x, c = generate(rng)
    got = measure(x, c)
    smoke = {
        ch["name"][:2]: ch for ch in json.load(open(RESULTS / "smoke.json"))["checks"]
    }
    want = smoke["T4"]["means"] + smoke["T5"]["means"]
    ok = all(g[0] == w for g, w in zip(got, want))
    z = [(d - t) / se for d, se, t, _ in got]
    return ok, {
        "seed": SEED,
        "matches_smoke_T4_T5_means_exactly": ok,
        "per_condition": [
            {
                "quant": q,
                "severity": s,
                "mean": g[0],
                "se": g[1],
                "expectation": g[2],
                "z": zz,
            }
            for (q, s), g, zz in zip(COND, got, z)
        ],
        "note": "each condition with its own SE and its own exact expectation",
    }


def summarize(draws):
    """draws: (seeds, conditions, 4) array of D, SE, E, n."""
    n_seeds = draws.shape[0]
    d, se, th = draws[..., 0], draws[..., 1], draws[..., 2]
    z = (d - th) / se
    cover = np.abs(d - th) <= A.Z95 * se
    rows = []
    for k, (q, s) in enumerate(COND):
        sd = float(d[:, k].std(ddof=1))
        rms = float(np.sqrt((se[:, k] ** 2).mean()))
        ratio = sd / rms
        rel = 1.96 / math.sqrt(2 * (n_seeds - 1))  # normal approximation for an SD
        cov = float(cover[:, k].mean())
        rows.append({
            "quant": q,
            "severity": s,
            "sigma_levels": 255 * SIGMA[s],
            "nominal_expectation": NOMINAL[q],
            "expectation_mean": float(th[:, k].mean()),
            "expectation_min": float(th[:, k].min()),
            "expectation_max": float(th[:, k].max()),
            "clipping_correction_mean": float(th[:, k].mean()) - NOMINAL[q],
            "empirical_mean": float(d[:, k].mean()),
            "empirical_mean_minus_expectation": float((d[:, k] - th[:, k]).mean()),
            "mc_se_of_that_difference": float((d[:, k] - th[:, k]).std(ddof=1) / math.sqrt(n_seeds)),
            "empirical_sd": sd,
            "rms_estimated_se": rms,
            "sd_over_rms_se": ratio,
            "sd_over_rms_se_approx_95": [ratio * (1 - rel), ratio * (1 + rel)],
            "z_mean": float(z[:, k].mean()),
            "z_mean_mc_se": float(z[:, k].std(ddof=1) / math.sqrt(n_seeds)),
            "z_sd": float(z[:, k].std(ddof=1)),
            "coverage_95": cov,
            "coverage_mc_se": math.sqrt(cov * (1 - cov) / n_seeds),
            "n_values_mean": float(draws[:, k, 3].mean()),
        })  # fmt: skip
    corr = np.corrcoef(z.T)
    off = corr[~np.eye(len(COND), dtype=bool)]
    return rows, {
        "conditions": [f"{q}_s{s}" for q, s in COND],
        "z_correlation": corr.round(4).tolist(),
        "max_abs_off_diagonal": float(np.abs(off).max()),
        "approx_se_of_a_zero_correlation": 1 / math.sqrt(n_seeds - 1),
    }


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t0 = time.time()
    ok, ident = identity_check()
    print("IDENTITY CHECK", "PASS" if ok else "FAIL", json.dumps(ident), flush=True)
    if not ok:
        sys.exit(1)
    res = {}
    with get_context("fork").Pool(workers) as pool:
        for seed, out in pool.imap_unordered(one_seed, SEEDS):
            res[seed] = out
            if len(res) % 20 == 0:
                print(f"{len(res)} seeds, {time.time() - t0:.0f} s", flush=True)
    draws = np.array([res[k] for k in SEEDS], dtype=np.float64)
    rows, corr = summarize(draws)
    with open(RESULTS / "se_calibration_draws.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["seed", "quant", "severity", "mean", "se", "expectation", "n_values"]
        )
        for i, seed in enumerate(SEEDS):
            for k, (q, s) in enumerate(COND):
                w.writerow([seed, q, s, *(repr(float(v)) for v in draws[i, k, :3]),
                            int(draws[i, k, 3])])  # fmt: skip
    out = {
        "label": "POST-SMOKE DIAGNOSTIC: SE calibration on synthetic data; not confirmatory, "
        "not CIFAR-10-C, no pass/fail threshold",
        "seeds": [SEEDS[0], SEEDS[-1]],
        "n_seeds": len(SEEDS),
        "workers": workers,
        "generator": "cn_smoke.generate order: x uniform uint8 (10000, 32, 32, 3), labels, "
        "truncated (5 severities), rounded (5 severities); numpy default_rng(seed)",
        "expectation": "model_mean(n_o(x), model_pmf(255 c_s, q), CELLS['primary']): censored "
        "Gaussian, clipping at 0 and 255 exact, weighted by the seed's original-value counts",
        "sharing": "within a seed the 10 conditions share the originals x and use separate, "
        "consecutive noise draws of one generator; seeds use separate generators. "
        "No pooled chi-square is computed.",
        "identity_check": ident,
        "per_condition": rows,
        "dependence": corr,
        "wall_seconds": time.time() - t0,
    }
    json.dump(out, open(RESULTS / "se_calibration.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("per_condition", "dependence")}, indent=1))
    print(f"SE CALIBRATION DONE in {out['wall_seconds']:.0f} s")


if __name__ == "__main__":
    main()
