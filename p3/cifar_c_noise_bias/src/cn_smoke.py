"""SMOKE and synthetic validation of cn_analyze.py. Synthetic data only: no CIFAR image is read.

usage: python -I src/cn_smoke.py     writes results/smoke.json and results/synthetic_mechanism.json

Run only after the pre-registration is pushed (PREREGISTRATION.md, section 7).

Synthetic originals are uniform random uint8 images (seed from config.json), 10000 of them, so
that the same N and the same severity indexing as the real data are exercised. Corrupted
versions are made with the formula of make_cifar_c.py, lines 133-134 and 458:
    np.uint8(np.clip(x / 255. + normal(scale=c), 0, 1) * 255)
and, as controls, with round-to-nearest instead of np.uint8, and with a known shift.

Checks (each must pass; any failure stops the analysis until it is understood):
  T1 truncation vs rounding of continuous values: means -0.5 and 0
  T2 signed subtraction: 3 - 200 is -197, not 59 (uint8 wrap-around)
  T3 the primary mask selects exactly original values 102..153, whatever the corrupted value
  T4 known negative bias: truncated synthetic data give D in [-0.6, -0.4] in every severity and
     the pre-registered rule says SUPPORTED
  T5 known zero bias: rounded synthetic data give every 95% interval inside [-0.1, 0.1] and the
     rule says NOT SUPPORTED
  T6 known shift of exactly -1 is measured as -1 and described as '95% CI entirely outside [-0.6, -0.4]'
  T7 severity indexing: the SD in the mask of block s matches sqrt((255 c_s)^2 + 1/12) within 1%,
     and only for its own c_s
  T8 the correspondence gate passes on correct data; fails, classified as arrangement
     suspected, when two images of one severity are swapped or the labels are shifted by one;
     and fails, with the image classified as nearest-neighbour ambiguity, when another
     original is a near-copy of the right one
  T9 method C, the censored likelihood (clipping modelled, every row of the model sums to 1),
     prefers truncation on truncated data and rounding on rounded data, at the nominal sigma
     and with sigma profiled, and the profiled sigma is within 1% of the true one
  T10 method A, the symmetric truncation-centred mask: on truncated data the observed mean is
     within 4 SE of -0.5 in every severity, and its model value under truncation is -0.5
  T11 method B, conditional expectation: on synthetic originals skewed towards dark values,
     the observed mean under the outcome mask 1..254 is within 4 SE of the model mean of the
     quantizer that made the data (truncated and rounded data both checked)
  T12 the model mean of the primary mask is -0.5 (truncation) and 0 (rounding) within 3e-4

Order (Revision 4): T1-T12, then results/smoke.json is written and the script stops (exit 1)
if any of them failed; then the fixed-input TOST boundary tests TB1-TB9 (src/cn_tost_test.py,
results/tost_boundary.json), stopping if any failed; then the mechanism table. T1-T12, their
seed and the order of random draws are unchanged from Revision 3.

synthetic_mechanism.json (MECHANISM VALIDATION / EXPLORATORY, synthetic, never CIFAR-10-C):
per severity, the mean difference before quantization, after truncation and after rounding,
with and without clipping, under the primary mask, the outcome mask and no mask.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cn_analyze as A  # noqa: E402
import cn_tost_test  # noqa: E402
from cn_common import CONFIG, RESULTS, SEVERITIES, SIGMA, N, severity_block  # noqa: E402

SEED = CONFIG["smoke_seed"]
RESULTS.mkdir(exist_ok=True)
checks = []


def check(name, ok, **detail):
    checks.append({"name": name, "passed": bool(ok), **detail})
    print(
        ("PASS " if ok else "FAIL ") + name,
        json.dumps(detail, default=float),
        flush=True,
    )


def corrupt(x, rng, quant):
    """Five severities stacked as make_cifar_c.py stacks them: severity outer, image inner."""
    out = np.empty((len(SEVERITIES) * len(x),) + x.shape[1:], dtype=np.uint8)
    for s in SEVERITIES:
        for a in range(0, len(x), 1000):
            xa = x[a : a + 1000] / 255.0
            v = np.clip(xa + rng.normal(size=xa.shape, scale=SIGMA[s]), 0, 1) * 255
            q = np.uint8(v) if quant == "trunc" else np.rint(v).astype(np.uint8)
            out[(s - 1) * N + a : (s - 1) * N + a + len(xa)] = q
    return out


def rows_for(x, c):
    rows = []
    for s in SEVERITIES:
        e = A.estimate(*A.image_sums(x, severity_block(c, s), A.mask_primary))
        rows.append({"severity": s, **e})
    return rows, A.verdict(rows)


def main():
    rng = np.random.default_rng(SEED)

    v = rng.uniform(0, 255, 2_000_000)
    t, r = float((np.floor(v) - v).mean()), float((np.rint(v) - v).mean())
    check("T1 truncation -0.5, rounding 0", abs(t + 0.5) < 0.002 and abs(r) < 0.002,
          trunc=t, round=r)  # fmt: skip

    o, c = np.array([[200]], np.uint8), np.array([[3]], np.uint8)
    d = int(A.delta(o, c)[0, 0])
    check("T2 signed subtraction", d == -197 and int((c - o)[0, 0]) == 59, delta=d)

    o = np.repeat(np.arange(256, dtype=np.uint8), 3).reshape(1, 16, 16, 3)
    sel = set()
    for cval in (0, 1, 128, 254, 255):
        m = A.mask_primary(o, np.full_like(o, cval))
        sel |= {int(k) for k in o[m]}
        if {int(k) for k in o[m]} != set(range(102, 154)):
            sel = None
            break
    check("T3 mask is original in [102, 153]", sel == set(range(102, 154)))

    x = rng.integers(0, 256, size=(N, 32, 32, 3), dtype=np.uint8)
    y = rng.integers(0, 10, size=N)
    labels = np.tile(y, len(SEVERITIES)).astype(np.uint8)
    ct = corrupt(x, rng, "trunc")
    cr = corrupt(x, rng, "round")

    rows, v_t = rows_for(x, ct)
    means = [r["mean"] for r in rows]
    check("T4 truncation detected", v_t == "SUPPORTED" and all(-0.6 < m < -0.4 for m in means),
          verdict=v_t, means=means, ci=[r["ci95"] for r in rows])  # fmt: skip

    rows, v_r = rows_for(x, cr)
    check("T5 zero bias detected", v_r == "NOT SUPPORTED"
          and all(r["description"].startswith("inside [-0.1") for r in rows),
          verdict=v_r, means=[r["mean"] for r in rows])  # fmt: skip

    shifted = x.copy()
    m = A.mask_primary(x, x)
    shifted[m] -= 1
    cs = np.concatenate([shifted] * len(SEVERITIES))
    rows, v_s = rows_for(x, cs)
    check("T6 known shift -1", v_s == "NOT SUPPORTED"
          and all(abs(r["mean"] + 1) < 1e-12 and "entirely outside" in r["description"]
                  for r in rows), means=[r["mean"] for r in rows])  # fmt: skip

    sds, own = {}, True
    for s in SEVERITIES:
        e = A.estimate(*A.image_sums(x, severity_block(ct, s), A.mask_primary))
        sds[s] = e["sd"]
        for s2 in SEVERITIES:
            exp = np.sqrt((255 * SIGMA[s2]) ** 2 + 1 / 12)
            close = abs(e["sd"] / exp - 1) < 0.01
            if close != (s == s2):
                own = False
    check("T7 severity indexing by SD", own, sd=sds)

    rec, ok = A.correspondence(x, y, ct, labels)
    bad = ct.copy()
    i, j = 2 * N + 10, 2 * N + 20
    bad[[i, j]] = bad[[j, i]]
    rec_b, ok_b = A.correspondence(x, y, bad, labels)
    rec_l, ok_l = A.correspondence(x, y, ct, np.roll(labels, 1))
    xg = x.copy()
    xg[20] = x[10]
    xg[20, 0, 0, 0] = (int(x[10, 0, 0, 0]) + 30) % 256  # near-copy, not pixel-identical
    amb = ct.copy()
    # corrupted 10 of severity 3 now equals original 20, a near-copy of original 10
    amb[2 * N + 10] = xg[20]
    rec_a, ok_a = A.correspondence(xg, y, amb, labels)
    s3b, s3a = rec_b["severity_3"], rec_a["severity_3"]
    check("T8 correspondence gate", ok and not ok_b and not ok_l and not ok_a
          and s3b["mismatch_arrangement_suspect"] == [10, 20]
          and rec_b["status"].startswith("FAILED: labels or arrangement")
          and rec_l["status"].startswith("FAILED: labels or arrangement")
          and 10 in s3a["mismatch_nn_ambiguity"]
          and 10 not in s3a["mismatch_arrangement_suspect"],
          passed_status=rec["status"], swapped=s3b, labels_shifted=rec_l["status"],
          ambiguity=s3a)  # fmt: skip

    s = 3
    et = A.exploratory(x, severity_block(ct, s), s)["likelihood_C"]
    er = A.exploratory(x, severity_block(cr, s), s)["likelihood_C"]
    pt = [et["profiled"][q]["sigma_factor"] for q in ("trunc", "round")]
    pr = [er["profiled"][q]["sigma_factor"] for q in ("trunc", "round")]
    check("T9 censored likelihood prefers the true quantizer",
          et["loglik_difference_per_value_nominal"] > 0 > er["loglik_difference_per_value_nominal"]
          and et["loglik_difference_per_value_profiled"] > 0
          > er["loglik_difference_per_value_profiled"]
          and abs(pt[0] - 1) <= 0.01 and abs(pr[1] - 1) <= 0.01,
          trunc=et, round=er)  # fmt: skip

    res, ok = {}, True
    for s in SEVERITIES:
        e = A.estimate(*A.image_sums(x, severity_block(ct, s), A.mask_symmetric))
        j = A.joint_counts(x, severity_block(ct, s))
        mt = A.model_mean(j.sum(1).astype(float), A.model_pmf(255 * SIGMA[s], "trunc"),
                          A.CELLS["symmetric_A"])  # fmt: skip
        res[s] = {"mean": e["mean"], "se": e["se"], "model_trunc": mt}
        ok = ok and abs(e["mean"] + 0.5) < 4 * e["se"] and abs(mt + 0.5) < 1e-9
    check("T10 method A centred on -0.5 under truncation", ok, per_severity=res)

    xd = np.clip(rng.normal(60, 50, size=x.shape), 0, 255).astype(np.uint8)
    res, ok = {}, True
    for quant, cc in (
        ("trunc", corrupt(xd, rng, "trunc")),
        ("round", corrupt(xd, rng, "round")),
    ):
        for s in SEVERITIES:
            cs = severity_block(cc, s)
            e = A.estimate(*A.image_sums(xd, cs, A.mask_outcome))
            n_o = A.joint_counts(xd, cs).sum(1).astype(float)
            sel = A.CELLS["outcome_1_254"]
            m = {q: A.model_mean(n_o, A.model_pmf(255 * SIGMA[s], q), sel)
                 for q in ("trunc", "round")}  # fmt: skip
            res[f"{quant}_{s}"] = {"observed": e["mean"], "se": e["se"], **m}
            ok = ok and abs(e["mean"] - m[quant]) < 4 * e["se"]
    check("T11 method B model matches the outcome mask", ok, per_case=res)

    res, ok = {}, True
    n_o = A.joint_counts(x, severity_block(ct, 1)).sum(1).astype(float)
    for s in SEVERITIES:
        m = {q: A.model_mean(n_o, A.model_pmf(255 * SIGMA[s], q), A.CELLS["primary"])
             for q in ("trunc", "round")}  # fmt: skip
        res[s] = m
        ok = ok and abs(m["trunc"] + 0.5) < 3e-4 and abs(m["round"]) < 3e-4
    check("T12 model mean of the primary mask", ok, per_severity=res)

    # Revision 4: stop at once if T1-T12 failed; then the TOST boundary tests; then the table.
    json.dump({"seed": SEED, "checks": checks}, open(RESULTS / "smoke.json", "w"),
              indent=1, default=float)  # fmt: skip
    failed = [c["name"] for c in checks if not c["passed"]]
    print("T1-T12 ALL PASSED" if not failed else f"FAILED: {failed}", flush=True)
    if failed:
        sys.exit(1)
    if any(not c["passed"] for c in cn_tost_test.main()):
        sys.exit(1)

    mech = {"label": "MECHANISM VALIDATION / EXPLORATORY: synthetic data, not CIFAR-10-C",
            "seed": SEED, "n_images": 2000, "per_severity": {},
            "note": "outcome-based masks (outcome, symmetric_A) select each quantizer on its own stored values; pre_quant columns use the truncated selection"}  # fmt: skip
    for oname, xs in (("uniform", x[:2000]), ("dark_skewed", xd[:2000])):
        mech["per_severity"][oname] = mechanism(rng, xs)
    json.dump(mech, open(RESULTS / "synthetic_mechanism.json", "w"), indent=1)
    print("MECHANISM TABLE WRITTEN", flush=True)


def mechanism(rng, xs):
    """Means of y - o before quantization, truncated and rounded, under each mask."""
    out = {}
    of = xs.astype(np.float64)
    masks = {"primary": A.mask_primary(xs, xs)}
    for s in SEVERITIES:
        e = rng.normal(size=xs.shape, scale=255 * SIGMA[s])
        pre = of + e
        clip = np.clip(pre, 0, 255)
        tr, ro = np.floor(clip), np.rint(clip)
        # outcome-based masks are applied to each quantizer's own stored values
        sel = {
            "primary": lambda y: masks["primary"],
            "outcome": lambda y: (y >= 1) & (y <= 254),
            "none": lambda y: np.ones(xs.shape, bool),
            "symmetric_A": lambda y: A.mask_symmetric(xs, y.astype(np.uint8)),
        }
        res = {}
        for mname, f in sel.items():
            mt, mr = f(tr), f(ro)
            res[mname] = {
                "share_truncated": float(mt.mean()),
                "pre_quant_no_clip": float((pre - of)[mt].mean()),
                "pre_quant_clipped": float((clip - of)[mt].mean()),
                "truncated": float((tr - of)[mt].mean()),
                "rounded": float((ro - of)[mr].mean()),
            }
        out[str(s)] = res
    return out


if __name__ == "__main__":
    main()
