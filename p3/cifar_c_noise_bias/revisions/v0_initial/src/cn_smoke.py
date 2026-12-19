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
  T6 known shift of exactly -1 is measured as -1 and described as 'a bias of another size'
  T7 severity indexing: the SD in the mask of block s matches sqrt((255 c_s)^2 + 1/12) within 1%,
     and only for its own c_s
  T8 the correspondence gate passes on correct data and fails when two images of one severity
     are swapped or when the labels are shifted by one
  T9 the log-likelihood comparison prefers truncation on truncated data and rounding on rounded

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
          and all(abs(r["mean"] + 1) < 1e-12 and "another size" in r["description"]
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
    check("T8 correspondence gate", ok and not ok_b and not ok_l
          and rec_b["severity_3"]["mismatch_other"] == [10, 20],
          swapped=rec_b["severity_3"]["mismatch_other"])  # fmt: skip

    s = 3
    lt = A.exploratory(x, severity_block(ct, s), s)["loglik_difference_per_value"]
    lr = A.exploratory(x, severity_block(cr, s), s)["loglik_difference_per_value"]
    check("T9 likelihood prefers the true quantizer", lt > 0 > lr, trunc=lt, round=lr)

    mech = {"label": "MECHANISM VALIDATION / EXPLORATORY: synthetic data, not CIFAR-10-C",
            "seed": SEED, "n_images": 2000, "per_severity": {}}  # fmt: skip
    xs = x[:2000]
    of = xs.astype(np.float64)
    masks = {"primary": A.mask_primary(xs, xs)}
    for s in SEVERITIES:
        e = rng.normal(size=xs.shape, scale=255 * SIGMA[s])
        pre = of + e
        clip = np.clip(pre, 0, 255)
        tr, ro = np.floor(clip), np.rint(clip)
        oc = {"outcome": (tr >= 1) & (tr <= 254), "none": np.ones(xs.shape, bool)}
        res = {}
        for mname, mk in {**masks, **oc}.items():
            res[mname] = {
                "share": float(mk.mean()),
                "pre_quant_no_clip": float((pre - of)[mk].mean()),
                "pre_quant_clipped": float((clip - of)[mk].mean()),
                "truncated": float((tr - of)[mk].mean()),
                "rounded": float((ro - of)[mk].mean()),
            }
        mech["per_severity"][str(s)] = res
    json.dump(mech, open(RESULTS / "synthetic_mechanism.json", "w"), indent=1)

    json.dump({"seed": SEED, "checks": checks}, open(RESULTS / "smoke.json", "w"),
              indent=1, default=float)  # fmt: skip
    failed = [c["name"] for c in checks if not c["passed"]]
    print("ALL PASSED" if not failed else f"FAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
