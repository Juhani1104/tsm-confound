"""Fixed-input boundary tests of cn_analyze.tost (Revision 4). No data, no random numbers.

usage: python -I src/cn_tost_test.py     writes results/tost_boundary.json
       (also run by src/cn_smoke.py after T12 and before the mechanism table)

Added after the first SMOKE run stopped in T6 with SE = 0 (records/smoke_run1_failed/).
Bounds are the pre-registered [-0.6, -0.4] from config.json. Every case must pass:
  TB1 SE = 0, D strictly inside the bounds: p = 0 (both one-sided limits 0)
  TB2 SE = 0, D equal to the lower bound -0.6: p = 0.5 (p_lo 0.5, p_hi 0)
  TB3 SE = 0, D equal to the upper bound -0.4: p = 0.5 (p_lo 0, p_hi 0.5)
  TB4 SE = 0, D below the bounds: p = 1
  TB5 SE = 0, D above the bounds: p = 1
  TB6 invalid input (negative SE; NaN or infinite D or SE) raises ValueError
  TB7 SE > 0 is unchanged: equal to the Revision 3 formula, and 1 - Phi(2) at D = -0.5, SE = 0.05
  TB8 the SE = 0 values are the limits: tost(D, 1e-12) gives the same p for TB1-TB5
  TB9 verdict() with SE = 0 rows: five means of -1 give NOT SUPPORTED and '95% CI entirely
      outside [-0.6, -0.4]'; five means of -0.5 give SUPPORTED
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cn_analyze as A  # noqa: E402
from cn_common import RESULTS  # noqa: E402

LO, HI = A.EQ_LO, A.EQ_HI


def _same(a, b):
    return all(x == y for x, y in zip(a, b))


def _raises(d, se):
    try:
        A.tost(d, se)
    except ValueError:
        return True
    return False


def run(check):
    """Run TB1-TB9 through check(name, ok, **detail)."""
    zero = {
        "TB1 SE=0 inside": [(-0.5, (0.0, 0.0, 0.0)), (-0.59, (0.0, 0.0, 0.0)),
                            (-0.41, (0.0, 0.0, 0.0))],
        "TB2 SE=0 at lower bound": [(LO, (0.5, 0.5, 0.0))],
        "TB3 SE=0 at upper bound": [(HI, (0.5, 0.0, 0.5))],
        "TB4 SE=0 below": [(-0.7, (1.0, 1.0, 0.0)), (-1.0, (1.0, 1.0, 0.0))],
        "TB5 SE=0 above": [(-0.3, (1.0, 0.0, 1.0)), (0.0, (1.0, 0.0, 1.0))],
    }  # fmt: skip
    for name, cases in zero.items():
        got = [(d, A.tost(d, 0.0)) for d, _ in cases]
        check(name, all(_same(g, want) for (_, g), (_, want) in zip(got, cases)),
              cases=[{"d": d, "expected": w, "got": g[1]} for (d, w), g in zip(cases, got)])  # fmt: skip

    bad = [(-0.5, -1e-9), (-0.5, -1.0), (math.nan, 0.01), (math.inf, 0.01),
           (-math.inf, 0.01), (-0.5, math.nan), (-0.5, math.inf), (math.nan, 0.0)]  # fmt: skip
    res = [_raises(d, se) for d, se in bad]
    check("TB6 invalid input raises ValueError", all(res),
          cases=[{"d": repr(d), "se": repr(se), "raised": r} for (d, se), r in zip(bad, res)])  # fmt: skip

    pos = [
        (-0.5, 0.05),
        (-0.55, 0.01),
        (-0.61, 0.004),
        (-0.39, 0.02),
        (0.0, 0.3),
        (-1.0, 1e-6),
    ]
    ok, out = True, []
    for d, se in pos:
        ref_lo = 1 - A.norm_cdf((d - LO) / se)
        ref_hi = A.norm_cdf((d - HI) / se)
        got = A.tost(d, se)
        ok = ok and _same(got, (max(ref_lo, ref_hi), ref_lo, ref_hi))
        out.append({"d": d, "se": se, "got": got})
    hand = A.tost(-0.5, 0.05)[0]
    ok = ok and abs(hand - 0.022750131948179) < 1e-12
    check("TB7 SE>0 unchanged", ok, cases=out, p_at_minus05_se005=hand)

    ok, out = True, []
    for cases in zero.values():
        for d, want in cases:
            lim = A.tost(d, 1e-12)
            ok = ok and all(abs(a - b) < 1e-9 for a, b in zip(lim, want))
            out.append({"d": d, "tost_se_1e-12": lim})
    check("TB8 SE=0 values are the limits", ok, cases=out)

    rows_m1 = [{"mean": -1.0, "se": 0.0, "ci95": [-1.0, -1.0]} for _ in range(5)]
    rows_h = [{"mean": -0.5, "se": 0.0, "ci95": [-0.5, -0.5]} for _ in range(5)]
    v1, vh = A.verdict(rows_m1), A.verdict(rows_h)
    check("TB9 verdict with SE=0 rows",
          v1 == "NOT SUPPORTED" and vh == "SUPPORTED"
          and all(r["description"] == "95% CI entirely outside [-0.6, -0.4]" for r in rows_m1)
          and all(r["description"] == "within [-0.6, -0.4]" for r in rows_h),
          minus1=v1, minus05=vh, p_holm_minus1=[r["p_holm"] for r in rows_m1],
          p_holm_minus05=[r["p_holm"] for r in rows_h])  # fmt: skip


def main():
    checks = []

    def check(name, ok, **detail):
        checks.append({"name": name, "passed": bool(ok), **detail})
        print(
            ("PASS " if ok else "FAIL ") + name,
            json.dumps(detail, default=str),
            flush=True,
        )

    run(check)
    RESULTS.mkdir(exist_ok=True)
    json.dump({"bounds": [LO, HI], "checks": checks}, open(RESULTS / "tost_boundary.json", "w"),
              indent=1, default=str)  # fmt: skip
    failed = [c["name"] for c in checks if not c["passed"]]
    print(
        "TOST BOUNDARY ALL PASSED" if not failed else f"TOST BOUNDARY FAILED: {failed}"
    )
    return checks


if __name__ == "__main__":
    sys.exit(1 if any(not c["passed"] for c in main()) else 0)
