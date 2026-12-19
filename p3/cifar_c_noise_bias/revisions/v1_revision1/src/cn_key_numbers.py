"""Key numbers of work A, read from the result files, for a later verify/key_numbers.py.

usage: python -I src/cn_key_numbers.py     prints the numbers as JSON

Interface for integration: key_numbers() -> dict[str, float | int | str], flat, with stable
names prefixed 'p3a_'. Nothing is computed from the data here; every value is read from
results/primary.json and results/correspondence.json, which cn_analyze.py writes.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cn_common import RESULTS  # noqa: E402


def key_numbers():
    prim = json.load(open(RESULTS / "primary.json"))
    corr = json.load(open(RESULTS / "correspondence.json"))
    out = {
        "p3a_preregistration_commit": prim["preregistration_commit"],
        "p3a_verdict": prim["verdict"],
        "p3a_correspondence_passed": corr["passed"],
    }
    for r in prim["rows"]:
        s = r["severity"]
        out[f"p3a_s{s}_mean"] = r["mean"]
        out[f"p3a_s{s}_ci95_lo"] = r["ci95"][0]
        out[f"p3a_s{s}_ci95_hi"] = r["ci95"][1]
        out[f"p3a_s{s}_included"] = r["included"]
        out[f"p3a_s{s}_excluded_share"] = r["excluded_share"]
        out[f"p3a_s{s}_p_holm"] = r["p_holm"]
    return out


if __name__ == "__main__":
    print(json.dumps(key_numbers(), indent=1))
