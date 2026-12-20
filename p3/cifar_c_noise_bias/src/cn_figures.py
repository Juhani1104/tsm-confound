"""Figures from the result files (no number is typed in here).

usage: python -I src/cn_figures.py     docs/fig_noise_bias.png from results/primary.json and
                                       results/exploratory.json
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cn_common import CONFIG, DOCS, HERE, RESULTS, SEVERITIES  # noqa: E402


def main():
    prim = json.load(open(RESULTS / "primary.json"))
    expl = json.load(open(RESULTS / "exploratory.json"))["per_severity"]
    rows = prim["rows"]
    sev = [r["severity"] for r in rows]
    m = np.array([r["mean"] for r in rows])
    lo = m - np.array([r["ci95"][0] for r in rows])
    hi = np.array([r["ci95"][1] for r in rows]) - m

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    a = ax[0]
    a.axhspan(*CONFIG["equivalence_bounds"], color="0.9", label="pre-registered bounds")
    a.axhline(-0.5, color="C3", ls="--", lw=1, label="-0.5 (truncation)")
    a.axhline(0, color="0.3", ls=":", lw=1, label="0 (rounding)")
    a.errorbar(sev, m, yerr=[lo, hi], fmt="o", color="C0", capsize=4,
               label=f"primary: original in [{CONFIG['mask_original_lo']}, "
               f"{CONFIG['mask_original_hi']}], 95% CI")  # fmt: skip
    allpix = [expl[str(s)]["outcome_mask"]["mean"] for s in SEVERITIES]
    a.plot(sev, allpix, "x", color="C1", label="exploratory: outcome mask 1..254")
    a.set_xticks(sev)
    a.set_xlabel("CIFAR-10-C Gaussian noise severity")
    a.set_ylabel("mean signed difference, corrupted - original (levels)")
    a.set_title(f"Primary metric ({prim['verdict'].lower()})")
    a.legend(fontsize=7, loc="best")

    a = ax[1]
    for s in SEVERITIES:
        curve = np.array([np.nan if v is None else v
                          for v in expl[str(s)]["mean_by_original_value"]])  # fmt: skip
        a.plot(np.arange(256), curve, lw=0.8, label=f"severity {s}")
    a.axvspan(CONFIG["mask_original_lo"], CONFIG["mask_original_hi"], color="0.9")
    a.axhline(-0.5, color="C3", ls="--", lw=1)
    a.axhline(0, color="0.3", ls=":", lw=1)
    a.set_xlabel("original value")
    a.set_ylabel("mean signed difference (levels)")
    a.set_title("Exploratory: by original value (shaded: primary mask)")
    a.legend(fontsize=7)
    fig.tight_layout()
    DOCS.mkdir(exist_ok=True)
    fig.savefig(DOCS / "fig_noise_bias.png", dpi=150)
    print("wrote", (DOCS / "fig_noise_bias.png").relative_to(HERE))


if __name__ == "__main__":
    main()
