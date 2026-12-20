"""Recompute work A from the official files, following INDEPENDENT_SPEC.md only.

usage: python -I independent/recompute.py gaussian_noise.npy labels.npy cifar-10-binary.tar.gz

Imports nothing from src/. Writes results/independent.json, then compares it with
results/primary.json, results/correspondence.json and results/joint_counts.csv.gz by the
criteria of section 8, and exits with an error if anything disagrees.

Two differences from section 1 of the spec:
- The two .npy files were read from Zenodo's CIFAR-10-C.tar by byte range, so the md5 of the
  whole archive was not checked again. Their sha256 must equal those of the original run,
  whose archive passed the md5 check.
- The original images come from the binary release of CIFAR-10 (its published md5 is
  checked), so that no pickle is loaded.
"""

import csv
import gzip
import hashlib
import io
import json
import math
import sys
import tarfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
RESULTS = HERE / "results"
SHA256 = {
    "gaussian_noise.npy": "269c7f8f1b896cb96cf194814171d0cfc6d73a1546cd718ba629756a906ecaf1",
    "labels.npy": "e6d972b1238665d8ef54aae5affe8e292dda1eb88a6840bf0f5988cdb649da7b",
}
CIFAR10_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"  # cifar-10-binary.tar.gz
G = 10000
SIGMA = [255 * c for c in (0.04, 0.06, 0.08, 0.09, 0.10)]
LO, HI, Z = -0.6, -0.4, 1.959963984540054


def phi(z):
    return 0.5 * math.erfc(-z / math.sqrt(2))


def summary(d, mask):
    """Count-weighted mean with the image-clustered SE (section 4)."""
    n_i = mask.sum(1)
    s_i = np.where(mask, d, 0).sum(1)
    n, total = int(n_i.sum()), int(s_i.sum())
    mean = total / n
    r = s_i - mean * n_i
    return {
        "included": n,
        "sum": total,
        "mean": mean,
        "se": math.sqrt(G / (G - 1) * float((r**2).sum())) / n,
        "sd": math.sqrt(int(np.where(mask, d * d, 0).sum()) / n - mean**2),
        "mean_abs": int(np.where(mask, abs(d), 0).sum()) / n,
    }


def features(a):
    return a.reshape(G, 8, 4, 8, 4, 3).astype(np.float64).mean((2, 4)).reshape(G, 192)


def gate(x, c, sigma):
    """Nearest original in 8x8x3 block means, and the own-pair distance (section 3)."""
    fx, fc = features(x), features(c)
    near = np.empty(G, int)
    for a in range(0, G, 500):
        q = fc[a : a + 500]
        near[a : a + 500] = ((fx**2).sum(1) - 2 * q @ fx.T).argmin(1)
    own = ((fc - fx) ** 2).sum(1)
    bad = [i for i in np.flatnonzero(near != np.arange(G)) if (x[near[i]] != x[i]).any()]  # fmt: skip
    limit = 1.5 * 192 * ((sigma**2 + 1 / 12) / 16 + 1)
    return {
        "nearest_is_own": int((near == np.arange(G)).sum()),
        "mismatches": len(bad),
        "own_above_T": int((own > limit).sum()),
        "own_median": float(np.median(own)),
        "own_max": float(own.max()),
    }


def compute(noise_file, label_file, cifar10):
    raw = [Path(f).read_bytes() for f in (noise_file, label_file)]
    for b, (name, expected) in zip(raw, SHA256.items(), strict=True):
        assert hashlib.sha256(b).hexdigest() == expected, f"sha256 differs: {name}"
    noisy, labels = (np.load(io.BytesIO(b), allow_pickle=False) for b in raw)
    archive = Path(cifar10).read_bytes()
    assert hashlib.md5(archive).hexdigest() == CIFAR10_MD5, "md5 differs: CIFAR-10"
    assert noisy.shape == (50000, 32, 32, 3) and noisy.dtype == np.uint8
    assert labels.shape == (50000,)
    with tarfile.open(fileobj=io.BytesIO(archive)) as t:
        b = t.extractfile("cifar-10-batches-bin/test_batch.bin").read()
    b = np.frombuffer(b, np.uint8).reshape(G, 3073)
    y, x = b[:, 0], b[:, 1:].reshape(G, 3, 32, 32).transpose(0, 2, 3, 1)

    # The gate comes first. Nothing else is computed if it fails.
    gates = []
    for s in range(5):
        block = slice(s * G, (s + 1) * G)
        g = {"severity": s + 1, "labels_equal": bool((labels[block] == y).all())}
        gates.append(g | gate(x, noisy[block], SIGMA[s]))
    out = {"gate": gates, "sha256": SHA256, "cifar10_binary_md5": CIFAR10_MD5}
    if not all(g["labels_equal"] and g["mismatches"] == 0 for g in gates):
        sys.exit(f"the gate fails: {gates}")

    o = x.reshape(G, -1).astype(np.int64)
    mask, everything = (o >= 102) & (o <= 153), np.ones(o.shape, bool)
    rows, joint = [], []
    for s in range(5):
        c = noisy[s * G : (s + 1) * G].reshape(G, -1).astype(np.int64)
        r = {"severity": s + 1, "images": G, "channel_values": c.size}
        r |= summary(c - o, mask)
        assert r["se"] > 0 and math.isfinite(r["mean"])
        r["excluded_share"] = 1 - r["included"] / c.size
        r["ci95"] = [r["mean"] - Z * r["se"], r["mean"] + Z * r["se"]]
        # 1 - phi(z) is written as phi(-z), which does not lose digits
        r["p_tost"] = max(phi(-(r["mean"] - LO) / r["se"]), phi((r["mean"] - HI) / r["se"]))  # fmt: skip
        r["all_pixels"] = summary(c - o, everything)
        rows.append(r)
        joint.append(np.bincount((o * 256 + c).ravel(), minlength=65536))
    running = 0.0
    for k, r in enumerate(sorted(rows, key=lambda r: r["p_tost"])):
        running = max(running, min(1.0, (5 - k) * r["p_tost"]))
        r["p_holm"], r["within_bounds"] = running, running <= 0.05
    ok = all(r["within_bounds"] for r in rows)
    out |= {"rows": rows, "verdict": "SUPPORTED" if ok else "NOT SUPPORTED"}
    return out, np.stack(joint).reshape(5, 256, 256)


def compare(mine, joint):
    """Section 8: counts, verdict and joint table exact; the rest to 1e-9."""
    ref = json.load(open(RESULTS / "primary.json"))
    bad, worst, worst_p = [], 0.0, 0.0
    if ref["verdict"] != mine["verdict"]:
        bad.append("verdict")
    for a, b in zip(mine["rows"], ref["rows"], strict=True):
        s = a["severity"]
        for k in ("severity", "images", "channel_values", "included", "within_bounds"):
            if a[k] != b[k]:
                bad.append(f"{k} {s}")
        pairs = [(a[k], b[k]) for k in ("mean", "se", "sd", "mean_abs", "excluded_share")]  # fmt: skip
        pairs += list(zip(a["ci95"], b["ci95"], strict=True))
        worst = max([worst] + [abs(p - q) for p, q in pairs])
        for k in ("p_tost", "p_holm"):
            if b[k] > 1e-300:
                worst_p = max(worst_p, abs(a[k] / b[k] - 1))
    gate_ref = json.load(open(RESULTS / "correspondence.json"))
    for g in mine["gate"]:
        b = gate_ref[f"severity_{g['severity']}"]
        if (g["nearest_is_own"], g["own_above_T"]) != (b["nearest_is_same_index"], b["own_pair_above_threshold"]):  # fmt: skip
            bad.append(f"gate {g['severity']}")
        worst = max(worst, abs(g["own_max"] - b["own_pair_distance_max"]))
    with gzip.open(RESULTS / "joint_counts.csv.gz", "rt") as f:
        table = np.zeros_like(joint)
        for r in csv.DictReader(f):
            table[int(r["severity"]) - 1, int(r["original"]), int(r["corrupted"])] = int(r["count"])  # fmt: skip
    if not np.array_equal(table, joint):
        bad.append("joint counts")
    if worst > 1e-9:
        bad.append("values")
    if worst_p > 1e-9:
        bad.append("p-values")
    return {
        "agrees": not bad,
        "disagreements": bad,
        "largest_absolute_difference": worst,
        "largest_relative_difference_p": worst_p,
        "joint_counts_equal": "joint counts" not in bad,
    }


if __name__ == "__main__":
    result, table = compute(*sys.argv[1:4])
    result["comparison"] = compare(result, table)
    json.dump(result, open(RESULTS / "independent.json", "w"), indent=1)
    print(json.dumps(result["comparison"], indent=1))
    sys.exit(not result["comparison"]["agrees"])
