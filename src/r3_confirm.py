"""R3 confirmation on the 240 reserved FMA tracks (experiments/20-r3-confirmation.md).

usage: python -I src/r3_confirm.py embed SET     embeddings -> results/r3_confirm_SET.npz (GPU)
       python -I src/r3_confirm.py score SET     all registered contrasts (CPU)
       python -I src/r3_confirm.py check         are all registered files on origin/main?

SET is stage1 (160 tracks already used, for planning), old400 (the original matrix test
set, score only) or holdout (the 240 reserved tracks). 'embed holdout' refuses to run
unless every file in REGISTERED is identical on origin/main.
"""

import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import INDEX, RESULTS, ROOT  # noqa: E402

warnings.filterwarnings(
    "ignore", message=".*'C' was deprecated.*", category=FutureWarning
)
MODELS = ("ast", "panns")
ARMS = ("none", "librosa", "torchaudio")
TOOLS = ("librosa", "torchaudio", "resample", "signalsmith")
DIRS = (("200up", 200), ("200down", -200))
FLOOR, DRAWS, SEED = 1e-4, 20000, 20261220
REGISTERED = (
    "experiments/18-r1-r3-holdout.md",
    "experiments/20-r3-confirmation.md",
    "index/fma_r3_holdout.json",
    "index/fma_r3_stage1.json",
    "index/maestro_direct_render.json",
    "index/maestro_holdout.json",
    "run/20_confirm.sh",
    "src/analyze_stage1.py",
    "src/r1_direct_render.py",
    "src/r2_independent_timing.py",
    "src/r3_confirm.py",
    "src/r3_fma_holdout.py",
    "src/rb_mechanism.py",
    "src/transforms.py",
)


def manifest(which):
    stage1 = json.loads((INDEX / "fma_r3_stage1.json").read_text())
    if which == "stage1":
        return stage1
    used = {r["id"] for r in stage1}
    rows = [
        r
        for r in json.loads((INDEX / "fma_r3_holdout.json").read_text())
        if r["id"] not in used
    ]
    assert len(rows) == 240
    return rows


def check_registered():
    def git(*a):
        return subprocess.run(
            ["git", "-C", str(ROOT), *a], capture_output=True, text=True
        )

    assert git("fetch", "origin").returncode == 0, "cannot reach origin"
    for f in REGISTERED:
        here = git("hash-object", f).stdout.strip()
        there = git("rev-parse", f"origin/main:{f}").stdout.strip()
        assert here and here == there, (
            f"{f} differs from origin/main: register and push first"
        )


def embed(which):
    import soundfile as sf

    from r3_fma_holdout import SR, embedder, middle

    import transforms

    if which == "holdout":
        check_registered()
    out = RESULTS / f"r3_confirm_{which}.npz"
    assert not out.exists(), f"{out} exists"
    run, arrs, kept, excluded = embedder(), {}, [], []
    for n, row in enumerate(manifest(which)):
        try:
            x = middle(*sf.read(ROOT / "data/fma_r3_holdout" / f"{row['id']:06d}.mp3",
                                dtype="float32", always_2d=True))  # fmt: skip
        except (sf.LibsndfileError, ValueError) as e:
            excluded.append(dict(row, reason=str(e)))
            continue
        versions = {"clean": x}
        for t in TOOLS:
            for name, cents in DIRS:
                versions[f"{t}|{name}"] = transforms.pitch(x, SR, cents, t)[0]
        for k, y in versions.items():
            for m, v in run(y).items():
                arrs.setdefault(f"{m}|{k}", []).append(v.astype(np.float32))
        kept.append(row)
        if (n + 1) % 40 == 0:
            print(n + 1, flush=True)
    np.savez(out, ids=[r["id"] for r in kept], labels=[r["label"] for r in kept],
             excluded=json.dumps(excluded), **{k: np.stack(v) for k, v in arrs.items()})  # fmt: skip
    print(f"{len(kept)} tracks, {len(excluded)} excluded {excluded}")


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def fit(X, y, w):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(X, sample_weight=w)
    lr = LogisticRegression(max_iter=3000, C=0.5).fit(
        sc.transform(X), y, sample_weight=w
    )
    return lr.classes_, lambda Z: sc.transform(Z) @ lr.coef_.T + lr.intercept_


def probe(train, m, arm, rows):
    c, y = train[f"{m}|clean"][rows], train["labels"][rows]
    if arm == "none":
        return fit(c, y, np.ones(len(y)))
    return fit(
        np.vstack([c, train[f"{m}|{arm}|large"][rows]]),
        np.r_[y, y],
        np.full(2 * len(y), 0.5),
    )


def temperature(train, m, arm):
    """One temperature per probe, by Brier score in 5-fold cross-validation on the clean
    training tracks. Log loss is not used: a few PANNs outliers (log p below -400) set it."""
    from scipy.optimize import minimize_scalar
    from sklearn.model_selection import StratifiedKFold

    y, Z = train["labels"], None
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(y, y):
        classes, f = probe(train, m, arm, a)
        Z = np.zeros((len(y), len(classes))) if Z is None else Z
        Z[b] = f(train[f"{m}|clean"][b])
    hot = np.eye(len(classes))[np.searchsorted(classes, y)]
    brier = lambda q: ((np.exp(log_softmax(Z / np.exp(q))) - hot) ** 2).sum(1).mean()  # noqa: E731
    return float(np.exp(minimize_scalar(brier, bounds=(-3, 5), method="bounded").x))


def score(which):
    path = (
        "train_tool_matrix_fma_test.npz"
        if which == "old400"
        else f"r3_confirm_{which}.npz"
    )
    train, test = (
        dict(np.load(RESULTS / "train_tool_matrix_fma_train.npz")),
        np.load(RESULTS / path),
    )
    y, n = test["labels"], len(test["labels"])
    draws = np.random.default_rng(SEED).integers(0, n, (DRAWS, n))

    def stat(d):
        b = d[draws].mean(1)
        p = min(1.0, 2 * (1 + min((b <= 0).sum(), (b >= 0).sum())) / (DRAWS + 1))
        lo, hi = np.percentile(b, [2.5, 97.5])
        return dict(
            mean=d.mean(), lo=lo, hi=hi, z=d.mean() / (d.std(ddof=1) / n**0.5), p=p
        )

    S = {}
    for m in MODELS:
        for arm in ARMS:
            classes, f = probe(train, m, arm, np.arange(len(train["labels"])))
            yi, T = np.searchsorted(classes, y), temperature(train, m, arm)
            for t in TOOLS:
                per = {"prob": [], "acc": [], "logp": [], "prob_cal": []}
                for d, _ in DIRS:
                    z = f(test[f"{m}|{t}|{d}"])
                    lp = log_softmax(z)[np.arange(n), yi]
                    per["prob"].append(100 * np.exp(lp))
                    per["acc"].append(100.0 * (z.argmax(1) == yi))
                    per["logp"].append(np.maximum(lp, np.log(FLOOR)))
                    per["prob_cal"].append(
                        100 * np.exp(log_softmax(z / T)[np.arange(n), yi])
                    )
                for k, v in per.items():
                    S[m, arm, t, k] = np.mean(v, 0)
    res = {}
    for m in MODELS:
        for k in ("prob", "acc", "logp", "prob_cal"):
            g = lambda arm, t: S[m, arm, t, k] - S[m, "none", t, k]  # noqa: E731,B023
            d = {
                t: S[m, "librosa", t, k] - S[m, "torchaudio", t, k]
                for t in ("librosa", "torchaudio")
            }
            own = g("librosa", "librosa")
            res[m, k] = {
                "A interaction": stat(d["librosa"] - d["torchaudio"]),
                "A side, librosa test": stat(d["librosa"]),
                "A side, torchaudio test": stat(d["torchaudio"]),
                "B own - resample gain": stat(own - g("librosa", "resample")),
                "B own - signalsmith gain": stat(own - g("librosa", "signalsmith")),
                "  gain on librosa": stat(own),
                "  gain on resample": stat(g("librosa", "resample")),
                "  gain on signalsmith": stat(g("librosa", "signalsmith")),
                "  majority: own - 2 x resample": stat(
                    own - 2 * g("librosa", "resample")
                ),
            }
    z240 = {(m, c): res[m, "prob"][c]["z"] * (240 / n) ** 0.5
            for m in MODELS for c in ("A interaction", "B own - resample gain")}  # fmt: skip
    print(
        "z expected at 240 tracks if the effect is unchanged:",
        {f"{m} {c[0]}": round(float(v), 2) for (m, c), v in z240.items()},
    )
    print(
        f"{which}: {n} tracks; prob, acc in percentage points; logp in nats, floor {FLOOR}"
    )
    for (m, k), r in res.items():
        print(f"\n{m} {k}")
        for name, s in r.items():
            print(
                f"  {name:32s} {s['mean']:+7.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] z {s['z']:+.2f} p {s['p']:.4f}"
            )
    pa = max(res[m, "prob"]["A interaction"]["p"] for m in MODELS)
    up = all(res[m, "prob"]["A interaction"]["mean"] > 0 for m in MODELS)
    b = res["ast", "prob"]["B own - resample gain"]
    ok = {"A": up, "B": b["mean"] > 0}
    (p1, h1), (p2, h2) = sorted([(pa, "A"), (b["p"], "B")])
    first = p1 < 0.025 and ok[h1]
    second = p1 < 0.025 and p2 < 0.05 and ok[h2]
    print(f"\nPRIMARY (prob, Holm over A and B): {h1} p {p1:.4f} {'PASS' if first else 'FAIL'}; "
          f"{h2} p {p2:.4f} {'PASS' if second else 'FAIL'}")  # fmt: skip


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check_registered()
        print("registered files match origin/main")
    else:
        {"embed": embed, "score": score}[sys.argv[1]](sys.argv[2])
