"""Train-tool x test-tool matrix for the FMA genre probe: does augmentation help only
against the tool it was made with?

usage: python -I src/train_tool_matrix_fma.py          (GPU, about an hour; caches embeddings)
       python -I src/train_tool_matrix_fma.py --fit    (refit probes from the cached embeddings, CPU)
       SMOKE=1 python -I src/train_tool_matrix_fma.py  (40 training and 3 test tracks)

Motivation: Edwards et al.'s augmented piano model beats Kong's by 10.7 onset-F1 points under
a phase-vocoder pitch shift of 10 cents, but by 0.4 when the same shift is made by
resampling. If augmenting with a tool mainly teaches the model that tool's artefacts, the
same pattern should appear in a controlled setting where only the augmentation tool changes.

Setup: timbre2.py's tracks, middle 10 s at 32 kHz, PANNs and AST embeddings and logistic
regression probe (same seed and draw order, so the clean-only probe is timbre2's).
- train: the 800 training tracks. Each gets one augmented copy per tool and regime:
  'small' shifts by c ~ U(-10, 10) cents (Edwards's range), 'large' by c ~ U(-200, 200);
  for a given track and regime every tool makes the same c. Training tools: librosa,
  torchaudio, signalsmith, rbsmall, resample. (rubberband, pedalboard's default, differs
  from rbsmall only by a time drift that a genre probe ignores; it is tested, not trained.)
- probes: per model, 'none' (clean only) and one per tool and regime (clean + that tool's
  copies). Clean and augmented examples get weight 0.5 each, so every probe sees the same
  total weight as the clean-only one and the regularisation means the same thing.
- test: the 400 test tracks, clean and every tool in transforms.py at +-10 and +-200 cents.

Predictions, fixed before running:
P1  Under a librosa shift of 10 cents, the probe trained on librosa copies (small) recovers
    most of the clean-only probe's loss; probes trained on signalsmith, rbsmall or
    resample copies recover little of it.
P2  Augmentation helps most when the training tool is the test tool: for each test tool,
    the gain from training on that tool exceeds the mean gain from the other tools.
P3  Under resample at 10 cents (no time-scale modification) the clean-only probe loses
    little, so no augmentation has much to recover.

Outputs: results/train_tool_matrix_fma_{train,test}.npz (embeddings, float32; about 0.2 GB),
results/train_tool_matrix_fma.json (per-track correctness for every probe and test
condition) and a printed summary with 95% bootstrap intervals over test tracks.
"""

import io
import json
import os
import sys
import time
import warnings
import zipfile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FMA_TRACKS, FMA_ZIP, RESULTS  # noqa: E402

# audio and model packages are imported in setup() and embedder(), so --fit needs only
# numpy and scikit-learn
# scikit-learn 1.10 deprecates C in favour of alpha; C=0.5 is kept to match timbre2.py
warnings.filterwarnings(
    "ignore", message=".*'C' was deprecated.*", category=FutureWarning
)

SR = 32000
PER = {"training": 100, "test": 50}
TRAIN_TOOLS = ("librosa", "torchaudio", "signalsmith", "rbsmall", "resample")
TEST_TOOLS = (
    "librosa",
    "torchaudio",
    "signalsmith",
    "rubberband",
    "rbsmall",
    "resample",
)  # transforms.TOOLS
REGIMES = {"small": 10.0, "large": 200.0}
TEST_SHIFTS = (("10up", 10.0), ("10down", -10.0), ("200up", 200.0), ("200down", -200.0))
MODELS = ("panns", "ast")
SMOKE = os.environ.get("SMOKE") == "1"
FIT_ONLY = "--fit" in sys.argv
TAG = "_smoke" if SMOKE else ""
TRAIN_NPZ = f"{RESULTS}/train_tool_matrix_fma{TAG}_train.npz"
TEST_NPZ = f"{RESULTS}/train_tool_matrix_fma{TAG}_test.npz"
OUT = f"{RESULTS}/train_tool_matrix_fma{TAG}.json"
B = 4000


def setup():
    """timbre2.py's track lists (same rng, same draw order) and the augmentation shifts."""
    global pd, sf, librosa, transforms, small, z, have, rng, train_ids, test_ids, shifts
    import librosa
    import pandas as pd
    import soundfile as sf

    import transforms

    assert tuple(transforms.TOOLS) == TEST_TOOLS, transforms.TOOLS
    t = pd.read_csv(FMA_TRACKS, index_col=0, header=[0, 1], low_memory=False)
    small = t[t[("set", "subset")] == "small"]
    z = zipfile.ZipFile(FMA_ZIP)
    have = {
        int(os.path.basename(m)[:-4]): m for m in z.namelist() if m.endswith(".mp3")
    }
    rng = np.random.default_rng(
        0
    )  # timbre2.py's rng: used only by pick(), in the same order
    train_ids = pick("training")
    test_ids = pick("test")
    if SMOKE:
        train_ids, test_ids = train_ids[::20], test_ids[:3]
    # augmentation shifts, one per training track and regime, drawn before anything is skipped
    aug_rng = np.random.default_rng(2027)
    shifts = [
        {r: float(aug_rng.uniform(-m, m)) for r, m in REGIMES.items()}
        for _ in train_ids
    ]


def pick(split):
    """timbre2.py's pick: up to PER[split] track ids per genre from the official split."""
    s = small[small[("set", "split")] == split]
    out = []
    for g, grp in s.groupby(("track", "genre_top")):
        ids = [i for i in rng.permutation(grp.index.values) if i in have]
        out += [(i, g) for i in ids[: PER[split]]]
    return out


def load(i):
    """timbre2.py's load: mono 32 kHz, the middle 10 s of track i, or None."""
    try:
        x, sr = sf.read(io.BytesIO(z.read(have[i])), dtype="float32", always_2d=True)
    except Exception:
        return None
    x = librosa.resample(x.mean(1), orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    if len(x) < 12 * SR:
        return None
    m = len(x) // 2
    return x[m - 5 * SR : m + 5 * SR]


def embedder():
    """timbre2.py's PANNs and AST embeddings, loaded only when embeddings are computed."""
    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    from panns_cnn14 import Cnn14
    from paths import AST, PANNS

    panns = Cnn14(
        sample_rate=SR,
        window_size=1024,
        hop_size=320,
        mel_bins=64,
        fmin=50,
        fmax=14000,
        classes_num=527,
    )
    panns.load_state_dict(
        torch.load(PANNS, map_location="cpu", weights_only=True)["model"], strict=True
    )
    panns = panns.cuda().eval()
    ast = (
        ASTForAudioClassification.from_pretrained(str(AST), use_safetensors=True)
        .cuda()
        .eval()
    )
    fe = ASTFeatureExtractor.from_pretrained(str(AST))

    @torch.no_grad()
    def embed(x):
        o = panns(torch.from_numpy(x[None].astype("float32")).cuda(), None)
        y = librosa.resample(x, orig_sr=SR, target_sr=16000, res_type="soxr_hq")
        f = fe(y, sampling_rate=16000, return_tensors="pt")["input_values"].cuda()
        h = ast.audio_spectrogram_transformer(f).pooler_output[0]
        return {"panns": o["embedding"][0].cpu().numpy(), "ast": h.cpu().numpy()}

    return embed


def compute_train(embed):
    arrs, labels, ids = {}, [], []
    t0 = time.time()
    for n, ((i, g), sh) in enumerate(zip(train_ids, shifts)):
        x = load(i)
        if x is None:
            continue
        vers = {"clean": x}
        for tl in TRAIN_TOOLS:
            for reg in REGIMES:
                vers[f"{tl}|{reg}"] = transforms.pitch(x, SR, sh[reg], tl)[0]
        for k, y in vers.items():
            e = embed(y)
            for m in MODELS:
                arrs.setdefault(f"{m}|{k}", []).append(e[m].astype(np.float32))
        labels.append(g)
        ids.append(int(i))
        if n % 50 == 0 or SMOKE:
            done = n + 1
            print(
                f"train {done}/{len(train_ids)}  {(time.time() - t0) / done:.1f} s/track, "
                f"about {(time.time() - t0) / done * (len(train_ids) - done) / 60:.0f} min left",
                flush=True,
            )
    np.savez(
        TRAIN_NPZ,
        labels=np.array(labels),
        ids=np.array(ids),
        **{k: np.stack(v) for k, v in arrs.items()},
    )


def compute_test(embed):
    arrs, labels, ids = {}, [], []
    t0 = time.time()
    for n, (i, g) in enumerate(test_ids):
        x = load(i)
        if x is None:
            continue
        vers = {"clean": x}
        for tl in TEST_TOOLS:
            for name, c in TEST_SHIFTS:
                vers[f"{tl}|{name}"] = transforms.pitch(x, SR, c, tl)[0]
        for k, y in vers.items():
            e = embed(y)
            for m in MODELS:
                arrs.setdefault(f"{m}|{k}", []).append(e[m].astype(np.float32))
        labels.append(g)
        ids.append(int(i))
        if n % 25 == 0 or SMOKE:
            done = n + 1
            print(
                f"test {done}/{len(test_ids)}  {(time.time() - t0) / done:.1f} s/track, "
                f"about {(time.time() - t0) / done * (len(test_ids) - done) / 60:.0f} min left",
                flush=True,
            )
    np.savez(
        TEST_NPZ,
        labels=np.array(labels),
        ids=np.array(ids),
        **{k: np.stack(v) for k, v in arrs.items()},
    )


def fit_and_score():
    tr, te = np.load(TRAIN_NPZ), np.load(TEST_NPZ)
    ytr, yte = tr["labels"], te["labels"]
    test_conds = ["clean"] + [
        f"{tl}|{nm}" for tl in TEST_TOOLS for nm, _ in TEST_SHIFTS
    ]
    train_sets = ["none"] + [f"{tl}|{reg}" for tl in TRAIN_TOOLS for reg in REGIMES]
    res = {}
    for m in MODELS:
        clean = tr[f"{m}|clean"].astype(np.float32)
        for ts in train_sets:
            if ts == "none":
                X, y, w = clean, ytr, np.ones(len(ytr))
            else:
                X = np.vstack([clean, tr[f"{m}|{ts}"].astype(np.float32)])
                y, w = np.r_[ytr, ytr], np.full(2 * len(ytr), 0.5)
            sc = StandardScaler().fit(X, sample_weight=w)
            pr = LogisticRegression(max_iter=3000, C=0.5).fit(
                sc.transform(X), y, sample_weight=w
            )
            res.setdefault(m, {})[ts] = {
                c: (pr.predict(sc.transform(te[f"{m}|{c}"].astype(np.float32))) == yte)
                .astype(int)
                .tolist()
                for c in test_conds
            }
        print(f"{m}: fitted {len(train_sets)} probes", flush=True)
    json.dump(
        {"ids": te["ids"].tolist(), "labels": yte.tolist(), "results": res},
        open(OUT, "w"),
    )
    return res


def ci(d):
    d = np.asarray(d, float)
    idx = np.random.default_rng(0).integers(0, len(d), size=(B, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return f"{100 * d.mean():+6.1f} [{100 * lo:+6.1f},{100 * hi:+6.1f}]"


def summarise(res):
    def acc(m, ts, tl, mag):
        r = res[m][ts]
        return (np.array(r[f"{tl}|{mag}up"]) + np.array(r[f"{tl}|{mag}down"])) / 2

    for m in MODELS:
        clean0 = np.array(res[m]["none"]["clean"], float)
        print(
            f"\n===== {m}: clean accuracy of the clean-only probe {clean0.mean():.3f} "
            f"(timbre2: 0.470 panns, 0.472 ast)"
        )
        for mag, reg in (("10", "small"), ("200", "large")):
            print(
                f"\n-- test shift +-{mag} cents. Row 'none': clean-only probe's change from clean. "
                f"Other rows: gain over 'none' from training on that tool's copies ({reg}). Points [95% CI]."
            )
            print(f"{'train':12s}" + "".join(f"{tl:>24s}" for tl in TEST_TOOLS))
            print(
                f"{'none':12s}"
                + "".join(
                    f"{ci(acc(m, 'none', tl, mag) - clean0):>24s}" for tl in TEST_TOOLS
                )
            )
            for tr_tl in TRAIN_TOOLS:
                print(
                    f"{tr_tl:12s}"
                    + "".join(
                        f"{ci(acc(m, f'{tr_tl}|{reg}', tl, mag) - acc(m, 'none', tl, mag)):>24s}"
                        for tl in TEST_TOOLS
                    )
                )
            print(
                f"P2 (+-{mag}): gain from the matching tool minus mean gain from the other training tools"
            )
            for tl in TRAIN_TOOLS:
                diag = acc(m, f"{tl}|{reg}", tl, mag) - acc(m, "none", tl, mag)
                off = np.mean(
                    [
                        acc(m, f"{o}|{reg}", tl, mag) - acc(m, "none", tl, mag)
                        for o in TRAIN_TOOLS
                        if o != tl
                    ],
                    axis=0,
                )
                print(f"  test {tl:12s} {ci(diag - off)}")
        lib0 = acc(m, "none", "librosa", "10") - clean0
        print(f"\nP1 ({m}): clean-only probe's loss under librosa +-10: {ci(lib0)}")
        for o in TRAIN_TOOLS:
            g = acc(m, f"{o}|small", "librosa", "10") - acc(m, "none", "librosa", "10")
            print(f"  gain from training on {o:12s} copies: {ci(g)}")
        print(
            f"P3 ({m}): clean-only probe's change under resample +-10: "
            f"{ci(acc(m, 'none', 'resample', '10') - clean0)}"
        )


if not FIT_ONLY:
    embed = None
    setup()
    if not os.path.exists(TRAIN_NPZ):
        embed = embedder()
        compute_train(embed)
    else:
        print(f"using cached {TRAIN_NPZ}")
    if not os.path.exists(TEST_NPZ):
        embed = embed or embedder()
        compute_test(embed)
    else:
        print(f"using cached {TEST_NPZ}")
summarise(fit_and_score())
