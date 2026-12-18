"""Identity and paired-direction controls for the FMA genre probe (experiment 02, timbre2.py).

usage: python -I src/zero_control_fma.py
       SMOKE=1 python -I src/zero_control_fma.py      (few tracks, to check the setup)

timbre2.py shows the phase vocoder losing about 7 points at 10 cents. This asks whether
the same loss is already there at 0 cents, when the tool is asked to change nothing, and
covers all six tools in transforms.py instead of three. Every test track gets each tool at
0 cents and at both +10 and -10 cents, so no random sign is involved.

The probes, train and test tracks are timbre2.py's: the same seed and draw order, the
same middle 10 s at 32 kHz, the same PANNs and AST embeddings and the same logistic
regression. The clean test accuracy should therefore match timbre2's (0.470 PANNs,
0.472 AST); the script prints it, and a mismatch means the setup differs. Each tool's
0-cent version also records its SNR against the input. Rows go to
results/zero_control_fma.jsonl, one per test track, and the run resumes where it stopped.
"""

import io
import json
import os
import sys
import time
import zipfile

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import ASTFeatureExtractor, ASTForAudioClassification

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transforms  # noqa: E402
from panns_cnn14 import Cnn14  # noqa: E402
from paths import AST, FMA_TRACKS, FMA_ZIP, PANNS, RESULTS  # noqa: E402

SR = 32000
PER = {"training": 100, "test": 50}
CENTS = (("zero", 0.0), ("up", 10.0), ("down", -10.0))
TOOLS = transforms.TOOLS
SMOKE = os.environ.get("SMOKE") == "1"
OUT = f"{RESULTS}/zero_control_fma{'_smoke' if SMOKE else ''}.jsonl"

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
ast_fe = ASTFeatureExtractor.from_pretrained(str(AST))

t = pd.read_csv(FMA_TRACKS, index_col=0, header=[0, 1], low_memory=False)
small = t[t[("set", "subset")] == "small"]
z = zipfile.ZipFile(FMA_ZIP)
have = {int(os.path.basename(m)[:-4]): m for m in z.namelist() if m.endswith(".mp3")}
rng = np.random.default_rng(0)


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


@torch.no_grad()
def embed(x):
    """{model: embedding} for mono 32 kHz x, as in timbre2.py."""
    o = panns(torch.from_numpy(x[None].astype("float32")).cuda(), None)
    y = librosa.resample(x, orig_sr=SR, target_sr=16000, res_type="soxr_hq")
    f = ast_fe(y, sampling_rate=16000, return_tensors="pt")["input_values"].cuda()
    h = ast.audio_spectrogram_transformer(f).pooler_output[0]
    return {"panns": o["embedding"][0].cpu().numpy(), "ast": h.cpu().numpy()}


def snr_db(x, y):
    """SNR (dB) of y against x over their common length."""
    n = min(len(x), len(y))
    d = y[:n].astype(np.float64) - x[:n]
    return round(
        float(
            10
            * np.log10(np.sum(x[:n].astype(np.float64) ** 2) / max(np.sum(d**2), 1e-30))
        ),
        2,
    )


# the draw order matters: timbre2.py builds the training list, then the test list
train_ids = pick("training")
test_ids = pick("test")
if SMOKE:
    train_ids, test_ids = train_ids[::20], test_ids[:3]

t0 = time.time()
train = {"panns": [], "ast": []}
ytr = []
for i, g in train_ids:
    x = load(i)
    if x is None:
        continue
    e = embed(x)
    for m in train:
        train[m].append(e[m])
    ytr.append(g)
probes = {}
for m, X in train.items():
    sc = StandardScaler().fit(X)
    probes[m] = (sc, LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(X), ytr))
print(f"train tracks {len(ytr)} ({time.time() - t0:.0f} s)", flush=True)

done = set()
if os.path.exists(OUT):
    done = {r["track"] for r in map(json.loads, open(OUT))}
todo = sum(int(i) not in done for i, _ in test_ids)
spent = []
with open(OUT, "a") as fout:
    for n, (i, g) in enumerate(test_ids):
        if int(i) in done:
            continue
        t1 = time.time()
        x = load(i)
        if x is None:
            todo -= 1
            continue
        versions = {"clean": x}
        row = {"track": int(i), "genre": g}
        for tool in TOOLS:
            for name, c in CENTS:
                y, _ = transforms.pitch(x, SR, c, tool)
                versions[f"{tool}|{name}"] = y
                if name == "zero":
                    row[f"{tool}|identity_snr_db"] = snr_db(x, y)
        e0 = None
        for k, y in versions.items():
            e = embed(y)
            if k == "clean":
                e0 = e
            for m, (sc, pr) in probes.items():
                cos = float(
                    e[m] @ e0[m] / (np.linalg.norm(e[m]) * np.linalg.norm(e0[m]) + 1e-9)
                )
                row[f"{m}|{k}"] = {
                    "correct": bool(pr.predict(sc.transform([e[m]]))[0] == g),
                    "cos": cos,
                }
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        spent.append(time.time() - t1)
        if SMOKE or len(spent) % 25 == 1:
            eta = np.mean(spent) * (todo - len(spent)) / 60
            print(
                f"test {n}/{len(test_ids)}: {spent[-1]:.1f} s this track, "
                f"{np.mean(spent):.1f} s/track, about {eta:.0f} min left; "
                f"400 tracks would take about {np.mean(spent) * 400 / 60:.0f} min",
                flush=True,
            )

rows = [json.loads(l) for l in open(OUT)]
for m in probes:
    acc = np.mean([r[f"{m}|clean"]["correct"] for r in rows])
    print(
        f"{m} clean accuracy {acc:.3f} on {len(rows)} tracks (timbre2: 0.470 panns, 0.472 ast)"
    )
print("done; summarise with: python -I src/analyze_controls.py", flush=True)
