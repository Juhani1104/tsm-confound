"""R3: evaluate fixed FMA probes on all remaining official test tracks."""

import io
import json
import os
import sys
import time
import warnings
import zipfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import ASTFeatureExtractor, ASTForAudioClassification

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transforms
from panns_cnn14 import Cnn14
from paths import AST, INDEX, PANNS, RESULTS, ROOT

SR = 32000
MODELS = ("ast", "panns")
ARMS = ("none", "librosa", "torchaudio")
warnings.filterwarnings(
    "ignore", message=".*'C' was deprecated.*", category=FutureWarning
)


def middle(x, sr):
    x = librosa.resample(x.mean(1), orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    if len(x) < 12 * SR:
        raise ValueError("audio shorter than 12 seconds")
    mid = len(x) // 2
    return x[mid - 5 * SR : mid + 5 * SR]


def embedder():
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
        o = panns(torch.from_numpy(x[None].astype(np.float32)).cuda(), None)
        y = librosa.resample(x, orig_sr=SR, target_sr=16000, res_type="soxr_hq")
        inputs = fe(y, sampling_rate=16000, return_tensors="pt")["input_values"].cuda()
        h = ast.audio_spectrogram_transformer(inputs).pooler_output[0]
        return {"panns": o["embedding"][0].cpu().numpy(), "ast": h.cpu().numpy()}

    return embed


def probes(train):
    nets = {}
    for m in MODELS:
        clean, labels = train[f"{m}|clean"], train["labels"]
        for arm in ARMS:
            if arm == "none":
                X, y, w = clean, labels, np.ones(len(labels))
            else:
                X = np.vstack([clean, train[f"{m}|{arm}|large"]])
                y, w = np.r_[labels, labels], np.full(2 * len(labels), 0.5)
            sc = StandardScaler().fit(X, sample_weight=w)
            lr = LogisticRegression(max_iter=3000, C=0.5).fit(
                sc.transform(X), y, sample_weight=w
            )
            nets[m, arm] = (sc, lr)
    return nets


def main():
    smoke = os.environ.get("SMOKE") == "1"
    stage1 = os.environ.get("STAGE1") == "1"
    train = np.load(RESULTS / "train_tool_matrix_fma_train.npz")
    old = np.load(RESULTS / "train_tool_matrix_fma_test.npz")
    manifest = json.loads((INDEX / "fma_r3_holdout.json").read_text())
    assert (
        not set(row["id"] for row in manifest).intersection(old["ids"])
        and len(manifest) == 400
    )
    if stage1 and not smoke:
        subset = json.loads((INDEX / "fma_r3_stage1.json").read_text())
        assert len(subset) == 160 and {row["id"] for row in subset} <= {
            row["id"] for row in manifest
        }
        manifest = subset
    if smoke:
        manifest = [
            {"id": int(i), "label": str(label)}
            for i, label in zip(old["ids"][:3], old["labels"][:3])
        ]
    output = RESULTS / (
        "r3_fma_smoke.jsonl"
        if smoke
        else "r3_fma_stage1.jsonl"
        if stage1
        else "r3_fma.jsonl"
    )
    done = (
        {r["id"] for r in map(json.loads, output.read_text().splitlines())}
        if output.exists()
        else set()
    )
    archive = zipfile.ZipFile(ROOT / "data/controls_full/fma_small.zip")
    have = {int(Path(m).stem): m for m in archive.namelist() if m.endswith(".mp3")}
    embed = embedder()
    x = middle(
        *sf.read(
            io.BytesIO(archive.read(have[int(train["ids"][0])])),
            dtype="float32",
            always_2d=True,
        )
    )
    for m, vec in embed(x).items():
        cached = train[f"{m}|clean"][0]
        cos = np.dot(cached, vec) / np.linalg.norm(cached) / np.linalg.norm(vec)
        print(m, "clean embedding cache cosine", float(cos), flush=True)
        assert cos > 0.9999
    nets = probes(train)
    started = time.monotonic()
    for i, row in enumerate(manifest):
        uid = row["id"]
        if uid in done:
            continue
        path = ROOT / "data/fma_r3_holdout" / f"{uid:06d}.mp3"
        try:
            source = io.BytesIO(archive.read(have[uid])) if smoke else path
            if not smoke:
                assert path.exists(), f"Missing downloaded file {path}"
            x = middle(*sf.read(source, dtype="float32", always_2d=True))
        except (sf.LibsndfileError, ValueError) as exc:
            with output.open("a") as f:
                f.write(json.dumps(dict(row, excluded=str(exc))) + "\n")
            print(uid, "excluded:", exc, flush=True)
            continue
        versions = {"clean": x}
        for tool in ARMS[1:]:
            for sign in (-1, 1):
                versions[f"{tool}|{sign}"] = transforms.pitch(x, SR, sign * 200, tool)[
                    0
                ]
        row["predictions"] = {m: {arm: {} for arm in ARMS} for m in MODELS}
        for cond, y in versions.items():
            for m, feature in embed(y).items():
                for arm in ARMS:
                    scaler, lr = nets[m, arm]
                    pred = lr.predict(scaler.transform(feature[None]))[0]
                    row["predictions"][m][arm][cond] = str(pred)
        with output.open("a") as f:
            f.write(json.dumps(row) + "\n")
        if (i + 1) % 25 == 0 or smoke or i + 1 == len(manifest):
            print(
                f"R3 {i + 1}/{len(manifest)}, {time.monotonic() - started:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
