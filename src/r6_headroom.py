"""R6, step 1: is there any tool damage on Speech Commands for augmentation to repair?

usage: python -I src/r6_headroom.py prepare     tar -> train and validation arrays
       python -I src/r6_headroom.py shift       shifted copies of the validation clips (CPU)
       python -I src/r6_headroom.py train       3 small networks without pitch augmentation (GPU)
       python -I src/r6_headroom.py measure     accuracy under every shift, and the decision
       SMOKE=1 ...                              the same on random data, in a separate folder

Design calibration for an experiment that will be registered later. It uses the official
training and validation lists only. Clips in testing_list.txt are counted and never decoded.

Fixed before any accuracy was measured:
- Network: a small residual CNN on 64 log-mel bands, 30 epochs, trained from scratch on the 35
  words. Random time shift up to 100 ms and no other augmentation. Seeds 0, 1, 2; the last
  epoch is used, nothing is selected on validation.
- Tools: librosa with n_fft 2048 and hop 512 (its default), librosa with n_fft 512 and hop 128,
  signalsmith, resample. Shifts of +-10, +-100, +-200 and +-300 cents.
- Length: resampling changes the duration, so its output is cut or zero-padded to 1 s around
  the centre. Other tools keep 1 s. Shorter clips are zero-padded around the centre first.
- Damage(tool, size) = clean accuracy minus accuracy under the shift, in points, averaged over
  both directions and the 3 seeds. Intervals: bootstrap over speakers.

Decision, on validation:
- GO with the smallest size among 100, 200, 300 where Damage(librosa 2048) >= 5 and
  Damage(librosa 2048) - Damage(resample) >= 3. Every size is reported either way.
- If no size qualifies: STOP, the task has no room for the effect.
- The comparison of the two FFT settings goes into the main question only if
  Damage(librosa 2048) - Damage(librosa 512) >= 2 at the chosen size.
- The +-10 cent damage is the screening value. The prediction for the registered run is that
  inflation is larger for the tool with the larger +-10 cent damage.
"""

import io
import json
import os
import sys
import tarfile
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA, RESULTS, ROOT  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
D = DATA / "speech_commands"
W = D / ("smoke" if SMOKE else "v2")
CKPT = ROOT / "ckpt" / ("r6_smoke" if SMOKE else "r6_headroom")
OUT = RESULTS / f"r6_headroom{'_smoke' if SMOKE else ''}.npz"
SR = N = 16000
TOOLS = ("librosa2048", "librosa512", "signalsmith", "resample")
SIZES = (10, 100, 200, 300)
CONDS = [(t, s * c) for t in TOOLS for c in SIZES for s in (1, -1)]
SEEDS = (0, 1) if SMOKE else (0, 1, 2)
EPOCHS = 2 if SMOKE else 30
BATCH, LR = 256, 3e-3


def centre(x, n=N):
    """Cut or zero-pad x to n samples around its centre."""
    if len(x) >= n:
        a = (len(x) - n) // 2
        return x[a : a + n]
    a = (n - len(x)) // 2
    return np.pad(x, (a, n - len(x) - a))


def prepare():
    import soundfile as sf

    W.mkdir(parents=True, exist_ok=True)
    if SMOKE:
        rng = np.random.default_rng(0)
        for name, n in (("train", 2000), ("val", 300)):
            y = np.arange(n) % 35
            t = np.arange(N) / SR
            x = np.sin(2 * np.pi * (200 + 60 * y[:, None]) * t) * 8000
            x = (x + rng.normal(0, 500, (n, N))).astype(np.int16)
            np.savez(W / f"{name}.npz", x=x, y=y, speaker=np.arange(n) // 5)
        return
    clips, lists = {}, {}
    with tarfile.open(D / "v2.tar.gz", "r|gz") as tar:
        for m in tar:
            name = m.name.removeprefix("./")
            if name in ("validation_list.txt", "testing_list.txt"):
                lists[name] = set(tar.extractfile(m).read().decode().split())
            elif name.endswith(".wav") and not name.startswith("_background"):
                clips[name] = tar.extractfile(m).read()
    val, test = lists["validation_list.txt"], lists["testing_list.txt"]
    words = sorted({k.split("/")[0] for k in clips})
    assert len(words) == 35 and not val & test and (val | test) <= set(clips)
    print(f"{len(clips)} clips, {len(test)} test clips left undecoded", flush=True)
    for name, keys in (
        ("train", sorted(set(clips) - val - test)),
        ("val", sorted(val)),
    ):
        x = np.zeros((len(keys), N), np.int16)
        for i, k in enumerate(keys):
            a, sr = sf.read(io.BytesIO(clips[k]), dtype="int16")
            assert sr == SR and a.ndim == 1
            x[i] = centre(a)
        np.savez(
            W / f"{name}.npz",
            x=x,
            y=np.array([words.index(k.split("/")[0]) for k in keys]),
            speaker=np.array([k.split("/")[1].split("_nohash_")[0] for k in keys]),
        )
        print(name, x.shape, flush=True)


def pitch(x, tool, cents):
    import librosa

    import transforms

    if tool.startswith("librosa"):
        n_fft = int(tool.removeprefix("librosa"))
        return librosa.effects.pitch_shift(
            x, sr=SR, n_steps=cents / 100, n_fft=n_fft, hop_length=n_fft // 4,
            res_type="soxr_hq",
        )  # fmt: skip
    return centre(transforms.pitch(x, SR, cents, tool)[0])


def _shift(job):
    (tool, cents), a, b = job
    x = np.load(W / "val_x.npy", mmap_mode="r")[a:b]
    out = np.stack([pitch(c.astype(np.float32) / 32768, tool, cents) for c in x])
    assert out.shape == x.shape and np.isfinite(out).all()
    return np.clip(np.round(out * 32768), -32768, 32767).astype(np.int16)


def shift():
    x = np.load(W / "val.npz")["x"]
    np.save(W / "val_x.npy", x)
    t0 = time.time()
    with Pool(8) as pool:
        for tool, cents in CONDS:
            f = W / f"val_{tool}_{cents:+d}.npy"
            if not f.exists():
                jobs = [((tool, cents), a, a + 250) for a in range(0, len(x), 250)]
                tmp = f.with_suffix(".tmp.npy")
                np.save(tmp, np.concatenate(pool.map(_shift, jobs)))
                tmp.rename(f)
            print(f"{tool} {cents:+d}  {time.time() - t0:.0f} s", flush=True)


def network():
    import torch
    import torchaudio
    from torch import nn

    class Block(nn.Module):
        def __init__(self, a, b, stride):
            super().__init__()
            self.f = nn.Sequential(
                nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b),
            )  # fmt: skip
            self.skip = nn.Sequential(nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b))  # fmt: skip

        def forward(self, x):
            return torch.relu(self.f(x) + self.skip(x))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.mel = torchaudio.transforms.MelSpectrogram(
                SR, n_fft=512, win_length=400, hop_length=160, f_min=20, n_mels=64
            )
            self.norm = nn.BatchNorm2d(1)
            self.body = nn.Sequential(Block(1, 32, 1), Block(32, 64, 2), Block(64, 96, 2), Block(96, 128, 2))  # fmt: skip
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(128, 35))

        def forward(self, x):
            with torch.autocast("cuda", enabled=False):
                m = torch.log(self.mel(x.float() / 32768) + 1e-6)[:, None]
            return self.head(self.body(self.norm(m)).mean((2, 3)))

    return Net().cuda()


def train():
    import torch
    from torch.nn import functional as F

    d = np.load(W / "train.npz")
    x = torch.from_numpy(d["x"]).cuda()
    y = torch.from_numpy(d["y"]).long().cuda()
    CKPT.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        f = CKPT / f"none_s{seed}.pt"
        if f.exists():
            continue
        torch.manual_seed(seed)
        g = torch.Generator("cuda").manual_seed(seed)
        net = network()
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
        steps = len(x) // BATCH
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * steps)
        scaler = torch.amp.GradScaler("cuda")
        t0 = time.time()
        for ep in range(EPOCHS):
            net.train()
            order, total = torch.randperm(len(x), device="cuda", generator=g), 0.0
            for i in range(steps):
                j = order[i * BATCH : (i + 1) * BATCH]
                off = torch.randint(-1600, 1601, (BATCH, 1), device="cuda", generator=g)
                pos = torch.arange(N, device="cuda")[None] - off
                xb = x[j].gather(1, pos.clamp(0, N - 1)) * ((pos >= 0) & (pos < N))
                with torch.autocast("cuda"):
                    loss = F.cross_entropy(net(xb), y[j], label_smoothing=0.1)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += loss.detach()
            if ep in (0, 4, EPOCHS - 1):
                print(f"seed {seed} epoch {ep + 1}/{EPOCHS} loss {float(total) / steps:.3f}"
                      f"  {time.time() - t0:.0f} s", flush=True)  # fmt: skip
        torch.save(net.state_dict(), f)


def measure():
    import torch

    d = np.load(W / "val.npz")
    y, spk = d["y"], d["speaker"]
    nets = []
    for s in SEEDS:
        net = network()
        net.load_state_dict(torch.load(CKPT / f"none_s{s}.pt", weights_only=True))
        nets.append(net.eval())

    @torch.no_grad()
    def correct(x):
        out = [[net(torch.from_numpy(x[a : a + 512]).cuda()).argmax(1).cpu() for a in range(0, len(x), 512)] for net in nets]  # fmt: skip
        return np.stack([torch.cat(o).numpy() == y for o in out])

    res = {"clean": correct(d["x"])}
    for t, c in CONDS:
        res[f"{t}|{c:+d}"] = correct(np.load(W / f"val_{t}_{c:+d}.npy"))
    np.savez_compressed(OUT, y=y, speaker=spk, **res)
    # bootstrap over speakers, seeds averaged
    ids, inv = np.unique(spk, return_inverse=True)
    size = np.bincount(inv)
    draws = np.random.default_rng(20261220).integers(0, len(ids), (5000, len(ids)))

    def ci(v):
        s = np.bincount(inv, v)
        b = s[draws].sum(1) / size[draws].sum(1)
        return v.mean(), *np.percentile(b, [2.5, 97.5])

    def damage(t, c):
        return 100 * (res["clean"] * 1.0 - (res[f"{t}|{c:+d}"] * 1.0 + res[f"{t}|{-c:+d}"]) / 2)  # fmt: skip

    clean = 100 * res["clean"].mean(1)
    print(
        f"{len(y)} validation clips, {len(ids)} speakers; clean accuracy per seed {np.round(clean, 2)}"
    )
    print("damage in points, mean of seeds [95% over speakers] (per seed)")
    m = {}
    for c in SIZES:
        for t in TOOLS:
            v = damage(t, c)
            m[t, c] = v.mean()
            a, lo, hi = ci(v.mean(0))
            up, dn = (100 * (res["clean"].mean() - res[f"{t}|{s * c:+d}"].mean()) for s in (1, -1))  # fmt: skip
            print(
                f"  {c:>4d} c  {t:12s} {a:+6.2f} [{lo:+.2f}, {hi:+.2f}]  {np.round(v.mean(1), 2)}  up {up:+.2f} down {dn:+.2f}"
            )
    ok = [c for c in (100, 200, 300) if m["librosa2048", c] >= 5 and m["librosa2048", c] - m["resample", c] >= 3]  # fmt: skip
    if not ok:
        print("DECISION: STOP, no size has enough tool damage")
        return
    c = ok[0]
    gap = m["librosa2048", c] - m["librosa512", c]
    print(
        f"DECISION: GO at +-{c} cents; FFT comparison {'in' if gap >= 2 else 'not in'} the main question (gap {gap:+.2f})"
    )
    json.dump({"size": c, "fft_gap": gap}, open(W / "decision.json", "w"))


if __name__ == "__main__":
    {"prepare": prepare, "shift": shift, "train": train, "measure": measure}[
        sys.argv[1]
    ]()
