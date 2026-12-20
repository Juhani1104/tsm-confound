"""R6, registered run: is the gain from pitch augmentation real, for networks trained from scratch?

usage: python -I src/r6_train.py copies   shifted copies of the training clips (CPU)
       python -I src/r6_train.py train    4 arms x 5 seeds (GPU)
       python -I src/r6_train.py test     decode, shift and score the test clips (once)
       python -I src/r6_train.py report   the registered contrasts
       SMOKE=1 ...                        the same on random data, in a separate folder

Rules: experiments/21-r6-speech.md. Network, data preparation and tools come from
src/r6_headroom.py (step 1) and are unchanged.
"""

import io
import os
import sys
import tarfile
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r6_headroom as h

from paths import RESULTS, ROOT

SMOKE = h.SMOKE
W, N = h.W, h.N
CKPT = ROOT / "ckpt" / ("r6_train_smoke" if SMOKE else "r6_train")
OUT = RESULTS / f"r6_test{'_smoke' if SMOKE else ''}.npz"
ARMS = ("none", "librosa2048", "librosa512", "resample")
SEEDS = (10, 11) if SMOKE else (10, 11, 12, 13, 14)
EPOCHS = 2 if SMOKE else 30
VERSIONS = 2 if SMOKE else 8
MAX_CENTS, SHARE = 200, 0.5
TEST = h.CONDS  # 4 tools x +-10, 100, 200, 300
DRAWS, BOOT_SEED = 20000, 20261220


def to16(x):
    assert np.isfinite(x).all()
    return np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16)


def _copy(job):
    tool, cents, a, b = job
    x = np.load(W / "train_x.npy", mmap_mode="r")[a:b]
    return a, to16(
        np.stack(
            [h.pitch(c.astype(np.float32) / 32768, tool, s) for c, s in zip(x, cents)]
        )
    )


def copies():
    """VERSIONS copies of every training clip per tool; all tools get the same shifts."""
    x = np.load(W / "train.npz")["x"]
    np.save(W / "train_x.npy", x)
    n = len(x)
    del x
    cents = np.random.default_rng(BOOT_SEED).uniform(
        -MAX_CENTS, MAX_CENTS, (VERSIONS, n)
    )
    np.save(W / "copy_cents.npy", cents)
    t0 = time.time()
    with Pool(8) as pool:
        for tool in ARMS[1:]:
            for v in range(VERSIONS):
                f = W / f"copy_{tool}_{v}.npy"
                if f.exists():
                    continue
                tmp = f.with_suffix(".tmp.npy")
                out = np.lib.format.open_memmap(tmp, "w+", np.int16, (n, N))
                jobs = [
                    (tool, cents[v, a : a + 250], a, min(a + 250, n))
                    for a in range(0, n, 250)
                ]
                for a, y in pool.imap_unordered(_copy, jobs):
                    out[a : a + len(y)] = y
                out.flush()
                del out
                tmp.rename(f)
                print(f"{tool} copy {v}  {time.time() - t0:.0f} s", flush=True)


def train():
    import torch
    from torch.nn import functional as F

    d = np.load(W / "train.npz")
    x = torch.from_numpy(d["x"]).cuda()
    y = torch.from_numpy(d["y"]).long().cuda()
    CKPT.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for arm in ARMS:
            f = CKPT / f"{arm}_s{seed}.pt"
            if f.exists():
                continue
            # Same seed: same start weights, order, time shifts and choice of clips in every arm.
            torch.manual_seed(seed)
            g = torch.Generator("cuda").manual_seed(seed)
            net = h.network()
            opt = torch.optim.AdamW(net.parameters(), lr=h.LR, weight_decay=0.01)
            steps = len(x) // h.BATCH
            sched = torch.optim.lr_scheduler.OneCycleLR(
                opt, h.LR, total_steps=EPOCHS * steps
            )
            scaler = torch.amp.GradScaler("cuda")
            t0 = time.time()
            for ep in range(EPOCHS):
                net.train()
                copy = None
                if arm != "none":
                    copy = np.load(W / f"copy_{arm}_{ep % VERSIONS}.npy")
                order = torch.randperm(len(x), device="cuda", generator=g)
                total = torch.zeros((), device="cuda")
                for i in range(steps):
                    j = order[i * h.BATCH : (i + 1) * h.BATCH]
                    use = torch.rand(h.BATCH, device="cuda", generator=g) < SHARE
                    off = torch.randint(
                        -1600, 1601, (h.BATCH, 1), device="cuda", generator=g
                    )
                    xb = x[j]
                    if copy is not None:
                        xb = torch.where(
                            use[:, None], torch.from_numpy(copy[j.cpu()]).cuda(), xb
                        )
                    pos = torch.arange(N, device="cuda")[None] - off
                    xb = xb.gather(1, pos.clamp(0, N - 1)) * ((pos >= 0) & (pos < N))
                    with torch.autocast("cuda"):
                        loss = F.cross_entropy(net(xb), y[j], label_smoothing=0.1)
                    opt.zero_grad()
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    total += loss.detach()
                if ep in (0, 4, EPOCHS - 1):
                    print(f"{arm} seed {seed} epoch {ep + 1}/{EPOCHS} loss {float(total) / steps:.3f}"
                          f"  {time.time() - t0:.0f} s", flush=True)  # fmt: skip
            assert np.isfinite(float(total))
            tmp = f.with_suffix(".tmp")
            torch.save(net.state_dict(), tmp)
            tmp.rename(f)


def read_test():
    if SMOKE:
        d = np.load(W / "val.npz")
        return d["x"], d["y"], d["speaker"]
    import soundfile as sf

    clips, keys = {}, None
    with tarfile.open(h.D / "v2.tar.gz", "r|gz") as tar:
        for m in tar:
            name = m.name.removeprefix("./")
            if name == "testing_list.txt":
                keys = sorted(tar.extractfile(m).read().decode().split())
            elif name.endswith(".wav") and not name.startswith("_background"):
                clips[name] = tar.extractfile(m).read()
    words = sorted({k.split("/")[0] for k in clips})
    assert len(words) == 35 and len(keys) == 11005
    x = np.zeros((len(keys), N), np.int16)
    for i, k in enumerate(keys):
        a, sr = sf.read(io.BytesIO(clips[k]), dtype="int16")
        assert sr == h.SR and a.ndim == 1
        x[i] = h.centre(a)
    y = np.array([words.index(k.split("/")[0]) for k in keys])
    return x, y, np.array([k.split("/")[1].split("_nohash_")[0] for k in keys])


def _shift_test(job):
    tool, cents, x = job
    return to16(
        np.stack([h.pitch(c.astype(np.float32) / 32768, tool, cents) for c in x])
    )


def test():
    import torch

    todo = [(arm, s) for s in SEEDS for arm in ARMS]
    missing = [k for k in todo if not (CKPT / f"{k[0]}_s{k[1]}.pt").exists()]
    if missing:
        sys.exit(f"test clips stay closed: {len(missing)} models are not trained yet")
    if OUT.exists():
        sys.exit(f"{OUT.name} exists: the test clips are scored once")
    nets = []
    for arm, s in todo:
        net = h.network()
        net.load_state_dict(torch.load(CKPT / f"{arm}_s{s}.pt", weights_only=True))
        nets.append(net.eval())
    x, y, speaker = read_test()
    label = torch.from_numpy(y).long().cuda()

    @torch.no_grad()
    def score(x):
        right = np.zeros((len(nets), len(x)), bool)
        prob = np.zeros((len(nets), len(x)), np.float32)
        for a in range(0, len(x), 512):
            xb, yb = torch.from_numpy(x[a : a + 512]).cuda(), label[a : a + 512]
            for i, net in enumerate(nets):
                p = net(xb).float().softmax(1)
                right[i, a : a + 512] = (p.argmax(1) == yb).cpu().numpy()
                prob[i, a : a + 512] = p.gather(1, yb[:, None])[:, 0].cpu().numpy()
        shape = (len(SEEDS), len(ARMS), len(x))
        return right.reshape(shape), prob.reshape(shape)

    res = {}
    res["right|clean"], res["prob|clean"] = score(x)
    with Pool(8) as pool:
        for tool, c in TEST:
            jobs = [(tool, c, x[a : a + 250]) for a in range(0, len(x), 250)]
            z = np.concatenate(pool.map(_shift_test, jobs))
            res[f"right|{tool}|{c:+d}"], res[f"prob|{tool}|{c:+d}"] = score(z)
    np.savez_compressed(OUT, y=y, speaker=speaker, **res)
    print(f"scored {len(y)} clips, {len(np.unique(speaker))} speakers", flush=True)


class Table:
    """Contrasts as (seed, clip) arrays in points, with both intervals."""

    def __init__(self, d, measure):
        self.d, self.measure = d, measure
        _, self.inv = np.unique(d["speaker"], return_inverse=True)
        self.size = np.bincount(self.inv)
        k = len(self.size)
        self.draws = np.random.default_rng(BOOT_SEED).integers(0, k, (DRAWS, k))

    def acc(self, arm, tool, size, sign=None):
        a = ARMS.index(arm)
        if tool == "clean":
            return 100.0 * self.d[f"{self.measure}|clean"][:, a]
        signs = (1, -1) if sign is None else (sign,)
        return 100.0 * np.mean(
            [self.d[f"{self.measure}|{tool}|{s * size:+d}"][:, a] for s in signs], 0
        )

    def gain(self, arm, tool, size=100, sign=None):
        return self.acc(arm, tool, size, sign) - self.acc("none", tool, size, sign)

    def inflation(self, arm, size=100, sign=None, ref="resample"):
        return self.gain(arm, arm, size, sign) - self.gain(arm, ref, size, sign)

    def stat(self, v):
        from scipy import stats

        s = np.bincount(self.inv, v.mean(0))
        b = s[self.draws].sum(1) / self.size[self.draws].sum(1)
        lo, hi = np.percentile(b, [2.5, 97.5])
        p_spk = min(1, 2 * (1 + min((b <= 0).sum(), (b >= 0).sum())) / (DRAWS + 1))
        per = v.mean(1)
        half = stats.t.ppf(0.975, len(per) - 1) * stats.sem(per)
        p_seed = stats.ttest_1samp(per, 0).pvalue
        return dict(mean=per.mean(), spk=(lo, hi), seed=(per.mean() - half, per.mean() + half),
                    p=max(p_spk, p_seed), per=per)  # fmt: skip

    def line(self, name, v):
        r = self.stat(v)
        print(f"  {name:44s} {r['mean']:+6.2f}  speakers [{r['spk'][0]:+.2f}, {r['spk'][1]:+.2f}]"
              f"  seeds [{r['seed'][0]:+.2f}, {r['seed'][1]:+.2f}]  p {r['p']:.2g}  {np.round(r['per'], 2)}")  # fmt: skip
        return r


def above(r):
    return r["spk"][0] > 0 and r["seed"][0] > 0


def report():
    d = np.load(OUT)
    d = {k: d[k] for k in d.files}
    t = Table(d, "right")
    print(f"{len(d['y'])} test clips, {len(t.size)} speakers, {len(SEEDS)} seeds; points of accuracy")  # fmt: skip
    print("\nPRIMARY, +-100 cents")
    b = t.line("B  inflation librosa2048", t.inflation("librosa2048"))
    f = t.line("F  inflation librosa2048 - librosa512", t.inflation("librosa2048") - t.inflation("librosa512"))  # fmt: skip
    first, second = sorted((b, f), key=lambda r: r["p"])
    ok1 = first["p"] < 0.025 and above(first)
    ok2 = ok1 and second["p"] < 0.05 and above(second)
    for name, r in (("B", b), ("F", f)):
        print(f"  {name}: {'PASS' if (ok1 if r is first else ok2) else 'FAIL'} (Holm)")

    for measure, title in (("right", "accuracy"), ("prob", "probability of the correct word")):  # fmt: skip
        t = Table(d, measure)
        print(f"\nSECONDARY, {title}")
        for size in (100, 200):
            print(f" +-{size} cents")
            for arm in ARMS[1:]:
                for ref in h.TOOLS:
                    t.line(f"gain {arm} on {ref}", t.gain(arm, ref, size))
                    t.line(f"repair {arm} on {ref}", t.gain(arm, ref, size) - t.gain(arm, "clean", 0))  # fmt: skip
            for arm in ("librosa2048", "librosa512"):
                t.line(f"inflation {arm}", t.inflation(arm, size))
                t.line(f"inflation {arm}, signalsmith ref", t.inflation(arm, size, ref="signalsmith"))  # fmt: skip
                t.line(f"own - 2 x resample gain {arm}", t.gain(arm, arm, size) - 2 * t.gain(arm, "resample", size))  # fmt: skip
                for s in (1, -1):
                    t.line(f"inflation {arm}, {'up' if s > 0 else 'down'} only", t.inflation(arm, size, s))  # fmt: skip
            t.line("F  librosa2048 - librosa512", t.inflation("librosa2048", size) - t.inflation("librosa512", size))  # fmt: skip
            for tool in ("librosa2048", "resample"):
                t.line(f"librosa2048 arm - resample arm on {tool}", t.acc("librosa2048", tool, size) - t.acc("resample", tool, size))  # fmt: skip
        print(" accuracy without shift" if measure == "right" else " clean")
        for arm in ARMS:
            t.line(arm, t.acc(arm, "clean", 0))
        print(" damage to the arm without augmentation")
        for size in h.SIZES:
            for tool in h.TOOLS:
                for s in (1, -1):
                    t.line(f"{tool} {s * size:+d}", t.acc("none", "clean", 0) - t.acc("none", tool, size, s))  # fmt: skip


if __name__ == "__main__":
    {"copies": copies, "train": train, "test": test, "report": report}[sys.argv[1]]()
