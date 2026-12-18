"""P1: does tempo augmentation made with Rubber Band buy robustness to Rubber Band only?

usage: python -I src/bt_tool_matrix.py --select   (write index/gtzan_p1.json: tracks and shifts; stop)
       python -I src/bt_tool_matrix.py            (score every checkpoint in ckpt/bt_p1; resumes)
       SMOKE=1 python -I src/bt_tool_matrix.py    (first 8 tracks, checkpoints in ckpt/bt_p1_smoke)

Pre-registration, fixed before any model below is trained (written 2026-12-19). This file,
src/analyze_bt_tool_matrix.py, run/16_p1_beat_this.sh and index/gtzan_p1.json are committed
and pushed before the first training run.

Question (H2 on a second published model). Beat This! (Foscarin et al. 2024) made its tempo
augmentation with pedalboard.time_stretch, i.e. Rubber Band R3. If augmentation mostly
teaches a model the artifacts of the tool that made it, the robustness gained from tempo
augmentation should be larger when the test shift is made with Rubber Band than when the
same nominal shift is made without any time-scale modification (resampling).

Models. Small Beat This! (src/bt_train.py, 2.1M parameters) on the 11 Beat This! training
datasets (beatles, candombe, guitarset, hainsworth, jaah, filosax, rwc, smc, hjdb, simac,
ballroom), 25 epochs, seeds 0, 1, 2, under four tempo-augmentation conditions that differ
only in tempo augmentation (pitch augmentation and masking are the same in all four):
  asis       the released Rubber Band tempo-stretched spectrograms, labels divided by the
             factor (what Beat This! did; labels carry the pedalboard drift)
  fixed      the same Rubber Band spectrograms, labels corrected for the drift
  notempo    no tempo augmentation
  spectempo  same tempo factors, made by resampling the original spectrogram in time
             (no audio artifact, no drift)
12 runs, all on one machine (RTX 3060 Ti), environment in requirements-lock.txt.

Test data. GTZAN (not in any training set above), audio from the original genres.tar.gz
(Hugging Face marsyas/gtzan, sha256 b28cc067...), beat labels from the Beat This!
annotations. Every track that has both audio and a beat file is used; a track is dropped
only if its audio fails to load. No track is dropped because of its scores. If more than 5
tracks are missing or unreadable, the run stops: that points to a pipeline error, not to
bad files.
Per track, drawn once with seed 2027 (--select): a tempo amount |s| uniform in [1, 3]
percent (off the training grid of +-4..20 percent) and a pitch amount |c| uniform in
[1, 10] cents. Every shift is made in both directions, with every tool.

Signal path, as Beat This!'s preprocessing: GTZAN audio (22.05 kHz mono) -> soxr to
44.1 kHz -> tool -> soxr back to 22.05 kHz -> model. The clean reference takes the same
round trip without a tool.

Tools (src/transforms.py unless stated)
  tempo: rbsmall      Rubber Band R3, pedalboard's options, 4096-sample blocks (the engine
                      that made the training data, without the drift)
         rubberband   pedalboard.time_stretch defaults (drifts; exploratory only)
         librosa, torchaudio (phase vocoders), signalsmith
         resample     playback-rate change, no time-scale modification (reference)
  pitch: pbpitch      pedalboard.PitchShift, as Beat This! made its pitch augmentation
         librosa, signalsmith, resample
Beat labels are scaled by each tool's time scale (1/factor for tempo; resample also for
pitch). Score: mir_eval beat F-measure at 70 ms, beats before 5 s trimmed (Beat This!'s
eval_trim_beats), minimal postprocessor (no DBN).

Definitions. F(m, v, i): F-measure of model m on version v of track i.
Loss L(c, T, i) = F(clean) - F(T), averaged over both directions and over the 3 seeds of
condition c. Augmentation gain G_c(T, i) = L(notempo, T, i) - L(c, T, i).

PRIMARY (one test, no correction): P = mean over tracks of
    G_asis(rbsmall, i) - G_asis(resample, i)
Prediction: P > 0. Passes if the 95% percentile bootstrap interval over tracks (10,000
resamples, seed 0) lies above 0 AND P is positive in each of the 3 seeds on its own (seed s
of asis against seed s of notempo). The interval covers the choice of tracks only, not
training randomness, which 3 seeds cannot estimate well; hence the second condition. No magnitude is predicted; Rubber Band's artifacts are
expected to be much weaker than a phase vocoder's, so a small or null P is a real
possibility and will be reported as it comes out.

SECONDARY (one-sided, Holm over the two, alpha 0.05; bootstrap p = share of resamples <= 0)
  S1  G_fixed(rbsmall) - G_fixed(resample) > 0: the same gap without the label drift
  S2  [L(spectempo, rbsmall) - L(spectempo, resample)] - [L(asis, rbsmall) - L(asis, resample)] > 0:
      against the same tempo augmentation made without audio artifacts

EXPLORATORY (reported with intervals, no test): the primary contrast with librosa,
torchaudio, signalsmith or rubberband in place of rbsmall; asis vs fixed at each tool; the
pitch tools (all four conditions share the same pitch augmentation, so their gains are
expected near 0: a negative control); the primary contrast per seed; F on clean audio.

Rows go to results/bt_tool_matrix.jsonl: one per track and version, with F for every model.
"""

import json
import os
import pathlib
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import BT, DATA, INDEX, RESULTS  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
SMOKE = os.environ.get("SMOKE") == "1"
CKPT = ROOT / "ckpt" / ("bt_p1_smoke" if SMOKE else "bt_p1")
OUT = RESULTS / f"bt_tool_matrix{'_smoke' if SMOKE else ''}.jsonl"
LIST = INDEX / "gtzan_p1.json"
AUDIO = DATA / "gtzan_audio" / "genres"
ANN = BT / "annotations" / "gtzan" / "annotations" / "beats"
SEED = 2027
SR, AUG_SR = 22050, 44100
TEMPO_TOOLS = (
    "rbsmall",
    "rubberband",
    "librosa",
    "torchaudio",
    "signalsmith",
    "resample",
)
PITCH_TOOLS = ("pbpitch", "librosa", "signalsmith", "resample")
WORKERS = int(os.environ.get("WORKERS", "10"))


def select():
    """Fix the track list and the shift sizes before any model exists."""
    tracks = sorted(p.name[: -len(".beats")] for p in ANN.glob("gtzan_*.beats"))
    rng = np.random.default_rng(SEED)
    rows = [
        {
            "track": t,
            "tempo_pct": float(rng.uniform(1, 3)),
            "pitch_cents": float(rng.uniform(1, 10)),
        }
        for t in tracks
    ]
    json.dump(rows, open(LIST, "w"), indent=0)
    print(f"{len(rows)} tracks -> {LIST}")


def audio_path(track):
    """gtzan_blues_00000 -> genres/blues/blues.00000.wav (the mirror's files are WAV)"""
    _, genre, num = track.split("_")
    return AUDIO / genre / f"{genre}.{num}.wav"


def versions(row):
    """Every version of one track at 22.05 kHz: (key, audio, label time scale)."""
    import pedalboard
    import soundfile as sf
    import soxr

    import transforms

    try:
        x, sr = sf.read(audio_path(row["track"]), dtype="float32", always_2d=True)
    except Exception as e:  # unreadable audio is the only allowed exclusion
        print(row["track"], repr(e), file=sys.stderr, flush=True)
        return None
    x = x.mean(1)
    if sr != SR:
        x = soxr.resample(x, sr, SR)
    up = soxr.resample(x, SR, AUG_SR).astype(np.float32)

    def down(y):
        return soxr.resample(np.asarray(y, dtype=np.float32), AUG_SR, SR).astype(
            np.float32
        )

    out = [("clean", down(up), 1.0)]
    s, c = row["tempo_pct"], row["pitch_cents"]
    for sign in (1, -1):
        f = 1 + sign * s / 100
        for tool in TEMPO_TOOLS:
            y, scale = transforms.tempo(up, AUG_SR, f, tool)
            out.append((f"tempo_{tool}_{'up' if sign > 0 else 'down'}", down(y), scale))
        cents = sign * c
        for tool in PITCH_TOOLS:
            if tool == "pbpitch":
                board = pedalboard.Pedalboard(
                    [pedalboard.PitchShift(semitones=cents / 100)]
                )
                y, scale = board(up[None], AUG_SR)[0], 1.0
            else:
                y, scale = transforms.pitch(up, AUG_SR, cents, tool)
            out.append((f"pitch_{tool}_{'up' if sign > 0 else 'down'}", down(y), scale))
    return out


def bounded_map(pool, fn, items, ahead):
    """pool.map in order, but with at most `ahead` results waiting (a track is ~55 MB)."""
    items, queue = iter(items), deque()
    for it in items:
        queue.append((it, pool.submit(fn, it)))
        if len(queue) >= ahead:
            it0, fut = queue.popleft()
            yield it0, fut.result()
    while queue:
        it0, fut = queue.popleft()
        yield it0, fut.result()


def main():
    import mir_eval
    import torch
    from beat_this.inference import Audio2Beats

    torch.serialization.add_safe_globals([pathlib.PosixPath])
    rows = json.load(open(LIST))
    if SMOKE:
        rows = rows[:8]
    done = set()
    if OUT.exists():
        done = {json.loads(line)["track"] for line in open(OUT)}
    missing = [r["track"] for r in rows if not audio_path(r["track"]).exists()]
    print("missing audio:", missing or "none", flush=True)
    assert len(missing) <= 5, "more than 5 tracks missing: check the audio path"
    todo = [r for r in rows if r["track"] not in done]
    dropped = 0
    ckpts = sorted(CKPT.glob("*.ckpt"))
    assert len(ckpts) == (2 if SMOKE else 12), f"{len(ckpts)} checkpoints in {CKPT}"
    models = {p.stem: Audio2Beats(str(p), device="cuda", dbn=False) for p in ckpts}
    print(f"{len(models)} models, {len(todo)} of {len(rows)} tracks to do", flush=True)

    t0 = time.time()
    with (
        ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool,
        open(OUT, "a") as fout,
    ):
        for k, (row, vers) in enumerate(bounded_map(pool, versions, todo, 2 * WORKERS)):
            if vers is None:
                print(row["track"], "audio failed to load: dropped", flush=True)
                dropped += 1
                assert dropped <= 5, "more than 5 tracks unreadable: check the pipeline"
                continue
            a = np.loadtxt(ANN / f"{row['track']}.beats", ndmin=2)[:, 0]
            rec = {"track": row["track"], "tempo_pct": row["tempo_pct"],
                   "pitch_cents": row["pitch_cents"], "f": {}}  # fmt: skip
            for key, y, scale in vers:
                ref = mir_eval.beat.trim_beats(a * scale)
                rec["f"][key] = {}
                for name, m in models.items():
                    with torch.no_grad():
                        beats, _ = m(y, SR)
                    est = mir_eval.beat.trim_beats(np.asarray(beats).ravel())
                    rec["f"][key][name] = float(mir_eval.beat.f_measure(ref, est))
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            if k % 20 == 0:
                print(
                    f"{k + 1}/{len(todo)} {row['track']} {time.time() - t0:.0f} s",
                    flush=True,
                )


if __name__ == "__main__":
    if "--select" in sys.argv:
        select()
    else:
        main()
