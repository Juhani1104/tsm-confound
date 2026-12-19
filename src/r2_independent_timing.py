"""R2: independently predicted hop timing correction on fixed held-out pieces."""

import json
import os
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import pretty_midi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r1_direct_render import f1, transcribe

import transforms
from paths import INDEX, MAESTRO, MAESTRO_PICK, RESULTS
from piano_models import load
from rb_mechanism import predicted_curve
from rb_offset import bursts

SR, LIMIT = 16000, 89


def measure_bursts(y, times):
    # Wider symmetric window is fixed before this stage is scored. With 1.2s
    # between bursts, even a 400ms drift cannot introduce adjacent bursts.
    env = np.convolve(np.abs(y), np.ones(SR // 1000) / (SR // 1000), "same")
    lags = []
    for t in times:
        start = max(0, int((t - 0.4) * SR))
        stop = min(len(y), int((t + 0.4) * SR))
        seg = env[start:stop]
        if len(seg) == 0 or seg.max() <= 0:
            lags.append(np.nan)
        else:
            onset = start + np.argmax(seg >= 0.5 * seg.max())
            lags.append(1000 * (onset / SR - t))
    return np.array(lags)


def main():
    smoke = os.environ.get("SMOKE") == "1"
    stage1 = os.environ.get("STAGE1") == "1"  # first 8, feasibility
    confirm = os.environ.get("CONFIRM") == "1"  # the other 16
    pieces = json.loads(
        Path(MAESTRO_PICK if smoke else INDEX / "maestro_holdout.json").read_text()
    )
    if smoke:
        pieces = [dict(pieces[0], mag=10)]
    elif stage1:
        pieces = pieces[:8]
    elif confirm:
        pieces = pieces[8:]
        assert len(pieces) == 16
    clean_rows = {
        r["audio_filename"]: r
        for r in map(
            json.loads, (RESULTS / "holdout_piano.jsonl").read_text().splitlines()
        )
    }
    output = RESULTS / (
        "r2_timing_smoke.jsonl"
        if smoke
        else "r2_timing_stage1.jsonl"
        if stage1
        else "r2_timing_confirm.jsonl"
        if confirm
        else "r2_timing.jsonl"
    )
    done = (
        {
            (r["audio_filename"], r["cents"])
            for r in map(json.loads, output.read_text().splitlines())
        }
        if output.exists()
        else set()
    )
    models = {name: load(name) for name in ("kong", "edwards")}
    for i, piece in enumerate(pieces):
        name = piece["audio_filename"]
        x, _ = librosa.load(str(MAESTRO / name), sr=SR, mono=True, duration=93)
        ref = pretty_midi.PrettyMIDI(str(MAESTRO / piece["midi_filename"])).instruments[
            0
        ]
        reference = np.array([[note.start, note.pitch] for note in ref.notes], float)
        clean = {
            m: f1(transcribe(net, x), reference, limit=LIMIT)
            if smoke
            else clean_rows[name][m]["clean"]
            for m, net in models.items()
        }
        duration = len(x) / SR
        click, times = bursts(SR, period=1.2, dur=duration)
        for cents in (piece["mag"], -piece["mag"]):
            if (name, cents) in done:
                continue
            started = time.monotonic()
            t, lag, inhop, outhops, calls = predicted_curve(
                SR, 1.0, 2 ** (cents / 1200), duration
            )
            assert np.all(np.diff(t) > 0) and np.isfinite(lag).all()
            click_shifted, _ = transforms.pitch(click, SR, cents, "rubberband")
            observed = measure_bursts(click_shifted, times)
            predicted = np.interp(times + np.nan_to_num(observed) / 1000, t, lag)
            keep = (times >= 5) & (times <= duration - 5) & np.isfinite(observed)
            assert keep.sum() >= 10
            row = {
                "audio_filename": name,
                "cents": cents,
                "clean": clean,
                "map": {
                    "inhop": inhop,
                    "outhops": outhops,
                    "calls": calls,
                    "output_seconds": t.tolist(),
                    "lag_ms": lag.tolist(),
                },
                "burst": {
                    "times": times[keep].tolist(),
                    "observed_ms": observed[keep].tolist(),
                    "predicted_ms": predicted[keep].tolist(),
                    "mae_ms": float(np.mean(np.abs(predicted[keep] - observed[keep]))),
                },
                "scores": {},
                "predictions": {},
            }
            for tool in ("rubberband", "rbsmall"):
                y, _ = transforms.pitch(x, SR, cents, tool)
                assert np.isfinite(y).all()
                for m, net in models.items():
                    pred = transcribe(net, y)
                    raw = f1(pred, reference, limit=LIMIT)
                    result = {"raw": raw}
                    if tool == "rubberband":
                        corrected = pred.copy()
                        corrected[:, 0] -= np.interp(pred[:, 0], t, lag) / 1000
                        result["aligned"] = f1(corrected, reference, limit=LIMIT)
                    row["scores"].setdefault(m, {})[tool] = result
                    row["predictions"].setdefault(m, {})[tool] = pred.tolist()
            with output.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"R2 {i + 1}/{len(pieces)} {cents:+.3f}c, burst MAE {row['burst']['mae_ms']:.2f}ms, {time.monotonic() - started:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
