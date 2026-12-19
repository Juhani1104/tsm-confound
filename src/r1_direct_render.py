"""R1: fixed-event, directly tuned MIDI references, two soundfonts."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import librosa
import mir_eval
import numpy as np
import pretty_midi
import tinysoundfont as tsf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transforms
from paths import INDEX, MAESTRO, MAESTRO_PICK, RESULTS, ROOT
from piano_models import load

SR_RENDER, SR, DUR, SCORE = 32000, 16000, 33, 29
FONTS = {
    "fluid": (
        "fluid/usr/share/sounds/sf2/FluidR3_GM.sf2",
        "74594e8f4250680adf590507a306655a299935343583256f3b722c48a1bc1cb0",
    ),
    "tim": (
        "tim/usr/share/sounds/sf2/TimGM6mb.sf2",
        "c5378b62028c920cb11e4803327983fee2f2cdff5dc89c708e39da417e51c854",
    ),
}
TOOLS = ("direct", "librosa", "signalsmith", "resample")
CENTS = (10, -10, 1, -1)


def render(sf, instrument, cents):
    synth = tsf.Synth(samplerate=SR_RENDER)
    sid = synth.sfload(str(sf))
    synth.program_select(0, sid, 0, 0)
    synth.set_tuning(0, cents / 100)
    events = []
    for note in instrument.notes:
        events.extend(
            (
                (round(note.start * SR_RENDER), 2, note.pitch, note.velocity),
                (round(note.end * SR_RENDER), 1, note.pitch, 0),
            )
        )
    for cc in instrument.control_changes:
        events.append((round(cc.time * SR_RENDER), 0, cc.number, cc.value))
    total = DUR * SR_RENDER
    x = np.empty(total, np.float32)
    prev = 0
    for pos, event, a, b in sorted(events):
        if pos >= total:
            break
        if pos > prev:
            x[prev:pos] = (
                np.frombuffer(synth.generate(pos - prev), dtype=np.float32)
                .reshape(-1, 2)
                .mean(1)
            )
        prev = pos
        if event == 0:
            synth.control_change(0, a, b)
        elif event == 1:
            synth.noteoff(0, a)
        else:
            synth.noteon(0, a, b)
    if prev < total:
        x[prev:] = (
            np.frombuffer(synth.generate(total - prev), dtype=np.float32)
            .reshape(-1, 2)
            .mean(1)
        )
    return librosa.resample(x, orig_sr=SR_RENDER, target_sr=SR, res_type="soxr_hq")


def transcribe(model, x):
    pred = model.transcribe(x.astype("float32"), None)["est_note_events"]
    return np.array([[n["onset_time"], n["midi_note"]] for n in pred], float).reshape(
        -1, 2
    )


def f1(pred, reference, scale=1.0, limit=SCORE):
    on, pitch = pred[:, 0] / scale, pred[:, 1]
    ro, rp = reference[:, 0], reference[:, 1]
    keep = (on >= 0) & (on < limit)
    ref_keep = (ro >= 0) & (ro < limit)
    return (
        100
        * mir_eval.transcription.precision_recall_f1_overlap(
            np.c_[ro[ref_keep], ro[ref_keep] + 0.1],
            librosa.midi_to_hz(rp[ref_keep]),
            np.c_[on[keep], on[keep] + 0.1],
            librosa.midi_to_hz(pitch[keep]),
            offset_ratio=None,
            onset_tolerance=0.05,
        )[2]
    )


def note_frequency(sf, cents):
    instrument = pretty_midi.Instrument(0)
    instrument.notes.append(pretty_midi.Note(80, 69, 0, 4))
    x = render(sf, instrument, cents)[SR // 5 : SR * 2]
    nfft = 2**20
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=nfft))
    lo, hi = round(420 * nfft / SR), round(460 * nfft / SR)
    k = lo + int(np.argmax(spectrum[lo:hi]))
    a, b, c = np.log(np.maximum(spectrum[k - 1 : k + 2], 1e-20))
    peak = k + 0.5 * (a - c) / (a - 2 * b + c)
    return peak * SR / nfft


def fonts():
    paths = {}
    for name, (rel, digest) in FONTS.items():
        sf = ROOT / "data/soundfonts" / rel
        assert hashlib.sha256(sf.read_bytes()).hexdigest() == digest
        baseline = note_frequency(sf, 0)
        offsets = {c: 1200 * np.log2(note_frequency(sf, c) / baseline) for c in CENTS}
        print(name, "measured relative cents", offsets, flush=True)
        assert all(abs(offsets[c] - c) < 0.75 for c in CENTS)
        paths[name] = sf
    return paths


def main():
    smoke = os.environ.get("SMOKE") == "1"
    stage1 = os.environ.get("STAGE1") == "1"  # first 8, feasibility
    confirm = os.environ.get("CONFIRM") == "1"  # the other 16
    pieces = json.loads(
        Path(
            MAESTRO_PICK if smoke else INDEX / "maestro_direct_render.json"
        ).read_text()
    )
    if smoke:
        pieces = pieces[:1]
    elif stage1:
        pieces = pieces[:8]
    elif confirm:
        pieces = pieces[8:]
        assert len(pieces) == 16
    output = RESULTS / (
        "r1_direct_smoke.jsonl"
        if smoke
        else "r1_direct_stage1.jsonl"
        if stage1
        else "r1_direct_confirm.jsonl"
        if confirm
        else "r1_direct.jsonl"
    )
    done = (
        {
            (r["midi_filename"], r["font"])
            for r in map(json.loads, output.read_text().splitlines())
        }
        if output.exists()
        else set()
    )
    font_paths = fonts()
    models = {name: load(name) for name in ("kong", "edwards")}
    for i, piece in enumerate(pieces):
        instrument = pretty_midi.PrettyMIDI(
            str(MAESTRO / piece["midi_filename"])
        ).instruments[0]
        reference = np.array([[n.start, n.pitch] for n in instrument.notes], float)
        for font, path in font_paths.items():
            if (piece["midi_filename"], font) in done:
                continue
            started = time.monotonic()
            clean = render(path, instrument, 0)
            gain = min(1.0, 0.9 / max(np.abs(clean).max(), 1e-9))
            clean *= gain
            versions = {"clean": (clean, 1.0)}
            for cents in CENTS:
                versions[f"direct|{cents}"] = (
                    render(path, instrument, cents) * gain,
                    1.0,
                )
                for tool in TOOLS[1:]:
                    versions[f"{tool}|{cents}"] = transforms.pitch(
                        clean, SR, cents, tool
                    )
            row = {
                "midi_filename": piece["midi_filename"],
                "font": font,
                "gain": float(gain),
                "scores": {},
                "predictions": {},
            }
            for name, model in models.items():
                row["scores"][name], row["predictions"][name] = {}, {}
                for cond, (audio, scale) in versions.items():
                    assert (
                        np.isfinite(audio).all()
                        and abs(len(audio) - round(DUR * SR * scale)) <= 1
                    ), (cond, len(audio), scale)
                    pred = transcribe(model, audio)
                    row["scores"][name][cond] = f1(pred, reference, scale)
                    row["predictions"][name][cond] = {
                        "notes": pred.tolist(),
                        "scale": scale,
                    }
            with output.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"R1 {i + 1}/{len(pieces)} {font}, {time.monotonic() - started:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
