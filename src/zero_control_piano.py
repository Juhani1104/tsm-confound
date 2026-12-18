"""Small-shift and paired-direction controls for the piano replication (experiment 03).

usage: python -I src/zero_control_piano.py [N_PIECES]
       PIANO_MODEL=edwards SHIFTS=one,mag python -I src/zero_control_piano.py
       SMOKE=1 ... python -I src/zero_control_piano.py      (one piece, to check the setup)

PIANO_MODEL  kong (default) or edwards: Kong et al.'s released model, or Edwards et al.'s
             model retrained with their augmentation pipeline (piano_models.py)
SHIFTS       which shifts each tool makes, comma separated (default zero,mag):
               zero  0 cents. Every tool returned its input almost unchanged here (SNR
                     80 dB or more, signalsmith about 40 dB), so this does not isolate
                     the tool; kept for the first Kong run
               one   +1 and -1 cent: musically negligible, but the tool does process
               mag   +|c| and -|c|, |c| the magnitude replicate.py drew for the piece

Every piece gets both directions of each shift, so the two directions are compared on
the same pieces. Same 30 pieces, 90 s excerpts, Studio MAESTRO lags and onset F1 (50 ms)
as replicate.py, and all six tools from transforms.py.

Rows go to results/zero_control_piano<suffix>.jsonl, one per piece and dataset, and the
run resumes where it stopped; the suffix is empty for Kong with zero,mag (the first run)
and otherwise names the model and shifts, e.g. _edwards_one_mag. The model's notes go to
the matching _notes.jsonl for offline rescoring. A 0-cent version also records how far
the output is from the input (length ratio, max abs difference, SNR in dB).
Keys: '<tool>|zero', '<tool>|up' and '<tool>|down' (mag), '<tool>|one_up' and
'<tool>|one_down' (one), '<tool>|identity' (zero only).
"""

import json
import os
import sys
import time

import librosa
import mir_eval
import numpy as np
import pretty_midi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transforms  # noqa: E402
from paths import (  # noqa: E402
    MAESTRO,
    MAESTRO_PICK,
    RESULTS,
    STUDIO_LAGS,
    STUDIO_MAESTRO,
    STUDIO_PICK,
)
from piano_models import load  # noqa: E402

SR = 16000
DUR = 90
SMOKE = os.environ.get("SMOKE") == "1"
N = 1 if SMOKE else (int(sys.argv[1]) if len(sys.argv) > 1 else 30)
TOOLS = transforms.TOOLS
MODEL = os.environ.get("PIANO_MODEL", "kong")
SHIFTS = os.environ.get("SHIFTS", "zero,mag").replace(" ", "").split(",")
assert MODEL in ("kong", "edwards"), MODEL
assert SHIFTS and set(SHIFTS) <= {"zero", "one", "mag"}, SHIFTS
SUFFIX = (
    ""
    if (MODEL, SHIFTS) == ("kong", ["zero", "mag"])
    else f"_{MODEL}_{'_'.join(SHIFTS)}"
)
TAG = SUFFIX + ("_smoke" if SMOKE else "")
OUT = f"{RESULTS}/zero_control_piano{TAG}.jsonl"
NOTES = f"{RESULTS}/zero_control_piano{TAG}_notes.jsonl"

model = load(MODEL)
pick = json.load(open(MAESTRO_PICK))
studio = json.load(open(STUDIO_PICK))
lags = {int(k): v for k, v in json.load(open(STUDIO_LAGS)).items()}
# replicate.py's draws: one uniform shift per piece, in piece order, nothing else on this rng
rng = np.random.default_rng(0)
mags = [abs(float(rng.uniform(-10, 10))) for _ in pick]


def versions(k):
    """(key suffix, cents) for every shift this run makes on piece k."""
    out = []
    if "zero" in SHIFTS:
        out.append(("zero", 0.0))
    if "one" in SHIFTS:
        out += [("one_up", 1.0), ("one_down", -1.0)]
    if "mag" in SHIFTS:
        out += [("up", mags[k]), ("down", -mags[k])]
    return out


def f1(x, ref, t, lag, keep_notes):
    """Onset F1 (%) of the model on x against ref onsets scaled by t, predictions moved by
    lag. Identical to replicate.py's f1, and appends the (onset, pitch) pairs to keep_notes."""
    e = model.transcribe(x.astype("float32"), None)["est_note_events"]
    on = np.array([n["onset_time"] for n in e]) - lag
    pi = np.array([n["midi_note"] for n in e])
    keep_notes += [[round(float(a), 4), int(b)] for a, b in zip(on, pi)]
    ok = (on >= 0) & (on < DUR - 1)
    ro, rp = ref[0] * t, ref[1]
    keep = ro < DUR - 1
    return mir_eval.transcription.precision_recall_f1_overlap(
        np.c_[ro[keep], ro[keep] + 0.1], librosa.midi_to_hz(rp[keep]),
        np.c_[on[ok], on[ok] + 0.1], librosa.midi_to_hz(pi[ok]),
        offset_ratio=None, onset_tolerance=0.05,
    )[2] * 100  # fmt: skip


def distance(x, y):
    """How far y is from x: length ratio, max abs difference and SNR (dB) on the common span."""
    n = min(len(x), len(y))
    d = y[:n].astype(np.float64) - x[:n]
    snr = 10 * np.log10(
        np.sum(x[:n].astype(np.float64) ** 2) / max(np.sum(d**2), 1e-30)
    )
    return {
        "len_ratio": round(len(y) / len(x), 6),
        "max_abs": float(np.abs(d).max()),
        "snr_db": round(float(snr), 2),
    }


print(f"model {MODEL}, shifts {SHIFTS}, writing {OUT}", flush=True)
done = set()
if os.path.exists(OUT):
    done = {(r["dataset"], r["piece"]) for r in map(json.loads, open(OUT))}
print(f"{len(done)} rows already in {OUT}", flush=True)
todo = 2 * N - len(done)
spent = []

with open(OUT, "a") as fout, open(NOTES, "a") as fnotes:
    for k, r in enumerate(pick[:N]):
        n = sorted(
            pretty_midi.PrettyMIDI(f"{MAESTRO}/{r['midi_filename']}")
            .instruments[0]
            .notes,
            key=lambda v: v.start,
        )
        ref = (np.array([v.start for v in n]), np.array([v.pitch for v in n]))
        for ds, path, lag in (
            ("maestro", f"{MAESTRO}/{r['audio_filename']}", 0.0),
            ("studio", f"{STUDIO_MAESTRO}/{os.path.basename(studio[k])}", lags[k]),
        ):
            if (ds, k) in done:
                continue
            t0 = time.time()
            x, _ = librosa.load(path, sr=SR, mono=True, duration=DUR + 3)
            row = {
                "dataset": ds,
                "piece": k,
                "year": r["year"],
                "mag": round(mags[k], 4),
                "model": MODEL,
            }
            notes = {"dataset": ds, "piece": k, "lag": lag, "model": MODEL}
            est = []
            row["clean"] = f1(x, ref, 1.0, lag, est)
            notes["clean"] = {"scale": 1.0, "notes": est}
            for tool in TOOLS:
                for name, c in versions(k):
                    y, t = transforms.pitch(x, SR, c, tool)
                    est = []
                    row[f"{tool}|{name}"] = f1(y, ref, t, lag * t, est)
                    notes[f"{tool}|{name}"] = {"scale": t, "cents": c, "notes": est}
                    if name == "zero":
                        row[f"{tool}|identity"] = distance(x, y)
            fout.write(json.dumps(row) + "\n")
            fout.flush()
            fnotes.write(json.dumps(notes) + "\n")
            fnotes.flush()
            print(
                ds,
                k,
                f"|c| {mags[k]:.1f}",
                f"clean {row['clean']:.2f}",
                " ".join(
                    f"{tl} "
                    + "/".join(
                        f"{row[f'{tl}|{nm}'] - row['clean']:+.1f}"
                        for nm, _ in versions(k)
                    )
                    for tl in TOOLS
                ),
                f"({time.time() - t0:.0f} s)",
                flush=True,
            )
            spent.append(time.time() - t0)
            print(
                f"  {np.mean(spent):.0f} s per recording, about "
                f"{np.mean(spent) * (todo - len(spent)) / 60:.0f} min left; "
                f"all 60 recordings would take about {np.mean(spent) * 60 / 60:.0f} min",
                flush=True,
            )
print("done; summarise with: python -I src/analyze_models_piano.py", flush=True)
