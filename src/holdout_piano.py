"""Held-out check of the main piano result, with pieces, conditions and analysis fixed first.

usage: python -I src/holdout_piano.py --select   (draw the pieces, write index/maestro_holdout.json, stop)
       python -I src/holdout_piano.py            (run on that list; resumes where it stopped)
       SMOKE=1 python -I src/holdout_piano.py    (first two pieces, to check the setup)

Claim under test, from the 30 pieces in results/piano_all*.jsonl (first 60 s, one random
sign per piece): Edwards et al.'s augmented model beats Kong's under a phase-vocoder pitch
shift of 10 cents by 10.7 onset-F1 points [9.1, 12.5], but by only 0.4 [0.2, 0.6] when the
same shift is made by resampling (no time-scale modification), and 0.5 [0.3, 0.8] with
signalsmith-stretch.

Fixed before running (commit index/maestro_holdout.json and this file before the run):
- pieces: 24 from the MAESTRO v3 test split, not in index/maestro_pick.json, at least 95 s
  long, drawn with seed 2027 from the list sorted by audio_filename
- shift per piece: |c| uniform in [1, 10] cents (same seed), made in both directions
- tools: librosa (phase vocoder; audiomentations' PitchShift default before 0.39),
  signalsmith, resample
- models: kong and edwards; first 90 s; onset-only F1 with 50 ms tolerance, as replicate.py
- primary endpoint: Edwards's advantage under librosa minus its advantage under resample,
  each averaged over both directions, with a 95% bootstrap interval over pieces. The claim
  holds if the interval lies above 0.
- secondary: the same with signalsmith in place of librosa; Edwards's advantage under
  resample alone (expected close to 0); each model's change under each tool.

Rows go to results/holdout_piano.jsonl, one per piece.
"""

import csv
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import INDEX, MAESTRO, MAESTRO_PICK, RESULTS  # noqa: E402

# audio, scoring and model packages are imported only for the run, so --select needs numpy

SR = 16000
DUR = 90
N_HOLDOUT = 24
SEED = 2027
TOOLS = ("librosa", "signalsmith", "resample")
LIST = f"{INDEX}/maestro_holdout.json"
SMOKE = os.environ.get("SMOKE") == "1"
OUT = f"{RESULTS}/holdout_piano{'_smoke' if SMOKE else ''}.jsonl"
B = 4000


def maestro_rows():
    """MAESTRO v3 metadata rows (maestro-v3.0.0.csv, or the .json, in the MAESTRO folder)."""
    for f in sorted(glob.glob(f"{MAESTRO}/maestro-v3*.csv")):
        return list(csv.DictReader(open(f, newline="")))
    for f in sorted(glob.glob(f"{MAESTRO}/maestro-v3*.json")):
        d = json.load(open(f))
        if isinstance(d, list):
            return d
        idx = list(d["audio_filename"])
        return [{k: d[k][i] for k in d} for i in idx]
    sys.exit(f"no maestro-v3*.csv or .json in {MAESTRO}")


def select():
    if os.path.exists(LIST):
        sys.exit(
            f"{LIST} exists; delete it to draw again (the list should be drawn once)"
        )
    used = {r["audio_filename"] for r in json.load(open(MAESTRO_PICK))}
    cand = sorted(
        (
            r
            for r in maestro_rows()
            if r["split"] == "test"
            and r["audio_filename"] not in used
            and float(r["duration"]) >= 95
        ),
        key=lambda r: r["audio_filename"],
    )
    rng = np.random.default_rng(SEED)
    chosen = [cand[i] for i in sorted(rng.choice(len(cand), N_HOLDOUT, replace=False))]
    out = [
        dict(
            audio_filename=r["audio_filename"],
            midi_filename=r["midi_filename"],
            year=str(r["year"]),
            title=r.get("canonical_title", ""),
            mag=round(float(rng.uniform(1, 10)), 4),
        )
        for r in chosen
    ]
    json.dump(out, open(LIST, "w"), indent=1)
    print(f"{len(cand)} candidates; wrote {len(out)} pieces to {LIST}")
    for r in out:
        print(f"  |c| {r['mag']:5.2f}  {r['audio_filename']}")


def f1(model, x, ref, t):
    """Onset F1 (%) of model on x against ref onsets scaled by t (replicate.py's scoring)."""
    e = model.transcribe(x.astype("float32"), None)["est_note_events"]
    on = np.array([n["onset_time"] for n in e])
    pi = np.array([n["midi_note"] for n in e])
    ok = (on >= 0) & (on < DUR - 1)
    ro, rp = ref[0] * t, ref[1]
    keep = ro < DUR - 1
    return mir_eval.transcription.precision_recall_f1_overlap(
        np.c_[ro[keep], ro[keep] + 0.1], librosa.midi_to_hz(rp[keep]),
        np.c_[on[ok], on[ok] + 0.1], librosa.midi_to_hz(pi[ok]),
        offset_ratio=None, onset_tolerance=0.05,
    )[2] * 100  # fmt: skip


def ci(d):
    d = np.asarray(d, float)
    idx = np.random.default_rng(0).integers(0, len(d), size=(B, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return d.mean(), lo, hi


def summary(rows):
    def chg(r, m, tl):
        return (r[m][f"{tl}|up"] + r[m][f"{tl}|down"]) / 2 - r[m]["clean"]

    print(
        f"\n{len(rows)} pieces; clean F1 Kong {np.mean([r['kong']['clean'] for r in rows]):.2f}, "
        f"Edwards {np.mean([r['edwards']['clean'] for r in rows]):.2f}"
    )
    adv = {}
    for tl in TOOLS:
        k = [chg(r, "kong", tl) for r in rows]
        e = [chg(r, "edwards", tl) for r in rows]
        adv[tl] = np.subtract(e, k)
        print(
            f"  {tl:12s} Kong {ci(k)[0]:+6.2f}  Edwards {ci(e)[0]:+6.2f}  "
            "Edwards advantage {:+6.2f} [{:+6.2f},{:+6.2f}]".format(*ci(adv[tl]))
        )
    m, lo, hi = ci(adv["librosa"] - adv["resample"])
    print(
        f"\nPRIMARY  advantage(librosa) - advantage(resample): {m:+.2f} [{lo:+.2f}, {hi:+.2f}]"
        f" -> claim {'holds' if lo > 0 else 'NOT supported'}"
    )
    m, lo, hi = ci(adv["signalsmith"] - adv["resample"])
    print(
        f"secondary advantage(signalsmith) - advantage(resample): {m:+.2f} [{lo:+.2f}, {hi:+.2f}]"
    )


if "--select" in sys.argv:
    select()
    sys.exit()
if not os.path.exists(LIST):
    sys.exit(f"no {LIST}: run with --select first, and commit the list before running")

import librosa  # noqa: E402
import mir_eval  # noqa: E402
import pretty_midi  # noqa: E402

import transforms  # noqa: E402
from piano_models import load  # noqa: E402

pieces = json.load(open(LIST))[: 2 if SMOKE else None]
models = {"kong": load("kong"), "edwards": load("edwards")}
done = (
    {r["audio_filename"] for r in map(json.loads, open(OUT))}
    if os.path.exists(OUT)
    else set()
)
spent = []
with open(OUT, "a") as fout:
    for p in pieces:
        if p["audio_filename"] in done:
            continue
        t0 = time.time()
        n = sorted(
            pretty_midi.PrettyMIDI(f"{MAESTRO}/{p['midi_filename']}")
            .instruments[0]
            .notes,
            key=lambda v: v.start,
        )
        ref = (np.array([v.start for v in n]), np.array([v.pitch for v in n]))
        x, _ = librosa.load(
            f"{MAESTRO}/{p['audio_filename']}", sr=SR, mono=True, duration=DUR + 3
        )
        row = {"audio_filename": p["audio_filename"], "mag": p["mag"]}
        for m in models:
            row[m] = {"clean": f1(models[m], x, ref, 1.0)}
        for tl in TOOLS:
            for name, c in (("up", p["mag"]), ("down", -p["mag"])):
                y, t = transforms.pitch(x, SR, c, tl)
                for m in models:
                    row[m][f"{tl}|{name}"] = f1(models[m], y, ref, t)
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        spent.append(time.time() - t0)
        left = len(pieces) - len(done) - len(spent)
        print(
            f"{p['audio_filename'][:60]}  |c| {p['mag']:.1f}  "
            + "  ".join(
                f"{m} clean {row[m]['clean']:.1f} vocoder "
                f"{(row[m]['librosa|up'] + row[m]['librosa|down']) / 2 - row[m]['clean']:+.1f}"
                for m in models
            )
            + f"  ({spent[-1]:.0f} s, about {np.mean(spent) * left / 60:.0f} min left)",
            flush=True,
        )

summary([json.loads(l) for l in open(OUT)])
