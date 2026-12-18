"""Standalone check of the Rubber Band timing drift, written without any tsm-confound code.

usage: python -I rb_repro.py

Needs numpy and pedalboard; pylibrb is optional (for the block-size comparison).

A click train (decaying 440 Hz bursts every 0.37 s, 60 s) goes through each condition.
For every burst we find where it lands in the output with two independent estimators
and subtract where it should land (its input time, divided by the tempo factor):

  onset  first sample whose 1 ms envelope reaches half the local peak
  xcorr  peak of the cross-correlation between the output envelope and the burst's own
         envelope

The bursts are periodic, so a lag of more than half their 0.37 s spacing could be
confused with the neighbouring burst. The drift is slow (a few ms per second, about 1 ms
from one burst to the next), so each burst is searched within +-150 ms of the lag found
for the previous one, starting from 0. This follows the lag however large it grows.

Each estimator can have a small constant bias, so what matters is whether the lag
changes over time. A known 10 ms delay is the measurement control: both estimators
should report about +10 ms everywhere.

Conditions:
  pedalboard.time_stretch with its defaults (R3 'finer' engine, offline, blocks of
  getProcessSizeLimit() = 524288 frames), at 16 kHz pitch shifts and 44.1 kHz tempo
  changes; the same with high_quality=False (R2 'faster' engine); and, through pylibrb,
  pedalboard's R3 options with process() blocks of 4096, 65536 and 524288 frames.
"""

import time

import numpy as np
import pedalboard

try:
    import pylibrb
except ImportError:
    pylibrb = None

DUR = 60.0
MARKS = (5, 15, 30, 45, 55)


def clicks(sr, dur=DUR, period=0.37):
    """Click train, burst start times (s) and one burst."""
    t0 = np.arange(0.5, dur - 1.0, period)
    n = np.arange(int(0.12 * sr))
    b = (np.sin(2 * np.pi * 440 * n / sr) * np.exp(-n / (0.03 * sr))).astype(np.float32)
    x = np.zeros(int(dur * sr), np.float32)
    for t in t0:
        i = int(round(t * sr))
        x[i : i + len(b)] += 0.5 * b
    return x, t0, b


def envelope(y, sr):
    k = max(1, int(round(0.001 * sr)))
    return np.convolve(np.abs(y), np.ones(k) / k, "same")


def lags(y, sr, expected, burst):
    """Per-burst lag (ms) by the onset and xcorr estimators."""
    env, tmpl = envelope(y, sr), envelope(burst, sr)
    tmpl = tmpl - tmpl.mean()
    on, xc = [], []
    prev = 0.0
    for t in expected:
        # lags prev-150..prev+150 ms; the window adds the burst length so xcorr reaches the
        # top of that range, and it ends before the next burst (0.37 s later) starts
        c0 = t + prev
        lo, hi = max(int((c0 - 0.15) * sr), 0), int((c0 + 0.15) * sr) + len(tmpl)
        seg = env[lo:hi]
        if len(seg) < len(tmpl) or seg.max() <= 0:
            on.append(np.nan)
            xc.append(np.nan)
            continue
        on.append((lo + np.argmax(seg >= 0.5 * seg.max())) / sr - t)
        c = np.correlate(seg - seg.mean(), tmpl, "valid")
        xc.append((lo + np.argmax(c)) / sr - t)
        prev = on[-1]
    return 1000 * np.array(on), 1000 * np.array(xc)


def rubberband(x, sr, time_ratio, pitch_scale, block):
    """pedalboard's offline R3 options through pylibrb, study in 2048-frame blocks as
    pedalboard does, process() in `block`-frame blocks."""
    O = pylibrb.Option
    opts = (O.PROCESS_OFFLINE | O.THREADING_NEVER | O.CHANNELS_TOGETHER | O.PitchHighQuality
            | O.ENGINE_FINER | O.TRANSIENTS_CRISP | O.DETECTOR_COMPOUND | O.FORMANT_PRESERVED)  # fmt: skip
    st = pylibrb.RubberBandStretcher(int(sr), 1, opts, time_ratio, pitch_scale)
    st.set_logging_level(0)
    a = x[None]
    st.set_expected_input_duration(len(x))
    st.set_max_process_size(block)
    for i in range(0, len(x), 2048):
        st.study(np.ascontiguousarray(a[:, i : i + 2048]), final=i + 2048 >= len(x))
    out = []
    for i in range(0, len(x), block):
        st.process(np.ascontiguousarray(a[:, i : i + block]), final=i + block >= len(x))
        out.append(st.retrieve_available()[0])
    while not st.is_done():
        out.append(st.retrieve_available()[0])
    ev = st.engine_version
    return np.concatenate(out).astype(np.float32), ev() if callable(ev) else ev


def report(name, y, x, sr, t0, burst, factor=1.0):
    expected = t0 / factor
    on, xc = lags(y, sr, expected, burst)
    # the bursts nearest to MARKS seconds of output (a faster tempo ends sooner)
    k = np.minimum(np.searchsorted(expected, MARKS), len(expected) - 1)
    ok = np.isfinite(on)
    slope = np.polyfit(expected[ok], on[ok], 1)[0] if ok.sum() > 2 else np.nan
    print(
        f"{name:44s} len {len(y) / len(x) * factor:.4f} | onset "
        + " ".join(f"{expected[j]:.0f}s:{on[j]:+6.1f}" for j in k)
        + " | xcorr "
        + " ".join(f"{expected[j]:.0f}s:{xc[j]:+6.1f}" for j in k)
        + f" | max|onset-xcorr| {np.nanmax(np.abs(on - xc)):.1f} | slope {slope:+.2f} ms/s",
        flush=True,
    )


print(
    f"numpy {np.__version__}, pedalboard {pedalboard.__version__}, "
    f"pylibrb {'not installed' if pylibrb is None else getattr(pylibrb, '__version__', 'installed')}"
)
print("lags in ms at the given input times; len is output length / expected length\n")

for sr in (16000, 44100):
    x, t0, burst = clicks(sr)
    print(f"--- {sr} Hz, {DUR:.0f} s click train, {len(t0)} bursts")
    d = int(round(0.010 * sr))
    report(
        "control: input delayed by 10 ms",
        np.r_[np.zeros(d, np.float32), x][: len(x)],
        x,
        sr,
        t0,
        burst,
    )
    report("control: input unchanged", x, x, sr, t0, burst)
    if sr == 16000:
        changes = [
            ("pitch +10 cents", 10, 1.0),
            ("pitch +50 cents", 50, 1.0),
            ("pitch -50 cents", -50, 1.0),
        ]
    else:
        changes = [("tempo x1.08", 0, 1.08), ("tempo x0.88", 0, 0.88)]
    for label, cents, f in changes:
        for hq, eng in ((True, "R3"), (False, "R2")):
            t = time.time()
            y = pedalboard.time_stretch(
                x[None],
                sr,
                stretch_factor=f,
                pitch_shift_in_semitones=cents / 100,
                high_quality=hq,
            )[0]
            report(
                f"pedalboard {eng} {label} ({time.time() - t:.0f} s)",
                y,
                x,
                sr,
                t0,
                burst,
                f,
            )
        if pylibrb is not None:
            for block in (4096, 65536, 524288):
                y, ev = rubberband(x, sr, 1 / f, 2 ** (cents / 1200), block)
                report(f"pylibrb R{ev} block {block} {label}", y, x, sr, t0, burst, f)
    print()
