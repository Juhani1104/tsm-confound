"""Analyze R1, R2 and the R3 feasibility batch; all intervals paired by source."""

# ruff: noqa: B023 (every closure here is called inside the loop pass that makes it)
import argparse
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEED = 20261220
B = 20000


def ci(values):
    values = np.asarray(values, float)
    index = np.random.default_rng(SEED).integers(len(values), size=(B, len(values)))
    lo, hi = np.quantile(values[index].mean(1), [0.025, 0.975])
    return f"{values.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def grouped_mean(rows, key, measure):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row[key]].append(measure(row))
    return np.array([np.mean(groups[group]) for group in sorted(groups)])


def r1(path):
    rows = read(path)
    groups = collections.Counter(row["midi_filename"] for row in rows)
    assert all(v == 2 for v in groups.values())
    assert len({(r["midi_filename"], r["font"]) for r in rows}) == len(rows)
    print(f"R1 {len(groups)} pieces, {len(rows)} piece/font pairs")
    for m in ("kong", "edwards"):
        print(
            m,
            "clean",
            ci(grouped_mean(rows, "midi_filename", lambda r: r["scores"][m]["clean"])),
        )
        for mag in (10, 1):
            for tool in ("direct", "librosa", "signalsmith", "resample"):

                def gain(row):
                    s = row["scores"][m]
                    return (s[f"{tool}|{mag}"] + s[f"{tool}|{-mag}"]) / 2 - s["clean"]

                print(
                    m,
                    mag,
                    tool,
                    "change",
                    ci(grouped_mean(rows, "midi_filename", gain)),
                )

    def advantage(r, tool, mag):
        def change(m):
            s = r["scores"][m]
            return (s[f"{tool}|{mag}"] + s[f"{tool}|{-mag}"]) / 2 - s["clean"]

        return change("edwards") - change("kong")

    for mag in (10, 1):
        for tool in ("direct", "librosa", "signalsmith", "resample"):
            print(
                "Edwards advantage",
                mag,
                tool,
                ci(
                    grouped_mean(
                        rows, "midi_filename", lambda r: advantage(r, tool, mag)
                    )
                ),
            )
        print(
            "PRIMARY" if mag == 10 else "Secondary",
            mag,
            "Librosa minus direct advantage",
            ci(
                grouped_mean(
                    rows,
                    "midi_filename",
                    lambda r: (
                        advantage(r, "librosa", mag) - advantage(r, "direct", mag)
                    ),
                )
            ),
        )
    for font in ("fluid", "tim"):
        subset = [r for r in rows if r["font"] == font]
        print(
            font,
            "10c interaction",
            ci(
                grouped_mean(
                    subset,
                    "midi_filename",
                    lambda r: advantage(r, "librosa", 10) - advantage(r, "direct", 10),
                )
            ),
        )


def r2(path):
    rows = read(path)
    groups = collections.Counter(row["audio_filename"] for row in rows)
    assert all(v == 2 for v in groups.values())
    print(f"R2 {len(groups)} pieces, {len(rows)} piece/shift pairs")
    gains = []
    clean_scores = []
    raw_scores = []
    for model in ("kong", "edwards"):

        def score(row, tool, field):
            return row["scores"][model][tool][field]

        raw = grouped_mean(
            rows, "audio_filename", lambda r: score(r, "rubberband", "raw")
        )
        aligned = grouped_mean(
            rows, "audio_filename", lambda r: score(r, "rubberband", "aligned")
        )
        small = grouped_mean(
            rows, "audio_filename", lambda r: score(r, "rbsmall", "raw")
        )
        clean = grouped_mean(rows, "audio_filename", lambda r: r["clean"][model])
        gain = aligned - raw
        gains.append(gain)
        raw_scores.append(raw)
        clean_scores.append(clean)
        print(
            model,
            "clean",
            ci(clean),
            "raw",
            ci(raw),
            "aligned",
            ci(aligned),
            "small",
            ci(small),
            "recovered",
            ci(gain),
        )
        print(
            model,
            "fraction of mean clean–raw gap recovered",
            gain.mean() / (clean - raw).mean(),
        )
    print("PRIMARY aligned minus nominal F1", ci(np.mean(gains, axis=0)))
    print(
        "Burst lag mean absolute error (ms)",
        ci(grouped_mean(rows, "audio_filename", lambda r: r["burst"]["mae_ms"])),
    )


def r3(path):
    all_rows = read(path)
    rows = [r for r in all_rows if "excluded" not in r]
    assert len({r["id"] for r in all_rows}) == len(all_rows)
    print(f"R3 {len(rows)} evaluated tracks; {len(all_rows) - len(rows)} excluded")
    for r in all_rows:
        if "excluded" in r:
            print(r["id"], r["excluded"])
    for model in ("ast", "panns"):

        def correct(r, arm, cond):
            return float(r["predictions"][model][arm][cond] == r["label"])

        def accuracy(arm, tool):
            return np.array(
                [
                    (correct(r, arm, f"{tool}|-1") + correct(r, arm, f"{tool}|1")) / 2
                    for r in rows
                ]
            )

        for arm in ("none", "librosa", "torchaudio"):
            print(
                model,
                arm,
                "clean",
                ci(100 * np.array([correct(r, arm, "clean") for r in rows])),
                "test Librosa",
                ci(100 * accuracy(arm, "librosa")),
                "test Torchaudio",
                ci(100 * accuracy(arm, "torchaudio")),
            )
        left = 100 * (
            accuracy("librosa", "librosa") - accuracy("torchaudio", "librosa")
        )
        right = 100 * (
            accuracy("librosa", "torchaudio") - accuracy("torchaudio", "torchaudio")
        )
        print(
            model,
            "Librosa train minus Torchaudio train, test Librosa",
            ci(left),
            "test Torchaudio",
            ci(right),
            "PRIMARY interaction" if model == "ast" else "secondary interaction",
            ci(left - right),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=("r1", "r2", "r3"))
    ap.add_argument("path")
    args = ap.parse_args()
    {"r1": r1, "r2": r2, "r3": r3}[args.experiment](args.path)
