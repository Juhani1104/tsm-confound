"""Experiment 32: tests of the run's guards, locally (CPU), with fake networks and random data.

usage: python -I src/r17_guardtest.py

The GPU parts (h.load, h.predict, h.fit, CUDA tensors) are replaced by fakes; everything else is
the code that runs on Modal. Each test prints PASS or raises. Checks:
  1. stage 2 fails, and saves its diagnostics and a failed record, when ResNet-50's replay
     disagrees on one image; training then refuses to start. DINOv2's replay differing on three
     images is reported in each direction and does not stop it (amendment 1). A scoring path
     that differs from a direct prediction on one (seed, image) stops it. Every run keeps its
     own timestamped record;
  2. a failed gate makes the job fail; test scoring refuses while any of the 30 gates is missing;
  3. a rerun does not retrain a saved network, does not reset its saved counts, and the replay
     uses a new folder each time;
  4. the gate counts images: 10 points below passes, one image more fails;
  5. the report script runs on six score files and refuses another test list.
"""

import json
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

import r17_analysis as A
import r17_zoom as Z

WRONG = {}  # file path -> how many calibration images the fake network gets wrong


def fake_load(files):
    return [Path(f) for f in files]


def fake_predict(nets, x, y):
    out = np.ones((len(nets), len(x)), bool)
    for i, f in enumerate(nets):
        out[i, : WRONG.get(str(f), 0)] = False
    return out, None


def fake_fit(xs, yy, seed, make_batch, f):
    Z.STATS["zoom_in_reference"] += 7  # as if batches had been drawn
    torch.save({"w": torch.ones(1)}, f)


def setup(tmp):
    Z.CKPT, Z.CKPT31 = tmp / "ckpt17", tmp / "ckpt31"
    Z.RESULTS = tmp / "results"
    Z.RESULTS.mkdir(parents=True)
    Z.h.load, Z.h.predict, Z.h.fit, Z.h.shrink = (
        fake_load,
        fake_predict,
        fake_fit,
        Z._shrink,
    )
    Z.G.use = lambda net: None
    torch.Tensor.cuda = lambda self, *a, **k: self  # labels move to "cuda": stay on CPU
    gen = torch.Generator
    torch.Generator = lambda device="cpu": gen(
        "cpu"
    )  # the training loop's CUDA generators
    big, y, data = Z.G.smoke_data(40, 3)
    roots = {}
    for d in Z.DATASETS:
        root = tmp / "data" / d
        (root / "stage2").mkdir(parents=True)
        np.savez(root / "stage2" / "cal.npz", x=big, y=y)
        np.savez(root / "stage2" / "fit.npz", x=big, y=y)
        pickle.dump(data, open(root / "stage2" / "cal_orig.pkl", "wb"))
        (root / "lists.json").write_text(json.dumps({"test": [[f"t{i}", 0] for i in range(10)]}))  # fmt: skip
        (Z.CKPT31 / d).mkdir(parents=True)
        for n in Z.G.NETS:
            for sd in Z.SEEDS:
                torch.save({"w": torch.ones(1)}, Z.CKPT31 / d / f"{n}_none_s{sd}.pt")
                (Z.CKPT31 / d / f"gate_{n}_s{sd}.json").write_text(json.dumps({"clean_cal": {"none": 100.0}}))  # fmt: skip
        roots[d] = root
    Z.G.setup = lambda name: roots[name]
    return roots


def expect_exit(fn, *args, needle=""):
    try:
        fn(*args)
    except SystemExit as e:
        assert needle in str(e), (needle, str(e))
        return str(e)
    raise AssertionError(f"{fn.__name__}{args} did not stop")


def test_stage2_and_training(tmp):
    # the replay gets one calibration image wrong: stage 2 must fail, with its diagnostics saved
    real_train = Z.train

    def replay_train(x, y, net, seeds=Z.SEEDS, arms=Z.NEW, ckpt=Z.CKPT):
        real_train(x, y, net, seeds, arms, ckpt)
        WRONG[str(ckpt / f"{net}_none_s100.pt")] = 1 if net == "resnet50" else 0

    Z.train = replay_train
    msg = expect_exit(
        Z.stage2, "dtd", needle="replay resnet50: 1 calibration images differ"
    )
    Z.train = real_train
    rec = json.loads((Z.CKPT / "stage2" / "dtd.json").read_text())
    assert rec["pass"] is False and rec["replay_disagreements"] == {"resnet50": 1, "dinov2": 0}, rec  # fmt: skip
    assert rec["clean_path_mismatch"] == {"resnet50": 0, "dinov2": 0}, rec
    assert (Z.RESULTS / "summary_r17_stage2_dtd.txt").exists()
    # training refuses to start: stage 2 has not passed
    expect_exit(Z.fit_seed, "food101", "resnet50", 100, needle="train refused")
    WRONG.clear()
    print(f"PASS stage 2: ResNet-50's replay differing on one image stops it ({msg[:60]}...), its record says failed, and training refuses to start")  # fmt: skip

    # DINOv2's replay wrong on 3 images that experiment 31's network gets right: reported only
    time.sleep(1.1)

    def replay_train_dino(x, y, net, seeds=Z.SEEDS, arms=Z.NEW, ckpt=Z.CKPT):
        real_train(x, y, net, seeds, arms, ckpt)
        WRONG[str(ckpt / f"{net}_none_s100.pt")] = 3 if net == "dinov2" else 0

    Z.train = replay_train_dino
    out = Z.stage2("dtd")
    Z.train = real_train
    sp = out["replay_split"]["dinov2"]
    assert out["pass"] and out["replay_disagreements"] == {
        "resnet50": 0,
        "dinov2": 3,
    }, out
    assert sp["right only for experiment 31's network"] == 3 and sp["right only for the replay"] == 0, sp  # fmt: skip
    assert sp["accuracy, replay minus experiment 31 (points)"] == -7.5 and sp["gated"] is False, sp  # fmt: skip
    WRONG.clear()
    print("PASS stage 2: DINOv2's replay differing on 3 images is reported (3 and 0 by direction, -7.5 points) and does not stop it")  # fmt: skip

    # the scoring path differs from a direct prediction on one (seed, image): stops
    time.sleep(1.1)
    real_score = Z.score

    def bad_score(*a, **k):
        r = real_score(*a, **k)
        key = A.key("dtd", "dinov2", 1, "clean")
        if key in r:
            r[key] = r[key].copy()
            r[key][2, 0, 5] = ~r[key][2, 0, 5]
        return r

    Z.score = bad_score
    expect_exit(Z.stage2, "dtd", needle="dinov2: the scoring path differs from a direct prediction on 1")  # fmt: skip
    Z.score = real_score
    runs = list((Z.CKPT / "stage2" / "runs").glob("dtd_*.json"))
    assert len(runs) == 3, runs
    print("PASS stage 2: a scoring path differing from a direct prediction on one (seed, image) stops it; each of the 3 runs kept its own record")  # fmt: skip


def test_gates_and_testing(tmp):
    for d in Z.DATASETS:
        (Z.CKPT / "stage2").mkdir(parents=True, exist_ok=True)
        hashes = {f"{n}_none_s{sd}": __import__("hashlib").sha256((Z.CKPT31 / d / f"{n}_none_s{sd}.pt").read_bytes()).hexdigest() for n in Z.G.NETS for sd in Z.SEEDS}  # fmt: skip
        (Z.CKPT / "stage2" / f"{d}.json").write_text(
            json.dumps({"pass": True, "hash": hashes})
        )
    # a gate that fails makes the job fail; one that passes returns
    WRONG[str(Z.CKPT / "food101" / "resnet50_lowpass_s100.pt")] = (
        5  # 5 of 40 wrong: 12.5 points below
    )
    expect_exit(Z.fit_seed, "food101", "resnet50", 100, needle="gate failed")
    WRONG[str(Z.CKPT / "food101" / "resnet50_lowpass_s101.pt")] = (
        4  # 4 of 40: exactly 10 points: passes
    )
    g = Z.fit_seed("food101", "resnet50", 101)
    assert g["pass"] and g["correct"]["lowpass"] == 36, g
    # test scoring: only DTD's gates exist -> refused before any test image is read
    for n in Z.G.NETS:
        for sd in Z.SEEDS:
            Z.fit_seed("dtd", n, sd)
    expect_exit(Z.score_test, "dtd", "resnet50", needle="test refused")
    # and a reused network that changed after stage 2 is refused too
    for d in ("food101", "caltech256"):
        for n in Z.G.NETS:
            for sd in Z.SEEDS:
                if not (d == "food101" and n == "resnet50" and sd == 100):
                    Z.fit_seed(d, n, sd)
    WRONG.pop(str(Z.CKPT / "food101" / "resnet50_lowpass_s100.pt"))
    Z.fit_seed("food101", "resnet50", 100)
    Z.preflight("test")
    torch.save({"w": torch.zeros(1)}, Z.CKPT31 / "caltech256" / "dinov2_none_s104.pt")
    expect_exit(Z.preflight, "test", needle="reused none missing or changed")
    WRONG.clear()
    print("PASS gates: a failed gate stops its job; exactly 10 points below passes; test scoring is refused with 20 gates missing, and when a reused network changed after stage 2")  # fmt: skip


def test_reruns(tmp):
    d = Z.CKPT / "food101"
    st = json.loads((d / "resnet50_reference_s101.stats.json").read_text())
    assert st["zoom_in_reference"] == 7, st
    calls = []
    Z.h.fit = lambda *a: calls.append(a)
    g = Z.fit_seed("food101", "resnet50", 101)  # a rerun: every network exists
    assert not calls, "a saved network was retrained"
    assert g["stats"]["reference"]["zoom_in_reference"] == 7, g["stats"]
    Z.h.fit = fake_fit
    # two stage 2 runs on DTD use two replay folders
    Z.CKPT.joinpath("stage2", "dtd.json").unlink()
    Z.stage2("dtd")
    time.sleep(1.1)
    Z.stage2("dtd")
    runs = sorted(p.name for p in (Z.CKPT / "replay" / "dtd").iterdir())
    assert len(runs) >= 5, runs  # the three runs of test 1 and these two
    assert len(list((Z.CKPT / "stage2" / "runs").glob("dtd_*.json"))) == 5
    print(f"PASS reruns: no saved network is retrained, its counts survive the rerun, and each stage 2 replay trains in a new folder ({len(runs)} folders)")  # fmt: skip


def test_count_boundary():
    n, none = 3939, 2683
    assert 10 * (none - 2289) > n  # 10.0025 points below: fails
    assert 10 * (none - 2290) <= n  # 9.99746 points below: passes
    print("PASS boundary: with 3,939 images, 2,683 against 2,289 fails (10.0025 points) and against 2,290 passes")  # fmt: skip


def test_report(tmp):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import r17_report as R
    import r17_selftest as T

    rng = np.random.default_rng(1)
    s = T.synth(rng, T.planted, n=120, datasets=R.DATASETS)
    R.RESULTS = tmp / "report"
    R.RESULTS.mkdir()
    for d in R.DATASETS:
        for n in R.NETS:
            np.savez(R.RESULTS / f"r17_test_{d}_{n}.npz", **{k: v for k, v in s.items() if k.startswith(f"{d}|{n}|") or k.startswith(f"meta|{d}|")})  # fmt: skip
        (R.RESULTS / f"summary_r17_stage2_{d}.txt").write_text(json.dumps({"test_sha256": A.test_sha([f"{d}_{i}" for i in range(120)]), "n_test": 120}))  # fmt: skip
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        R.main(draws=300)
    assert "Step 1: zoom out 0.25" in buf.getvalue()
    (R.RESULTS / "summary_r17_stage2_dtd.txt").write_text(json.dumps({"test_sha256": "0" * 64, "n_test": 120}))  # fmt: skip
    try:
        R.main(draws=300)
        raise AssertionError("another test list was accepted")
    except ValueError:
        pass
    print("PASS report: src/r17_report.py reports six score files and refuses scores made on another test list")  # fmt: skip


if __name__ == "__main__":
    tmp = Path(tempfile.mkdtemp(prefix="r17_guards_"))
    setup(tmp)
    test_stage2_and_training(tmp)
    test_gates_and_testing(tmp)
    test_reruns(tmp)
    test_count_boundary()
    test_report(tmp)
    print("ALL GUARD TESTS PASSED")
