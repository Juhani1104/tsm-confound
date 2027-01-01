"""Experiment 31 on Modal: stage 1 (checks, a smoke run on random data, timings), stage 2
(datasets, calibration) and stage 3 (the registered run, then the test list once).

usage: modal run src/r16_modal.py --step check     GPU checks of the changes and the batch (L4)
       modal run src/r16_modal.py --step smoke     every arm, both networks, 2 seeds, 2 epochs (L4)
       modal run src/r16_modal.py --step bench     seconds per training step on L4, A10G and A100

Random data only: no dataset is downloaded. Every call has one container, no retries and a
timeout; the machine stops when the call returns. Results come back to results/ here.
"""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
DINO_ZIP = "https://github.com/facebookresearch/dinov2/archive/7764ea0f912e53c92e82eb78a2a1631e92725fc8.zip"
DINO_W = (
    "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("unzip", "wget")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        index_url="https://download.pytorch.org/whl/cu128",
    )  # fmt: skip
    .pip_install("numpy==2.2.6", "pillow==13.0.0", "scipy==1.18.1")
    .run_commands(
        "python -c \"import torch; torch.hub.load_state_dict_from_url('https://download.pytorch.org/models/resnet50-0676ba61.pth', check_hash=True)\"",  # fmt: skip
        f"mkdir -p /root/ext && cd /root/ext && wget -q -O d.zip {DINO_ZIP} && unzip -q d.zip && mv dinov2-7764ea0f912e53c92e82eb78a2a1631e92725fc8 dinov2 && rm d.zip",  # fmt: skip
        f"mkdir -p /root/.cache/torch/hub/checkpoints && wget -q -O /root/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth {DINO_W}",  # fmt: skip
        "sha256sum /root/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth",
    )
    .env({"OMP_NUM_THREADS": "1", "TSM_EXT": "/root/ext", "TSM_DATA": "/root/data"})
    .add_local_dir(ROOT / "src", "/root/src")
)
app = modal.App("tsm-r16", image=image)
vol = modal.Volume.from_name("tsm-r16", create_if_missing=True)
GPUS = ["L4", "A10G"]  # the first one free is used
LIMITS = dict(cpu=8, memory=32768, max_containers=1, retries=0)


def run(step, *args):
    import contextlib
    import io
    import os
    import subprocess
    import sys

    os.environ["SMOKE"] = "1"
    sys.path.insert(0, "/root/src")
    sha = subprocess.run(["sha256sum", "/root/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth"], capture_output=True, text=True).stdout.split()[0]  # fmt: skip
    assert sha.startswith("b938bf1b") and sha.endswith("60cd9"), f"DINOv2 weights differ from experiment 25: {sha}"  # fmt: skip
    import traceback

    import r16_grid as G

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            out = getattr(G, step)(*args)
    except BaseException:  # plain text, so the local side needs no numpy to read it
        raise RuntimeError(buf.getvalue() + "\n" + traceback.format_exc()) from None
    return buf.getvalue(), out


@app.function(gpu=GPUS, timeout=1200, **LIMITS)
def check():
    return run("check")[0]


@app.function(gpu=GPUS, timeout=3600, **LIMITS)
def smoke():
    text, path = run("smoke")
    return text, Path(path).read_bytes()


@app.function(gpu=GPUS, timeout=900, **LIMITS)
def bench(net: str, steps: int):
    return run("bench", net, steps)[1]


def run2(step, *args, smoke=False):
    """Stage 2 inside a container: data, checkpoints and results on the volume."""
    import contextlib
    import io
    import os
    import sys
    import traceback

    vol.reload()
    os.environ["TSM_DATA"] = "/vol/data"
    if smoke:
        os.environ["SMOKE"] = "1"
    for d in ("ckpt", "results"):
        Path(f"/vol/{d}").mkdir(parents=True, exist_ok=True)
        if not Path(f"/root/{d}").exists():
            os.symlink(f"/vol/{d}", f"/root/{d}")
    sys.path.insert(0, "/root/src")
    import r16_data as D
    import r16_grid as G

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            if (
                step == "fake"
            ):  # stage 2 code path on random data, in the stage-2 file format
                import json
                import pickle

                import numpy as np

                d = D.root("smoke") / "stage2"
                d.mkdir(parents=True, exist_ok=True)
                for part, n, sd in (("fit", 320, 2), ("cal", 200, 3)):
                    x, y, data = G.smoke_data(n, sd)
                    np.savez(d / f"{part}.npz", x=x, y=y, name=np.arange(n))
                    if part == "cal":
                        pickle.dump(data, open(d / "cal_orig.pkl", "wb"))
                (d / "done.json").write_text(json.dumps({"classes": G.h.CLASSES}))
                out = G.calibrate("smoke")
            elif step == "calibrate":
                out = G.calibrate(*args)
            elif step in ("fit_seed", "decode_test", "score_test"):
                out = getattr(G, step)(*args)
            else:
                out = getattr(D, step)(*args)
    except BaseException:
        raise RuntimeError(buf.getvalue() + "\n" + traceback.format_exc()) from None
    finally:
        vol.commit()
    import json

    return buf.getvalue(), json.loads(
        json.dumps(out, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    )


@app.function(volumes={"/vol": vol}, cpu=2, memory=4096, timeout=3 * 3600, max_containers=4, retries=0)  # fmt: skip
def download(name: str):
    return run2("download", name)


@app.function(volumes={"/vol": vol}, cpu=8, memory=65536, timeout=3 * 3600, max_containers=2, retries=0)  # fmt: skip
def prepare(name: str):
    return run2("prepare", name)


@app.function(volumes={"/vol": vol}, gpu=GPUS, cpu=8, memory=65536, timeout=8 * 3600, max_containers=3, retries=0)  # fmt: skip
def calibrate(name: str, smoke: bool = False):
    return run2("fake" if smoke else "calibrate", name, smoke=smoke)


# stage 3: the registered run, on one GPU type only (A10G), so that seeds differ only in their seed


@app.function(volumes={"/vol": vol}, gpu="A10G", cpu=4, memory=32768, timeout=8 * 3600, max_containers=12, retries=0)  # fmt: skip
def fit3(name: str, net: str, seed: int, smoke: bool = False):
    return run2("fit_seed", name, net, seed, smoke=smoke)


@app.function(volumes={"/vol": vol}, cpu=8, memory=32768, timeout=3 * 3600, max_containers=3, retries=0)  # fmt: skip
def decode3(name: str, smoke: bool = False):
    return run2("decode_test", name, smoke=smoke)


@app.function(volumes={"/vol": vol}, gpu="A10G", cpu=8, memory=65536, timeout=8 * 3600, max_containers=6, retries=0)  # fmt: skip
def score3(name: str, net: str, smoke: bool = False):
    text, out = run2("score_test", name, net, smoke=smoke)
    import os

    path = Path("/root/results") / out
    vol.reload()
    return text, os.path.basename(path), path.read_bytes()


@app.local_entrypoint()
def main(step: str, name: str = "", net: str = ""):
    import json

    if step == "check":
        print(check.remote())
    elif step == "smoke":
        text, npz = smoke.remote()
        (ROOT / "results" / "r16_smoke.npz").write_bytes(npz)
        (ROOT / "results" / "summary_r16_smoke.txt").write_text(text)
        print(text)
    elif step == "bench":
        rows = []
        for gpu in ("A10G", "A100"):
            for net in ("resnet50", "dinov2"):
                rows.append(bench.with_options(gpu=gpu).remote(net, 30))
                print(json.dumps(rows[-1]), flush=True)
        (ROOT / "results" / "r16_bench.json").write_text(json.dumps(rows, indent=1))
    elif step in ("download", "prepare"):
        text, out = (download if step == "download" else prepare).remote(name)
        print(text, out)
    elif step in ("train3", "test3"):
        is_smoke = name == "smoke"
        names = ("smoke",) if is_smoke else ("food101", "dtd", "caltech256")
        nets, seeds = (
            tuple(net.split(",")) if net else ("resnet50", "dinov2"),
            ((100, 101) if is_smoke else (100, 101, 102, 103, 104)),
        )
        if step == "train3":
            jobs = [(n, net, s, is_smoke) for n in names for net in nets for s in seeds]
            print(
                f"{len(jobs)} jobs of 7 arms each; networks already saved are skipped",
                flush=True,
            )
            for text, _gate in fit3.starmap(jobs, return_exceptions=False):
                print(text.strip().splitlines()[-1], flush=True)
        else:
            for n in names:
                print(n, decode3.remote(n, is_smoke)[1], flush=True)
            for _text, fname, blob in score3.starmap(
                [(n, net, is_smoke) for n in names for net in nets]
            ):
                (ROOT / "results" / fname).write_bytes(blob)
                print("saved", fname, flush=True)
    elif step == "calibrate":
        text, out = calibrate.remote(name, name == "smoke")
        print(text)
        (ROOT / "results" / f"summary_r16_stage2_{name}.txt").write_text(text)
    else:
        raise SystemExit(f"unknown step {step}")
