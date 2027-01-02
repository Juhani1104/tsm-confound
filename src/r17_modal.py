"""Experiment 32 on Modal: stage 1 (GPU checks and a smoke run on random data), stage 2
(calibration only) and stage 3 (the registered run, then the test list once).

usage: modal run src/r17_modal.py --step check              stage 1: GPU checks (random data)
       modal run src/r17_modal.py --step smoke              stage 1: smoke run (random data)
       modal run src/r17_modal.py --step bench              stage 1: seconds per step on A10G
       modal run src/r17_modal.py --step stage2 --name dtd  stage 2 on one dataset (dtd first)
       modal run src/r17_modal.py --step train3             stage 3: 90 networks (30 jobs)
       modal run src/r17_modal.py --step test3              stage 3: test scores, once
       python -I src/r17_report.py > results/summary_r17_test.txt   then the report, here

Same image, GPU type and volume as experiment 31 (src/r16_modal.py): the volume holds the data
and experiment 31's networks, whose `none` is reused. Every call has no retries and a timeout.
Results come back to results/ here.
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
app = modal.App("tsm-r17", image=image)
vol = modal.Volume.from_name("tsm-r16", create_if_missing=False)
SEEDS = (100, 101, 102, 103, 104)
DATASETS = ("food101", "dtd", "caltech256")
NETS = ("resnet50", "dinov2")


def _run(step, *args, smoke=False, volume=True):
    """Run a function of r17_zoom in the container; stdout comes back as text."""
    import contextlib
    import io
    import json
    import os
    import subprocess
    import sys
    import traceback

    if volume:
        vol.reload()
        os.environ["TSM_DATA"] = "/vol/data"
        for d in ("ckpt", "results"):
            Path(f"/vol/{d}").mkdir(parents=True, exist_ok=True)
            if not Path(f"/root/{d}").exists():
                os.symlink(f"/vol/{d}", f"/root/{d}")
    if smoke:
        os.environ["SMOKE"] = "1"
    sys.path.insert(0, "/root/src")
    sha = subprocess.run(["sha256sum", "/root/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth"], capture_output=True, text=True).stdout.split()[0]  # fmt: skip
    assert sha.startswith("b938bf1b") and sha.endswith("60cd9"), f"DINOv2 weights differ from experiment 25: {sha}"  # fmt: skip
    import r17_zoom as Z

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            out = getattr(Z, step)(*args)
    except BaseException:
        raise RuntimeError(buf.getvalue() + "\n" + traceback.format_exc()) from None
    finally:
        if volume:
            vol.commit()
    return buf.getvalue(), json.loads(json.dumps(out, default=lambda v: v.item() if hasattr(v, "item") else str(v)))  # fmt: skip


@app.function(
    gpu="A10G", cpu=8, memory=32768, timeout=1800, max_containers=1, retries=0
)
def check():
    return _run("check", smoke=True, volume=False)[0]


@app.function(
    gpu="A10G", cpu=8, memory=32768, timeout=3600, max_containers=1, retries=0
)
def smoke():
    text, _ = _run("smoke", smoke=True, volume=False)
    return text, (Path("/root/results") / "r17_smoke.npz").read_bytes()


@app.function(gpu="A10G", cpu=4, memory=32768, timeout=900, max_containers=1, retries=0)
def bench(net: str, steps: int):
    return _run("bench", net, steps, smoke=True, volume=False)[1]


@app.function(volumes={"/vol": vol}, gpu="A10G", cpu=8, memory=65536, timeout=6 * 3600, max_containers=3, retries=0)  # fmt: skip
def stage2(name: str):
    return _run("stage2", name)


@app.function(volumes={"/vol": vol}, cpu=2, memory=8192, timeout=1800, max_containers=1, retries=0)  # fmt: skip
def pre(kind: str):
    """The preflight of stage 3 ("train" or "test"), on the volume, before any GPU starts."""
    return _run("preflight", kind)[0]


@app.function(volumes={"/vol": vol}, gpu="A10G", cpu=4, memory=32768, timeout=8 * 3600, max_containers=12, retries=0)  # fmt: skip
def fit3(name: str, net: str, seed: int):
    return _run("fit_seed", name, net, seed)


@app.function(volumes={"/vol": vol}, gpu="A10G", cpu=8, memory=65536, timeout=8 * 3600, max_containers=6, retries=0)  # fmt: skip
def score3(name: str, net: str):
    text, fname = _run("score_test", name, net)
    vol.reload()
    return text, fname, (Path("/root/results") / fname).read_bytes()


@app.local_entrypoint()
def main(step: str, name: str = ""):
    if step == "check":
        print(check.remote())
    elif step == "smoke":
        text, npz = smoke.remote()
        (ROOT / "results" / "r17_smoke.npz").write_bytes(npz)
        (ROOT / "results" / "summary_r17_smoke.txt").write_text(text)
        print(text)
    elif step == "bench":
        import json

        rows = [bench.remote(net, 30) for net in NETS]
        (ROOT / "results" / "r17_bench.json").write_text(json.dumps(rows, indent=1))
        print(json.dumps(rows, indent=1))
    elif step == "stage2":
        import json

        text, out = stage2.remote(
            name
        )  # raises, with its diagnostics, if stage 2 fails
        (ROOT / "results" / f"summary_r17_stage2_{name}.txt").write_text(json.dumps(out, indent=1) + "\n")  # fmt: skip
        print(text)
    elif step == "train3":
        print(pre.remote("train"), flush=True)  # stage 2 passed on all three datasets
        jobs = [(n, net, s) for n in DATASETS for net in NETS for s in SEEDS]
        print(f"{len(jobs)} jobs of 3 arms each; networks already saved are skipped", flush=True)  # fmt: skip
        for text, _gate in fit3.starmap(
            jobs, return_exceptions=False
        ):  # a failed gate raises
            print(text.strip().splitlines()[-1], flush=True)
    elif step == "test3":
        print(
            pre.remote("test"), flush=True
        )  # all 30 gates, 90 networks, 30 reused networks
        for _text, fname, blob in score3.starmap(
            [(n, net) for n in DATASETS for net in NETS]
        ):
            (ROOT / "results" / fname).write_bytes(blob)
            print("saved", fname, flush=True)
        print(
            "next: python -I src/r17_report.py > results/summary_r17_test.txt",
            flush=True,
        )
    else:
        raise SystemExit(f"unknown step {step}")
