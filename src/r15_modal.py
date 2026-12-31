"""Re-execution of experiment 30 (R15) on Modal: see the amendment in experiments/30-r15-antialias.md.

usage: modal run src/r15_modal.py              the re-execution
       modal run src/r15_modal.py --smoke      the same code path on random data first (SMOKE=1)

One call each: download (CPU), prepare (CPU), train, test and report (GPU). The rule and code
files are checked against the public main (139483d) here, and again inside the machine by hash.
Data and checkpoints stay in the Modal volume tsm-r16; the summary comes back to results/.
"""

import hashlib
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
MAIN = "139483d485a2bccb5bc2a710239dcb69493f8439"
RULES = "experiments/30-r15-antialias.md src/r15_train.py src/r15_headroom.py src/r14_truths.py src/r14_train.py src/r14_headroom.py src/toolcheck.py src/r12_headroom.py src/r11_headroom.py src/r9_train.py src/r9_headroom.py src/r8_train.py src/r8_headroom.py src/r7_train.py run/30_r15_antialias.sh".split()  # fmt: skip
CODE = [r for r in RULES if r.startswith("src/")]
FILES = {"images.tar.gz": "5c4f3ee8e5d25df40f4fd59a7f44e54c", "annotations.tar.gz": "95a8c909bbe2e81eed6a22bccdf3f68f"}  # fmt: skip
URL = "https://thor.robots.ox.ac.uk/pets/"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        index_url="https://download.pytorch.org/whl/cu128",
    )  # fmt: skip
    .pip_install("numpy==2.2.6", "pillow==13.0.0", "scipy==1.18.1")
    .run_commands(
        "python -c \"import torch; torch.hub.load_state_dict_from_url('https://download.pytorch.org/models/resnet50-0676ba61.pth', check_hash=True)\""
    )  # fmt: skip
    .env({"OMP_NUM_THREADS": "1", "TSM_DATA": "/vol/data"})
    .add_local_dir(ROOT / "src", "/root/src")
)
app = modal.App("tsm-r15-reexecution", image=image)
vol = modal.Volume.from_name("tsm-r16", create_if_missing=True)
GPUS = ["A10G", "L4"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def setup(manifest, smoke):
    import os
    import sys

    vol.reload()
    if smoke:
        os.environ["SMOKE"] = "1"
    for d in ("ckpt", "results"):
        Path(f"/vol/r15/{d}").mkdir(parents=True, exist_ok=True)
        if not Path(f"/root/{d}").exists():
            os.symlink(f"/vol/r15/{d}", f"/root/{d}")
    for f, want in manifest.items():
        got = sha(Path("/root", f).read_bytes())
        assert got == want, f"{f} differs from the public main"
    sys.path.insert(0, "/root/src")


def call(manifest, module, step, smoke):
    import contextlib
    import importlib
    import io
    import traceback

    setup(manifest, smoke)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            getattr(importlib.import_module(module), step)()
    except BaseException:
        raise RuntimeError(buf.getvalue() + "\n" + traceback.format_exc()) from None
    finally:
        vol.commit()
    return buf.getvalue()


@app.function(volumes={"/vol": vol}, cpu=2, memory=4096, timeout=3600, retries=0)
def download():
    import urllib.request

    vol.reload()
    d = Path("/vol/data/pets")
    d.mkdir(parents=True, exist_ok=True)
    for f, md5 in FILES.items():
        p = d / f
        if not p.exists():
            urllib.request.urlretrieve(URL + f, p.with_suffix(".part"))
            p.with_suffix(".part").rename(p)
        got = hashlib.md5(p.read_bytes(), usedforsecurity=False).hexdigest()
        assert got == md5, f"{f}: md5 {got}"
    vol.commit()
    return "pets archives match the registered md5"


@app.function(volumes={"/vol": vol}, cpu=8, memory=32768, timeout=3600, retries=0)
def prepare(manifest, smoke):
    return call(manifest, "r15_headroom", "prepare", smoke)


@app.function(volumes={"/vol": vol}, gpu=GPUS, cpu=8, memory=32768, timeout=8 * 3600, retries=0)  # fmt: skip
def gpu_step(manifest, step, smoke):
    import torch

    return f"GPU {torch.cuda.get_device_name()}\n" + call(
        manifest, "r15_train", step, smoke
    )


@app.function(volumes={"/vol": vol}, cpu=2, memory=8192, timeout=1800, retries=0)
def report(manifest, smoke):
    return call(manifest, "r15_train", "report", smoke)


@app.local_entrypoint()
def main(smoke: bool = False):
    subprocess.run(["git", "fetch", "-q", "origin", "main"], cwd=ROOT, check=True)
    head = subprocess.run(["git", "rev-parse", "origin/main"], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # fmt: skip
    manifest = {}
    for f in RULES:
        pub = subprocess.run(["git", "show", f"{MAIN}:{f}"], cwd=ROOT, capture_output=True, check=True).stdout  # fmt: skip
        if (
            f != "experiments/30-r15-antialias.md"
        ):  # the amendment adds to this file only
            assert (ROOT / f).read_bytes() == pub, f"{f} differs from {MAIN}"
        if f in CODE:
            manifest[f] = sha(pub)
    print(f"rules match {MAIN[:7]} (origin/main now {head[:7]})")
    if not smoke:
        print(download.remote())
    print(prepare.remote(manifest, smoke))
    for step in ("train", "test"):
        print(gpu_step.remote(manifest, step, smoke))
    text = report.remote(manifest, smoke)
    name = (
        "summary_r15_smoke_modal.txt" if smoke else "summary_r15_test_reexecution.txt"
    )
    (ROOT / "results" / name).write_text(text)
    print(text)
