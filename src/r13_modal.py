"""Runs R13 (src/r13_imagenet100.py, src/r13_train.py) on Modal. Each call stops its machine when it returns.

usage: ext/modaltool/bin/modal run src/r13_modal.py --step prepare    download, select, store
       ext/modaltool/bin/modal run src/r13_modal.py --step lr         step 1: 3 networks, the rate
       ext/modaltool/bin/modal run src/r13_modal.py --step arms       step 1: the other 7 networks
       ext/modaltool/bin/modal run src/r13_modal.py --step measure    step 1: writes results/ here
       ... --step check | train | test | report    the registered run, from run/28_r13_imagenet100.sh

Needs a Modal token (modal token new) and a Modal secret "huggingface-secret" holding HF_TOKEN, for a
Hugging Face account that accepted the ImageNet terms. Data and checkpoints stay in the Modal
volume VOLUME; measure copies its results into results/ of this repository.
"""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
VOLUME = "tsm-r13"
GPU = "A100"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        index_url="https://download.pytorch.org/whl/cu128",
    )  # fmt: skip
    .pip_install(
        "numpy==2.2.6",
        "pillow==13.0.0",
        "scipy==1.18.1",
        "huggingface_hub==0.36.2",
        "pyarrow==22.0.0",
    )  # fmt: skip
    .run_commands(
        "python -c \"import torch; torch.hub.load_state_dict_from_url('https://download.pytorch.org/models/resnet50-0676ba61.pth', check_hash=True)\""
    )
    .env({"TSM_DATA": "/vol/data", "OMP_NUM_THREADS": "1"})
    .add_local_dir(ROOT / "src", "/root/src")
    .add_local_dir(ROOT / "index", "/root/index")
)
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
app = modal.App("tsm-r13", image=image)
hf = [modal.Secret.from_name("huggingface-secret")]
disk = {"/vol": vol}


def setup():
    """Inside a container: checkpoints and results go to the volume."""
    import os
    import sys

    vol.reload()
    for d in ("ckpt", "results", "data"):
        Path(f"/vol/{d}").mkdir(parents=True, exist_ok=True)
        if not Path(f"/root/{d}").exists():
            os.symlink(f"/vol/{d}", f"/root/{d}")
    sys.path.insert(0, "/root/src")
    import r13_imagenet100

    return r13_imagenet100


@app.function(volumes=disk, secrets=hf, cpu=4, memory=8192, timeout=3600, max_containers=40, retries=2)  # fmt: skip
def shard(name, sha256):
    out = setup().shard(name, sha256)
    vol.commit()
    return out


@app.function(volumes=disk, secrets=hf, cpu=1, memory=2048, timeout=600)
def access():
    """Before downloading: the token can read the gated dataset, and the 100 classes map."""
    r = setup()
    ids = r.hf_labels()
    return [ids[c] for c in r.WNIDS]


@app.function(volumes=disk, cpu=4, memory=65536, timeout=3600)
def assemble():
    setup().assemble()
    vol.commit()


@app.function(volumes=disk, gpu=GPU, cpu=8, memory=49152, timeout=3600)
def valarrays():
    r = setup()
    r.valarrays()
    r.done()
    vol.commit()


@app.function(volumes=disk, gpu=GPU, cpu=12, memory=32768, timeout=6 * 3600)
def fit(arm, seed, lr):
    r = setup()
    r.fit(arm, seed, lr)
    r.done()
    vol.commit()


@app.function(volumes=disk, gpu=GPU, cpu=8, memory=32768, timeout=3600)
def pick_lr():
    lr = setup().pick_lr()
    vol.commit()
    return lr


@app.function(volumes=disk, gpu=GPU, cpu=16, memory=65536, timeout=4 * 3600)
def measure():
    import contextlib
    import io

    r = setup()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r.measure()
    vol.commit()
    return buf.getvalue(), r.OUT.read_bytes()


def registered():
    """Inside a container: the registered run of src/r13_train.py."""
    setup()
    import r13_train

    return r13_train


@app.function(volumes=disk, gpu=GPU, cpu=12, memory=32768, timeout=6 * 3600)
def fit13(arm, seed):
    q = registered()
    q.fit(arm, seed)
    q.r.done()
    vol.commit()


@app.function(volumes=disk, gpu=GPU, cpu=16, memory=65536, timeout=6 * 3600)
def run13(what):
    """check, test or report of the registered run; returns what it printed."""
    import contextlib
    import io

    q = registered()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        {"check": q.t.check, "test": q.w.test, "report": q.t.report}[what]()
    vol.commit()
    out = q.t.OUT.read_bytes() if what == "report" else b""
    return buf.getvalue(), out


@app.local_entrypoint()
def main(step: str):
    import json

    if step == "prepare":
        print("Hugging Face labels of the 100 classes:", access.remote())
        rows = json.loads((ROOT / "index" / "imagenet1k_parquet.json").read_text())[
            "shards"
        ]
        seen = {"train": [0, 0, 0], "validation": [0, 0, 0]}
        for kind, rows_in, kept, checked in shard.starmap([(r["name"], r["sha256"]) for r in rows]):  # fmt: skip
            for i, v in enumerate((rows_in, kept, checked)):
                seen[kind][i] += v
        for kind, (n, k, c) in seen.items():
            print(f"{kind}: {n} rows read, {k} of the 100 classes kept, {c} wnids checked by file name")  # fmt: skip
        assemble.remote()
        valarrays.remote()
    elif step == "lr":
        c = constants.remote()
        list(fit.starmap([("none", 0, lr) for lr in c["lrs"]]))
        print("chosen learning rate", pick_lr.remote())
    elif step == "arms":
        c = constants.remote()
        todo = [(arm, s, c["lr"]) for s in c["seeds"] for arm in c["arms"]]
        print(f"learning rate {c['lr']}: {len(todo)} networks, those already trained are skipped")  # fmt: skip
        list(fit.starmap(todo))
    elif step == "measure":
        text, npz = measure.remote()
        (ROOT / "results" / "r13_headroom.npz").write_bytes(npz)
        (ROOT / "results" / "summary_r13_headroom.txt").write_text(text)
        print(text)
    elif step in ("check", "test"):
        print(run13.remote(step)[0])
    elif step == "train":
        c = constants.remote()
        todo = [(arm, s) for s in c["reg_seeds"] for arm in c["reg_arms"]]
        print(f"{len(todo)} registered networks, those already trained are skipped")
        list(fit13.starmap(todo))
    elif step == "report":
        text, npz = run13.remote("report")
        (ROOT / "results" / "r13_test.npz").write_bytes(npz)
        (ROOT / "results" / "summary_r13_test.txt").write_text(text)
        print(text, end="")
    else:
        raise SystemExit(f"unknown step {step}")


@app.function(volumes=disk, cpu=1, memory=2048, timeout=600)
def constants():
    """The step's fixed values, read inside a container, and the chosen rate once there is one."""
    import json

    r = setup()
    f = r.h.W / "lr.json"
    lr = json.loads(f.read_text())["lr"] if f.exists() else None
    q = registered()
    c = {"lrs": r.LRS, "seeds": r.SEEDS, "arms": r.ARMS, "lr": lr}
    return c | {"reg_seeds": q.t.SEEDS, "reg_arms": q.t.ARMS}
