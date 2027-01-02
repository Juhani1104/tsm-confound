"""Experiment 32, stage 2 follow-up (exploratory, not a gate): why DINOv2's replay on DTD differed.

Stage 2 retrained DINOv2 `none` (DTD, seed 100) under the new code; 23 of 752 calibration images
changed correctness against experiment 31's network, while ResNet-50 matched on every image.
Stage 1 had shown the new batches bit-identical to experiment 31's. Two checks:
- nondet: which operations in one short training run have no deterministic CUDA implementation
  (torch.use_deterministic_algorithms with warn_only), for both networks; and whether DINOv2's
  attention and position-embedding code use such operations.
- repeat: DINOv2 `none`, DTD, seed 100, trained again twice with the new code and once with
  experiment 31's code, in a folder outside ckpt/. Pairwise disagreements on calibration among
  these, experiment 31's network and stage 2's replay. Nothing here writes a stage 2 record.

usage: modal run src/r17_diag_modal.py
"""

from pathlib import Path

import modal

# the image of src/r17_modal.py, copied exactly, and its volume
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
app = modal.App("tsm-r17-diag", image=image)
vol = modal.Volume.from_name("tsm-r16", create_if_missing=False)
REPLAY = "/vol/ckpt/r17/replay/dtd/20270102T144158Z"


def _setup():
    import os
    import sys
    from pathlib import Path

    vol.reload()
    os.environ["TSM_DATA"] = "/vol/data"
    for d in ("ckpt", "results"):
        if not Path(f"/root/{d}").exists():
            os.symlink(f"/vol/{d}", f"/root/{d}")
    sys.path.insert(0, "/root/src")


@app.function(
    volumes={"/vol": vol}, gpu="A10G", cpu=8, memory=32768, timeout=1800, retries=0
)
def nondet():
    import re
    import warnings
    from pathlib import Path

    import numpy as np
    import torch

    _setup()
    import r16_grid as G

    h = G.h
    out = {}
    src = Path("/root/ext/dinov2/dinov2")
    att = (src / "layers/attention.py").read_text()
    vit = (src / "models/vision_transformer.py").read_text()
    out["attention uses scaled_dot_product_attention"] = (
        "scaled_dot_product_attention" in att
    )
    out["pos-embedding interpolation"] = re.findall(r"mode=\"?'?(\w+)", vit)[:3]
    root = G.setup("dtd")
    f = np.load(root / "stage2" / "fit.npz")
    torch.use_deterministic_algorithms(True, warn_only=True)
    h.EPOCHS = 2  # 2 epochs of 2 batches: the warm-up needs total steps > one epoch
    for net in G.NETS:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            G.train(f["x"][: 2 * h.BATCH], f["y"][: 2 * h.BATCH], net, seeds=(100,), arms=("none",), ckpt=Path(f"/tmp/diag_{net}"))  # fmt: skip
        msgs = sorted({str(m.message).split(". ")[0][:160] for m in w if "determinis" in str(m.message)})  # fmt: skip
        out[f"{net}: ops without a deterministic implementation"] = msgs
    return out


@app.function(
    volumes={"/vol": vol}, gpu="A10G", cpu=8, memory=32768, timeout=3 * 3600, retries=0
)
def repeat():
    import itertools
    from pathlib import Path

    import numpy as np

    _setup()
    import r16_grid as G
    import r17_zoom as Z

    h = G.h
    root = G.setup("dtd")
    c, f = np.load(root / "stage2" / "cal.npz"), np.load(root / "stage2" / "fit.npz")
    base = Path("/vol/diag/r17_dtd_dinov2")
    runs = {"new_a": base / "new_a", "new_b": base / "new_b", "old_c": base / "old_c"}
    for k, d in runs.items():
        (Z.train if k.startswith("new") else G.train)(f["x"], f["y"], "dinov2", seeds=(100,), arms=("none",), ckpt=d)  # fmt: skip
        vol.commit()
    files = {"exp31": G.CKPT / "dtd" / "dinov2_none_s100.pt", "stage2_replay": Path(REPLAY) / "dinov2_none_s100.pt"}  # fmt: skip
    files |= {k: d / "dinov2_none_s100.pt" for k, d in runs.items()}
    G.use("dinov2")
    small = h.shrink(c["x"])
    ok = h.predict(h.load(list(files.values())), small, c["y"])[0]
    names = list(files)
    acc = {k: round(100 * float(ok[i].mean()), 3) for i, k in enumerate(names)}
    pairs = {f"{names[i]} vs {names[j]}": int((ok[i] != ok[j]).sum()) for i, j in itertools.combinations(range(len(names)), 2)}  # fmt: skip
    return {"n_cal": int(len(c["y"])), "clean accuracy": acc, "images with different correctness": pairs}  # fmt: skip


@app.local_entrypoint()
def main():
    import json

    a, b = nondet.spawn(), repeat.spawn()
    out = {"nondet": a.get(), "repeat": b.get()}
    text = json.dumps(out, indent=1)
    (ROOT / "results" / "summary_r17_stage2_diag.txt").write_text(text + "\n")
    print(text)
