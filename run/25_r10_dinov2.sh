#!/bin/sh
# The registered DINOv2 run on Imagewoof. See experiments/25-r10-dinov2.md.
# Needs data/imagewoof/imagewoof2.tgz, the arrays of `src/r9_headroom.py prepare` linked from
# data/imagewoof/r10, torchvision 0.23.0 in ext/tvlib, DINOv2's code in ext/dinov2 and its
# ViT-S/14 weights in ~/.cache/torch/hub/checkpoints.
set -e
cd "$(dirname "$0")/.."
PY="${PY:-python} -I"
RULES="experiments/25-r10-dinov2.md src/r10_train.py src/r10_headroom.py src/r10w_headroom.py src/r9_train.py src/r9_headroom.py src/r8_train.py src/r8_headroom.py src/r7_train.py src/r7_headroom.py run/25_r10_dinov2.sh"
echo "9aafe18bcdb1632c4249a76c458465ba  data/imagewoof/imagewoof2.tgz" | md5sum -c -
echo "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9  $HOME/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth" | sha256sum -c -
code=$(cd ext/dinov2 && find dinov2 -name '*.py' | LC_ALL=C sort | xargs cat | sha256sum | cut -c1-64)
[ "$code" = d77ebb20cf76b9157d9cd966142c3513d481a238e992c5c731f27264a3a53aca ] || { echo "wrong DINOv2 code"; exit 1; }
for k in train val; do
    [ "$(readlink -f data/imagewoof/r10/$k.npz)" = "$(readlink -f data/imagewoof/v1/$k.npz)" ] || { echo "data/imagewoof/r10/$k.npz must link to v1"; exit 1; }
done
git fetch -q origin main
for f in $RULES; do
    git cat-file -e "FETCH_HEAD:$f" || { echo "not on the public main: $f"; exit 1; }
done
git diff --quiet FETCH_HEAD -- $RULES || { echo "rules differ from the public main"; exit 1; }
echo "rules match main at $(git rev-parse FETCH_HEAD), $(date -Is)"
$PY src/r10_train.py check
$PY src/r10_train.py train
$PY src/r10_train.py test
$PY src/r10_train.py report > results/summary_r10_test.txt
