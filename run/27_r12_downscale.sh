#!/bin/sh
# The registered lower-resolution run on Imagewoof. See experiments/27-r12-downscale.md.
# Needs data/imagewoof/imagewoof2.tgz, the arrays of `src/r9_headroom.py prepare`,
# torchvision 0.23.0 in ext/tvlib and the ResNet-50 V1 weights in ~/.cache/torch/hub/checkpoints.
set -e
cd "$(dirname "$0")/.."
PY="${PY:-python} -I"
RULES="experiments/27-r12-downscale.md src/r12_train.py src/r12_headroom.py src/r9_train.py src/r9_headroom.py src/r8_train.py src/r8_headroom.py src/r7_train.py src/r7_headroom.py run/27_r12_downscale.sh"
echo "9aafe18bcdb1632c4249a76c458465ba  data/imagewoof/imagewoof2.tgz" | md5sum -c -
sha256sum "$HOME/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth" | grep -q '^0676ba61' || { echo "wrong ResNet-50 weights"; exit 1; }
grep -q "^__version__ = '0.23.0" ext/tvlib/torchvision/version.py || { echo "torchvision 0.23.0 expected in ext/tvlib"; exit 1; }
git fetch -q origin main
for f in $RULES; do
    git cat-file -e "FETCH_HEAD:$f" || { echo "not on the public main: $f"; exit 1; }
done
git diff --quiet FETCH_HEAD -- $RULES || { echo "rules differ from the public main"; exit 1; }
echo "rules match main at $(git rev-parse FETCH_HEAD), $(date -Is)"
$PY src/r12_train.py check
$PY src/r12_train.py train
$PY src/r12_train.py test
$PY src/r12_train.py report > results/summary_r12_test.txt
