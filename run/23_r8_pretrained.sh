#!/bin/sh
# The registered pretrained-model run. See experiments/23-r8-pretrained.md.
# Needs data/flowers102/ (archive and .mat files), the arrays of `src/r8_headroom.py prepare`,
# torchvision 0.23.0 in ext/tvlib and the ResNet-50 V1 weights in ~/.cache/torch/hub/checkpoints.
set -e
cd "$(dirname "$0")/.."
PY="${PY:-python} -I"
RULES="experiments/23-r8-pretrained.md src/r8_train.py src/r8_headroom.py src/r7_train.py src/r7_headroom.py run/23_r8_pretrained.sh"
md5sum -c - <<SUMS
52808999861908f626f3c1f4e79d11fa  data/flowers102/102flowers.tgz
e0620be6f572b9609742df49c70aed4d  data/flowers102/imagelabels.mat
a5357ecc9cb78c4bef273ce3793fc85c  data/flowers102/setid.mat
SUMS
sha256sum "$HOME/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth" | grep -q '^0676ba61' || { echo "wrong ResNet-50 weights"; exit 1; }
git fetch -q origin main
for f in $RULES; do
    git cat-file -e "FETCH_HEAD:$f" || { echo "not on the public main: $f"; exit 1; }
done
git diff --quiet FETCH_HEAD -- $RULES || { echo "rules differ from the public main"; exit 1; }
echo "rules match main at $(git rev-parse FETCH_HEAD), $(date -Is)"
$PY src/r8_train.py check
$PY src/r8_train.py train
$PY src/r8_train.py test
$PY src/r8_train.py report > results/summary_r8_test.txt
