#!/bin/sh
# The registered run of experiment 30 on Oxford-IIIT Pet. See experiments/30-r15-antialias.md.
# Needs data/pets/images.tar.gz and annotations.tar.gz, the arrays of `src/r15_headroom.py prepare`,
# torchvision 0.23.0 in ext/tvlib and the ResNet-50 V1 weights in ~/.cache/torch/hub/checkpoints.
set -e
cd "$(dirname "$0")/.."
PY="${PY:-python} -I"
RULES="experiments/30-r15-antialias.md src/r15_train.py src/r15_headroom.py src/r14_truths.py src/r14_train.py src/r14_headroom.py src/toolcheck.py src/r12_headroom.py src/r11_headroom.py src/r9_train.py src/r9_headroom.py src/r8_train.py src/r8_headroom.py src/r7_train.py run/30_r15_antialias.sh"
echo "5c4f3ee8e5d25df40f4fd59a7f44e54c  data/pets/images.tar.gz" | md5sum -c -
echo "95a8c909bbe2e81eed6a22bccdf3f68f  data/pets/annotations.tar.gz" | md5sum -c -
sha256sum "$HOME/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth" | grep -q '^0676ba61' || { echo "wrong ResNet-50 weights"; exit 1; }
grep -q "^__version__ = '0.23.0" ext/tvlib/torchvision/version.py || { echo "torchvision 0.23.0 expected in ext/tvlib"; exit 1; }
git fetch -q origin main
for f in $RULES; do
    git cat-file -e "FETCH_HEAD:$f" || { echo "not on the public main: $f"; exit 1; }
done
git diff --quiet FETCH_HEAD -- $RULES || { echo "rules differ from the public main"; exit 1; }
echo "rules match main at $(git rev-parse FETCH_HEAD), $(date -Is)"
$PY src/r15_train.py train
$PY src/r15_train.py test
$PY src/r15_train.py report > results/summary_r15_test.txt
