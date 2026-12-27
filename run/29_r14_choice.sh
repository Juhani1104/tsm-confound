#!/bin/sh
# The registered run of experiment 29 on FGVC-Aircraft. See experiments/29-r14-choice.md.
# Needs data/aircraft/fgvc-aircraft-2013b.tar.gz, the arrays of `src/r14_headroom.py prepare`,
# torchvision 0.23.0 in ext/tvlib and the ResNet-50 V1 weights in ~/.cache/torch/hub/checkpoints.
set -e
cd "$(dirname "$0")/.."
PY="${PY:-python} -I"
RULES="experiments/29-r14-choice.md src/r14_train.py src/r14_headroom.py src/toolcheck.py src/r12_headroom.py src/r11_headroom.py src/r9_train.py src/r9_headroom.py src/r8_train.py src/r8_headroom.py src/r7_train.py run/29_r14_choice.sh"
echo "d4acdd33327262359767eeaa97a4f732  data/aircraft/fgvc-aircraft-2013b.tar.gz" | md5sum -c -
sha256sum "$HOME/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth" | grep -q '^0676ba61' || { echo "wrong ResNet-50 weights"; exit 1; }
grep -q "^__version__ = '0.23.0" ext/tvlib/torchvision/version.py || { echo "torchvision 0.23.0 expected in ext/tvlib"; exit 1; }
git fetch -q origin main
for f in $RULES; do
    git cat-file -e "FETCH_HEAD:$f" || { echo "not on the public main: $f"; exit 1; }
done
git diff --quiet FETCH_HEAD -- $RULES || { echo "rules differ from the public main"; exit 1; }
echo "rules match main at $(git rev-parse FETCH_HEAD), $(date -Is)"
$PY src/r14_headroom.py check
$PY src/r14_train.py train
$PY src/r14_train.py test
$PY src/r14_train.py report > results/summary_r14_test.txt
