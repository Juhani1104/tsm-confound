#!/bin/sh
# The registered image run. See experiments/22-r7-image.md.
# Needs data/imagenette/imagenette2-320.tgz and the arrays of `src/r7_headroom.py prepare`.
set -e
cd "$(dirname "$0")/.."
PY="${PY:-python} -I"
RULES="experiments/22-r7-image.md src/r7_train.py src/r7_headroom.py run/22_r7_image.sh"
echo "3df6f0d01a2c9592104656642f5e78a3  data/imagenette/imagenette2-320.tgz" | md5sum -c -
git fetch -q origin main
for f in $RULES; do
    git cat-file -e "FETCH_HEAD:$f" || { echo "not on the public main: $f"; exit 1; }
done
git diff --quiet FETCH_HEAD -- $RULES || { echo "rules differ from the public main"; exit 1; }
echo "rules match main at $(git rev-parse FETCH_HEAD), $(date -Is)"
$PY src/r7_train.py check
$PY src/r7_train.py train
$PY src/r7_train.py test
$PY src/r7_train.py report > results/summary_r7_test.txt
